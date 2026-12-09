"""One-entry camera calibration: guided captures -> fit -> stationary registration.

No robot SDK or motion. --plan works without any camera. Outputs remain separate
candidates; this wizard never changes active hardware calibration/configuration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from pipette_sim.physical_camera import BACKENDS, load_profile, validate_session_match, write_json
from pipette_sim.realsense_camera import open_calibration_camera
from pipette_sim.calibration_display import instruction_view
from scripts.calibrate_plate_grid_extrinsic import solve_plate_pose


SETUPS = {
    "side-innomaker": ("config/camera_side_innomaker_u20cam.json", "dshow", "3", True),
    "wrist-c920": ("config/camera_wrist_c920.json", "dshow", "2", False),
    "overhead-c920": ("config/camera_overhead_c920.json", "dshow", "2", True),
    "overhead-d435": ("config/camera_overhead_d435.json", "realsense", "auto", True),
}


def checked_output(path):
    path = path.resolve()
    if ROOT.resolve() not in path.parents:
        raise ValueError("Calibration outputs must stay within this project")
    if path.exists():
        raise ValueError("Choose a new session directory; previous sessions are preserved")
    return path


def register(clicks, calibration, plate_frame, selection, role):
    if clicks["image_size_px"] != calibration["image_size_px"]:
        raise ValueError("Plate clicks and calibration resolution differ")
    visible = {p['label'] for p in clicks['points']}
    fit_labels = [i for i in selection['fit_labels'] if i in visible]
    check_labels = [i for i in selection['validation_labels'] if i in visible]
    plate_from_camera, rows = solve_plate_pose(clicks["points"], calibration, fit_labels, check_labels)
    heldout = [r for r in rows if r["label"] in check_labels]
    max_plane = max(r["plane_position_error_m"] for r in heldout)
    max_pixel = max(r["reprojection_error_px"] for r in heldout)
    plane_limit = min(.002, selection["max_validation_plane_error_m"])
    passed = max_plane <= plane_limit and max_pixel <= selection["max_validation_reprojection_error_px"]
    base = plate_frame["base_mount"]["T_base_from_plate"]
    if not str(base["status"]).startswith("validated"):
        raise ValueError("Plate-to-native-base alignment must be checked before registration")
    matrix = np.asarray(base["matrix"]) @ plate_from_camera
    return {"schema_version": 1, "scope": "stationary_camera_plate_registration_candidate", "camera": role,
            "passed_plate_plane_review": passed,
            f"T_base_from_{role}_camera": matrix.tolist(),
            "heldout_plate_plane_max_mm": max_plane*1000, "heldout_reprojection_max_px": max_pixel,
            "heldout_plane_limit_mm": plane_limit*1000, "fit_labels": fit_labels, "check_labels": check_labels,
            "plate_base_yaw_uncertainty_bound_deg": base.get("rotation_uncertainty_bound_deg"),
            "rows": rows, "robot_motion_authorized": False,
            "working_height_accuracy_validated": False,
            "remaining_checks": ["Independent target check at tube-rim height; a plate-plane pass is not a 3D accuracy guarantee",
                                 "Actual tool/TCP or visual tip alignment after any remount",
                                 "Overhead HSV review; wrist color thresholds are not automatically transferable"]}


def combined_review(result, calibration, diagnostic_only=False):
    result = dict(result)
    pixel_pass = bool(calibration.get('review', {}).get('passes_pixel_review'))
    result.update(intrinsic_pixel_review_passed=pixel_pass, diagnostic_only=diagnostic_only,
                  passed_combined_review=bool(result['passed_plate_plane_review'] and pixel_pass and not diagnostic_only),
                  robot_motion_authorized=False)
    if diagnostic_only:
        result['scope'] = 'diagnostic_stationary_camera_plate_registration'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=SETUPS, required=True)
    parser.add_argument("--source", help="OpenCV index or RealSense serial; default from setup")
    parser.add_argument("--backend", choices=list(BACKENDS), help="override the OpenCV backend for a UVC setup")
    parser.add_argument('--train-views', type=int, default=24)
    parser.add_argument('--check-views', type=int, default=8)
    parser.add_argument('--coverage-roi', type=int, nargs=4, metavar=('LEFT','TOP','RIGHT','BOTTOM'))
    parser.add_argument('--grid-spec', type=Path, default=ROOT/'config/plate_grid_points_01.json',
                        help='measured plate grid for annotations and registration provenance')
    parser.add_argument("--focus", type=float, help="optional UVC manual focus; saved in the session profile before fitting")
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--capture-dir", type=Path, help="fit an existing compatible capture instead of opening a camera")
    parser.add_argument("--intrinsics", type=Path, help="reuse only an exactly matching optical profile; skips intrinsic capture/fit")
    parser.add_argument("--diagnostic-only", action="store_true", help="stationary --intrinsics only: collect plate diagnostics even if pixel review failed; never passes combined review")
    parser.add_argument("--plate-image", type=Path, help="use a saved full-resolution plate image")
    parser.add_argument("--select-plate-roi", action="store_true", help="select and magnify the plate before annotating hole centers")
    parser.add_argument("--clicks", type=Path, help="use existing clicks for the exact supplied plate image")
    parser.add_argument("--measured-square-mm", type=float, default=28.2)
    parser.add_argument("--with-hand-eye", action="store_true", help="wrist only: append read-only robot-paired capture and offline evaluation")
    parser.add_argument("--kinova-python", type=Path, default=Path.home()/"miniconda3/envs/kinova/python.exe")
    args = parser.parse_args()
    if args.train_views < 12 or args.check_views < 5:
        parser.error('Require at least 12 training and 5 check views')
    from scripts.annotate_plate_grid import load_grid_spec
    grid = load_grid_spec(args.grid_spec)
    profile_path, backend, default_source, stationary = SETUPS[args.setup]
    if args.backend is not None:
        if backend == 'realsense':
            parser.error("--backend overrides apply only to UVC setups")
        backend = args.backend
    if args.with_hand_eye and stationary:
        parser.error("A stationary overhead/side camera does not require wrist hand-eye capture")
    if args.diagnostic_only and (not stationary or not args.intrinsics):
        parser.error('--diagnostic-only requires a stationary setup and an explicit --intrinsics report')
    if args.intrinsics and args.capture_dir:
        parser.error("Choose existing intrinsics or a capture dataset, not both")
    if args.clicks and not args.plate_image:
        parser.error("Existing clicks require their exact --plate-image")
    if args.focus is not None and (backend == 'realsense' or not np.isfinite(args.focus)):
        parser.error("--focus requires a finite UVC focus value; RealSense RGB focus is fixed")
    source = args.source or default_source
    session = args.session_dir or ROOT/"outputs"/("calibration_"+args.setup+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    session = checked_output(session)
    profile_path = ROOT/profile_path
    profile = load_profile(profile_path)
    if args.coverage_roi is not None:
        left, top, right, bottom = args.coverage_roi
        width, height = profile['image_size_px']
        if not (0 <= left < right < width and 0 <= top < bottom < height):
            parser.error('--coverage-roi must lie inside the raw image')
        if args.intrinsics or args.capture_dir:
            parser.error('--coverage-roi currently requires fresh guided capture')
    if args.focus is not None:
        profile['controls'].update(autofocus=0, focus=args.focus)
        profile_path = session/'profile.json'
    capture = args.capture_dir or session/"intrinsic_captures"
    intrinsics_path = args.intrinsics or session/"intrinsics_candidate.json"
    commands = []
    if not args.intrinsics:
        if not args.capture_dir:
            commands.append([sys.executable, str(ROOT/"scripts/capture_camera_calibration.py"), "--profile", str(profile_path),
                "--source", source, "--backend", backend, "--measured-square-mm", str(args.measured_square_mm),
                "--output-dir", str(capture), "--guided", "--train-views", str(args.train_views), "--check-views", str(args.check_views)])
            if args.coverage_roi is not None:
                commands[-1].extend(['--coverage-roi', *map(str, args.coverage_roi)])
        commands.append([sys.executable, str(ROOT/"scripts/calibrate_camera.py"), str(capture),
            "--output-calibration", str(intrinsics_path), "--output-dir", str(session/"intrinsic_fit")])
    plan = {"setup": args.setup, "profile": str(profile_path), "source": source, "backend": backend,
            "grid_spec": str(args.grid_spec.resolve()), "grid_pitch_m": grid['grid_pitch_m'],
            "session": str(session), "commands": commands,
            "next_interactive_stages": (["S: capture clear full plate", "Click numbered hole centers; K skips hidden holes, S saves", "Automatic held-out plate fit"] if stationary else
                                         ["Optional read-only hand-eye capture with --with-hand-eye"]),
            "diagnostic_only": args.diagnostic_only,
            "robot_motion_authorized": False, "active_configuration_modified": False}
    if stationary and args.select_plate_roi:
        plan['next_interactive_stages'].insert(1, 'Drag a rectangle around the plate, then Enter to magnify')
    if args.plan:
        print(json.dumps(plan, indent=2))
        return 0
    session.mkdir(parents=True)
    write_json(session/'profile.json', profile)
    write_json(session/"workflow.json", plan)
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)
    calibration = json.loads(intrinsics_path.read_text(encoding="utf-8"))
    validate_session_match(calibration, profile)
    for control in ('focus', 'zoom'):
        if calibration['device_profile'].get('controls', {}).get(control) != profile.get('controls', {}).get(control):
            raise ValueError(f"Reused intrinsics have different {control}; refit with the final optics")
    if not calibration.get("review", {}).get("passes_pixel_review") and not args.diagnostic_only:
        raise ValueError("Intrinsic pixel review failed; stationary registration was not attempted")
    if args.diagnostic_only:
        print('DIAGNOSTIC ONLY: intrinsic review is not overridden; combined calibration cannot pass in this mode.', flush=True)
    if not stationary:
        if args.with_hand_eye:
            kinova = args.kinova_python
            subprocess.run([sys.executable, str(ROOT/"scripts/capture_wrist_hand_eye.py"), "--profile", str(profile_path),
                "--intrinsics", str(intrinsics_path), "--source", source, "--backend", backend,
                "--kinova-python", str(kinova), "--output-dir", str(session/"hand_eye_captures")], cwd=ROOT, check=True)
            environment = dict(os.environ, PYTHONPATH=str(ROOT))
            result = subprocess.run([str(kinova), str(ROOT/"scripts/evaluate_wrist_hand_eye.py"),
                str(session/"hand_eye_captures/manifest.json")], cwd=ROOT, env=environment, capture_output=True, text=True, check=True)
            (session/"hand_eye_review.json").write_text(result.stdout, encoding="utf-8")
        print(f"Camera calibration session saved: {session}. No active calibration was changed.")
        return 0
    image_path = args.plate_image or session/"plate_raw.png"
    if not args.plate_image:
        actual_source = int(source) if backend != 'realsense' and source.isdecimal() else source
        camera = open_calibration_camera(actual_source, profile, backend=backend)
        window = "Stationary registration | clear plate | S save | Q cancel"
        try:
            frame, _ = camera.read()
            validate_session_match(calibration, profile, camera.metadata())
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, 1100, 820)
            while True:
                cv2.imshow(window, instruction_view(frame,
                    'DIAGNOSTIC ONLY - CAPTURE THE METAL PLATE' if args.diagnostic_only else 'STEP 3 - CAPTURE THE METAL MOUNTING PLATE', [
                    'Remove the calibration board. Move the laptop/cables clear of numbered holes.',
                    'Keep the camera, tripod and robot base fixed; let everything settle.',
                    'Press S once to capture the full plate image. Q cancels this step.',
                    ('NEXT: drag around the plate, Enter to enlarge; then click numbered hole centers.'
                     if args.select_plate_roi else 'NEXT: click each numbered metal-hole center when prompted.')
                ], status='NOT APPROVED: diagnostic inputs only; no active calibration changes.' if args.diagnostic_only else ''))
                key = cv2.waitKey(1) & 0xff
                if key in (ord("q"), ord("Q"), 27): raise ValueError("Registration cancelled; intrinsic captures remain saved")
                if key in (ord("s"), ord("S")):
                    if not cv2.imwrite(str(image_path), frame): raise ValueError("Could not save plate frame")
                    break
                frame, _ = camera.read()
        finally:
            camera.close(); cv2.destroyAllWindows()
    clicks_path = args.clicks or session/"plate_clicks.json"
    if not args.clicks:
        annotation_command = [sys.executable, str(ROOT/"scripts/annotate_plate_grid.py"), str(image_path),
            "--points", str(args.grid_spec.resolve()), "--output", str(clicks_path)]
        if args.select_plate_roi:
            annotation_command.append("--select-roi")
        subprocess.run(annotation_command, cwd=ROOT, check=True)
    clicks = json.loads(clicks_path.read_text(encoding="utf-8"))
    if not np.isclose(clicks.get('grid_pitch_m', float('nan')), grid['grid_pitch_m'], rtol=0, atol=1e-9):
        raise ValueError('Click grid pitch differs from selected measured grid')
    expected_grid = {point['label']: point['grid_steps_xy'] for point in grid['points']}
    for point in clicks['points']:
        steps = expected_grid.get(point['label'])
        if steps is None or not np.allclose(point['point_plate_m'], [steps[0]*grid['grid_pitch_m'], steps[1]*grid['grid_pitch_m'], 0], rtol=0, atol=1e-9):
            raise ValueError('Click coordinates differ from selected measured grid')
    if clicks["image_sha256"] != hashlib.sha256(image_path.read_bytes()).hexdigest():
        raise ValueError("Clicks do not belong to the supplied full-resolution image")
    # The clicks schema stores its source image too; both must identify this image.
    if Path(clicks["image"]).resolve() != image_path.resolve():
        raise ValueError("Click file references a different image")
    result = register(clicks, calibration,
        json.loads((ROOT/"config/physical_plate_frame.json").read_text(encoding="utf-8")),
        json.loads((ROOT/"config/plate_grid_extrinsic_selection_01.json").read_text(encoding="utf-8")), profile["camera"])
    result = combined_review(result, calibration, args.diagnostic_only)
    result.update(grid_pitch_m=grid['grid_pitch_m'], grid_spec=str(args.grid_spec.resolve()),
                  plate_base_transform_source=str(ROOT/'config/physical_plate_frame.json'),
                  limitation='Plate/base transform retained from saved fixture; grid dimensions in that legacy fixture are not used for this image solve')
    write_json(session/"registration_candidate.json", result)
    print(f"Plate-plane review: {'PASS' if result['passed_plate_plane_review'] else 'FAIL'}; "
          f"held-out max {result['heldout_plate_plane_max_mm']:.3f} mm")
    print(f"Saved {session}. Working-height/TCP checks remain; active hardware calibration was not changed.")
    if args.diagnostic_only:
        print('Diagnostic session complete. Intrinsic review and metric validation remain unresolved; candidate is not approved.')
    return 0 if result["passed_combined_review"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
