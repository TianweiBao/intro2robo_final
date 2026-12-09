"""Read-only known-height ChArUco check with plate-reference motion diagnostics.

No robot connection, fit-threshold changes, calibration promotion or forced Z.
S schedules a raw snapshot after two seconds to let keyboard disturbance settle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from pipette_sim.calibration_display import instruction_view
from pipette_sim.camera_calibration import board_from_definition, board_observation, board_pose
from pipette_sim.physical_camera import PhysicalCamera, load_profile, source_arguments, resolve_source, validate_session_match, write_json
from pipette_sim.transforms import validate_transform_matrix
from scripts.calibrate_plate_grid_extrinsic import solve_plate_pose
from scripts.diagnose_plate_stability import track_reference


def load_inputs(intrinsics, registration, diagnostic_only):
    pixel_pass = bool(intrinsics.get('review', {}).get('passes_pixel_review'))
    if (not pixel_pass or registration.get('diagnostic_only')) and not diagnostic_only:
        raise ValueError('Unapproved optical/registration input requires explicit --diagnostic-only')
    if registration.get('camera') != 'side':
        raise ValueError('This check requires an explicit side-camera registration')
    return validate_transform_matrix(registration['T_base_from_side_camera'])


def height_result(position_camera_m, base_from_camera, expected_z_mm):
    point = np.asarray(position_camera_m, float)
    if point.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(expected_z_mm):
        raise ValueError('Finite camera point and reference height required')
    point = base_from_camera[:3, :3] @ point+base_from_camera[:3, 3]
    return dict(position_base_m=point.tolist(), predicted_z_mm=float(point[2]*1000),
                reference_z_mm=float(expected_z_mm), signed_error_mm=float(point[2]*1000-expected_z_mm))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--plate-clicks', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    source_arguments(parser)
    parser.add_argument('--diagnostic-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-z-mm', type=float, default=175.5)
    args = parser.parse_args()
    if args.output_dir.exists() or ROOT not in args.output_dir.resolve().parents:
        parser.error('Choose a new output directory inside this project')
    if not np.isfinite(args.reference_z_mm):
        parser.error('Reference height must be finite')
    intrinsics = json.loads(args.intrinsics.read_text()); registration = json.loads(args.registration.read_text())
    fixed = load_inputs(intrinsics, registration, args.diagnostic_only)
    profile = load_profile(args.profile); validate_session_match(intrinsics, profile)
    board = board_from_definition(intrinsics['board_definition'])
    clicks = json.loads(args.plate_clicks.read_text()); image_path = Path(clicks['image'])
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != clicks['image_sha256']:
        raise ValueError('Plate reference image hash changed')
    reference = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if list(reference.shape[1::-1]) != intrinsics['image_size_px']:
        raise ValueError('Plate reference and intrinsic image sizes differ')
    reference_points = [p['pixel_xy'] for p in clicks['points']]
    base_plate = np.array(json.loads((ROOT/'config/physical_plate_frame.json').read_text())['base_mount']['T_base_from_plate']['matrix'])
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir/'check_setup.json', dict(scope='diagnostic_known_height_check',
        intrinsics=str(args.intrinsics), intrinsics_sha256=hashlib.sha256(args.intrinsics.read_bytes()).hexdigest(),
        registration=str(args.registration), registration_sha256=hashlib.sha256(args.registration.read_bytes()).hexdigest(),
        reference_z_mm=args.reference_z_mm, reference_note='Default 175.5 mm = rack 185 - plate 12.5 + board backing 3; board must rest on the bare rack top',
        intrinsic_pixel_review_passed=bool(intrinsics['review']['passes_pixel_review']),
        robot_motion_authorized=False, active_calibration_modified=False))
    camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend, focus=args.focus)
    window = 'Side camera - diagnostic working-height check'
    count = 0; due = None; feedback = 'S saves after a 2-second settling delay. Q exits.'
    try:
        validate_session_match(intrinsics, profile, camera.metadata())
        write_json(args.output_dir/'camera_session.json', camera.metadata())
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 1100, 900)
        print('Place board flat on BARE rack top; backing included. S saves after 2 s; Q exits. No robot connection.', flush=True)
        while True:
            frame, stamp = camera.read(); gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            obs = board_observation(frame, board); pose = board_pose(obs, board, intrinsics, intrinsics['board_definition'])
            track = track_reference(reference, gray, reference_points)
            # Store both fixed-registration and fresh plate-only estimates. The
            # measured board height NEVER enters the camera pose calculation.
            current = None; plate_error = None
            if track['valid']:
                points = np.asarray(reference_points, np.float32).reshape(-1,1,2)
                flowed, _, _ = cv2.calcOpticalFlowPyrLK(reference,gray,points,None,winSize=(21,21),maxLevel=3)
                # Refit only when every original point passed forward/backward checks.
                if track['tracked_points'] == len(points):
                    updated = [dict(p, pixel_xy=xy.astype(float).tolist()) for p,xy in zip(clicks['points'],flowed.reshape(-1,2))]
                    try:
                        fit, rows = solve_plate_pose(updated, intrinsics, registration['fit_labels'], registration['check_labels'])
                        current = base_plate@fit
                        checks = [r for r in rows if r['split']=='validation']
                        plate_error = dict(max_mm=max(r['plane_position_error_m'] for r in checks)*1000,
                                           max_px=max(r['reprojection_error_px'] for r in checks))
                    except (ValueError,cv2.error) as exc:
                        plate_error = dict(valid=False, reason=str(exc))
            result = dict(scope='diagnostic_working_height_observation', timestamp=stamp,
                          intrinsic_pixel_review_passed=bool(intrinsics['review']['passes_pixel_review']),
                          board_observation=obs, board_pose=pose, plate_tracking=track,
                          current_plate_review=plate_error, robot_motion_authorized=False,
                          working_height_accuracy_validated=False)
            status = 'WAIT: '+pose['reason'].replace('_',' ')
            if pose['valid']:
                result['fixed_registration_height'] = height_result(pose['position_camera_m'], fixed, args.reference_z_mm)
                if current is not None:
                    result['tracked_registration_height'] = height_result(pose['position_camera_m'], current, args.reference_z_mm)
                    result['T_base_from_camera_tracked'] = current.tolist()
                fixed_height = result['fixed_registration_height']
                status = f'Estimated Z {fixed_height["predicted_z_mm"]:.1f} mm | reference {args.reference_z_mm:.1f} | error {fixed_height["signed_error_mm"]:+.1f} mm'
            view = frame.copy()
            if obs['corner_count']:
                cv2.aruco.drawDetectedCornersCharuco(view,np.array(obs['corners_px'],np.float32).reshape(-1,1,2),np.array(obs['charuco_ids'],np.int32).reshape(-1,1))
            if due is not None:
                feedback = f'Saving in {max(0.,due-time.monotonic()):.1f} s - hands off bench and keyboard.'
            cv2.imshow(window, instruction_view(view, 'DIAGNOSTIC HEIGHT CHECK - NO ROBOT MOTION', [
                '1. Remove tubes/rings that stick above the flat rack top.',
                '2. Rest the SAME board flat on that top, printed face up. Do NOT tilt or hand-hold it.',
                '3. Keep the rack directly on the wooden table, with numbered metal plate holes visible.',
                '4. Press S, then leave everything alone for 2 seconds. Take 3 different rack positions.',
                'Keep camera/robot/plate fixed. Q exits after your snapshots. Saved: '+str(count),
                feedback
            ], status=status))
            key = cv2.waitKey(1)&0xff
            if key in (ord('q'),ord('Q'),27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: break
            if key in (ord('s'),ord('S')) and due is None: due=time.monotonic()+2.
            if due is not None and time.monotonic()>=due:
                due=None
                if not pose['valid']:
                    feedback='NOT SAVED: board is not detected clearly. Reposition and press S again.'
                else:
                    stem=f'frame_{count:05d}'
                    if not cv2.imwrite(str(args.output_dir/(stem+'_raw.png')),frame): raise ValueError('Could not save raw image')
                    result['raw_image']=stem+'_raw.png'
                    result['raw_image_sha256']=hashlib.sha256((args.output_dir/result['raw_image']).read_bytes()).hexdigest()
                    write_json(args.output_dir/(stem+'.json'),result); count+=1
                    feedback='SAVED. Move rack AND board to another nearby position; keep board resting flat.'
                    print('Saved',stem,result['fixed_registration_height'],flush=True)
    finally:
        camera.close(); cv2.destroyAllWindows()
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,OSError,cv2.error) as exc:
        raise SystemExit(str(exc))
