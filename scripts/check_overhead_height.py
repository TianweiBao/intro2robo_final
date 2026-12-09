"""Read-only elevated cross check above a known plate hole. No robot connection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from pipette_sim.physical_camera import load_profile, validate_session_match, write_json
from pipette_sim.realsense_camera import open_calibration_camera
from pipette_sim.stationary_targeting import pixel_to_base_plane
from pipette_sim.artifact_paths import repo_artifact_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intrinsics', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--hole', type=int, required=True)
    parser.add_argument('--height-mm', type=float, required=True)
    parser.add_argument('--grid-spec', type=Path, help='measured grid; defaults to registration provenance or legacy grid')
    parser.add_argument('--diagnostic-candidate',action='store_true',
                        help='read-only elevated check of an unaccepted measured noncoplanar candidate at its measured height')
    parser.add_argument('--source', type=int, default=0)
    parser.add_argument('--backend', choices=['dshow', 'msmf', 'auto'], default='dshow')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if not np.isfinite(args.height_mm) or args.height_mm < 0:
        parser.error('Height above plate must be finite and nonnegative')
    calibration = json.loads(args.intrinsics.read_text())
    registration = json.loads(args.registration.read_text())
    profile = calibration['device_profile']
    validate_session_match(calibration, profile)
    diagnostic = args.diagnostic_candidate
    if diagnostic:
        measured_height = registration.get('measurement_review',{}).get('height_above_plate_mm')
        if (registration.get('scope') != 'measured_noncoplanar_registration_candidate'
                or measured_height is None or abs(args.height_mm-measured_height)>1e-6
                or registration.get('accepted_for_hardware') is not False):
            raise ValueError('Diagnostic mode requires an unaccepted measured candidate at its measured elevated plane')
        if repo_artifact_path(registration.get('intrinsics','')).resolve() != args.intrinsics.resolve():
            raise ValueError('Diagnostic candidate and selected intrinsic calibration differ')
    if (profile['camera'] != 'overhead' or not calibration['review']['passes_pixel_review']
            or registration.get('camera') != 'overhead'
            or (not diagnostic and not registration.get('passed_plate_plane_review'))):
        raise ValueError('Require reviewed overhead intrinsic and plate-registration candidates')
    grid_path = repo_artifact_path(args.grid_spec or registration.get('grid_spec', ROOT/'config/plate_grid_points_01.json'))
    grid = json.loads(grid_path.read_text())
    if 'grid_pitch_m' in registration and not np.isclose(grid['grid_pitch_m'], registration['grid_pitch_m'], atol=1e-9, rtol=0):
        raise ValueError('Grid pitch differs from registration; use matching measured candidates')
    point = next((p for p in grid['points'] if p['label'] == args.hole), None)
    if point is None:
        parser.error('Unknown hole label')
    fixture = json.loads((ROOT/'config/physical_plate_frame.json').read_text())
    transform = np.asarray(fixture['base_mount']['T_base_from_plate']['matrix'], float)
    expected = (transform @ np.r_[np.asarray(point['grid_steps_xy'])*grid['grid_pitch_m'],
                                  args.height_mm/1000, 1])[:3]
    if not np.allclose(transform[:3, 2], [0, 0, 1]):
        raise ValueError('This check requires a horizontal plate in base coordinates')
    report = dict(scope='independent_elevated_cross_check', hole=args.hole,
                  height_above_plate_mm=args.height_mm, expected_base_mm=(expected*1000).tolist(),
                  intrinsics=str(args.intrinsics.resolve()), registration=str(args.registration.resolve()),
                  grid_spec=str(grid_path.resolve()), grid_pitch_m=grid['grid_pitch_m'],
                  reference=('Plate hole center' if args.height_mm == 0 else
                             'Operator mechanically aligned target vertically above known hole'),
                  reference_uncertainty_quantified=False, robot_motion_authorized=False,
                  working_height_validated=False)
    report.update(diagnostic_only=diagnostic,registration_passed_plate_review=registration.get('passed_plate_plane_review'),
                  accepted_for_hardware=False)
    if args.plan:
        print(json.dumps(report, indent=2))
        return
    camera = open_calibration_camera(args.source, profile, backend=args.backend)
    window = 'Height check | S freeze | Q cancel'
    try:
        frame, _ = camera.read()
        validate_session_match(calibration, profile, camera.metadata())
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1100, 650)
        while True:
            cv2.imshow(window, frame)
            key = cv2.waitKey(20) & 255
            if key in (27, ord('q')):
                return
            if key in (ord('s'), ord('S')):
                frame = frame.copy()
                break
            frame, _ = camera.read()
    finally:
        camera.close()
        cv2.destroyAllWindows()
    selected = []
    window = 'Click TARGET CENTER (hole for height 0) | U undo | S save | Q cancel'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 1100, 650)
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [[x, y]]
    cv2.setMouseCallback(window, click)
    try:
        while True:
            view = frame.copy()
            if selected:
                cv2.drawMarker(view, tuple(selected[0]), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 255
            if key in (27, ord('q')):
                return
            if key in (ord('u'), ord('U')):
                selected.clear()
            if key in (ord('s'), ord('S')) and selected:
                break
    finally:
        cv2.destroyAllWindows()
    observed = pixel_to_base_plane(selected[0], calibration,
                                   registration['T_base_from_overhead_camera'], expected[2])
    error = (observed-expected)*1000
    report.update(pixel_xy=selected[0], observed_base_mm=(observed*1000).tolist(),
                  error_xy_mm=error[:2].tolist(), error_xy_norm_mm=float(np.linalg.norm(error[:2])),
                  note='One point only; height is assumed from ruler measurement, not measured by camera. Reference uncertainty and multiple positions remain to be checked.')
    output = ROOT/'outputs'/('overhead_height_check_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    output.mkdir()
    if not cv2.imwrite(str(output/'raw.png'), frame):
        raise ValueError('Failed to save reference frame')
    annotated = frame.copy()
    cv2.drawMarker(annotated, tuple(selected[0]), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.putText(annotated, 'RECORDED CLICK', (max(0, selected[0][0]-150), max(20, selected[0][1]-20)),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
    if not cv2.imwrite(str(output/'clicked.png'), annotated):
        raise ValueError('Failed to save click verification image')
    write_json(output/'report.json', report)
    print(f'XY error: {report["error_xy_norm_mm"]:.3f} mm; signed XY: {error[:2].tolist()} mm')
    print(f'Saved {output}. One-point observation only; no robot motion authorized.')


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc))
