"""Fit physical camera intrinsics from saved ChArUco captures; no hardware/motion.

Refuses existing destinations. Pixel-review acceptance does not certify metric
distance, physical mount geometry, robot-base calibration, or aspiration safety.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from pipette_sim.camera_calibration import (board_from_definition, fit_intrinsics, read_calibration_dataset,
                                           rescale_board_definition)
from pipette_sim.labware_pose import camera_parameters
from pipette_sim.physical_camera import utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_dirs', type=Path, nargs='+',
                        help='one or more compatible capture directories; splits remain unchanged')
    parser.add_argument('--output-calibration', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='new report directory')
    parser.add_argument('--min-blur', type=float, default=50.)
    parser.add_argument('--max-reprojection-rms-px', type=float, default=.5)
    parser.add_argument('--measured-square-mm',type=float,
                        help='optional corrected uniform pitch for existing captures; originals stay unchanged')
    args = parser.parse_args()
    if args.output_dir.exists() or args.output_calibration.exists():
        parser.error('Choose new calibration/report paths; existing data is preserved')
    if args.max_reprojection_rms_px <= 0:
        parser.error('Reprojection threshold must be positive')
    datasets = [read_calibration_dataset(path, min_blur=args.min_blur) for path in args.capture_dirs]
    manifest, definition, board = datasets[0][:3]
    geometry_keys = ('dictionary', 'squares_x', 'squares_y', 'square_length_m', 'marker_length_m',
                     'marker_ids', 'border_bits', 'chessboard_corners_m', 'marker_corners_m')
    geometry = {key: definition.get(key) for key in geometry_keys}
    for path, (other_manifest, other_definition, _, _, _) in zip(args.capture_dirs[1:], datasets[1:]):
        if other_manifest['device_profile'] != manifest['device_profile']:
            raise ValueError(f'Capture profile differs across datasets: {path}')
        if {key: other_definition.get(key) for key in geometry_keys} != geometry:
            raise ValueError(f'Board geometry differs across datasets: {path}')
        first_controls = manifest['capture_metadata'].get('reported_controls', {})
        other_controls = other_manifest['capture_metadata'].get('reported_controls', {})
        for key in ('focus', 'zoom'):
            if (first_controls.get(key) is not None and other_controls.get(key) is not None
                    and abs(first_controls[key] - other_controls[key]) > .5):
                raise ValueError(f'Camera {key} differs across datasets: {path}')
    groups = {split: sum((dataset[3][split] for dataset in datasets), [])
              for split in ('train', 'validation')}
    observations = []
    for path, dataset in zip(args.capture_dirs, datasets):
        observations.extend(dict(capture_dir=str(path), **row) for row in dataset[4])
    if args.measured_square_mm is not None:
        definition = rescale_board_definition(definition,args.measured_square_mm)
        board = board_from_definition(definition)
    matrix, distortion, metrics = fit_intrinsics(groups['train'], groups['validation'], board,
        manifest['device_profile']['image_size_px'], max_rmse=args.max_reprojection_rms_px)
    profile = manifest['device_profile']
    calibration = dict(schema_version=1, scope='physical_intrinsics', camera=profile['camera'],
        image_size_px=profile['image_size_px'], camera_matrix=matrix.tolist(), distortion_coefficients=distortion.tolist(),
        distortion_model='opencv_brown_conrady_5', device_profile=profile,
        capture_metadata=manifest['capture_metadata'], created_utc=utc_now(), opencv_version=cv2.__version__,
        board_definition=definition,
        capture_manifests=[dict(capture_dir=str(path),
            sha256=hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()) for path in args.capture_dirs],
        T_base_from_camera=None,
        provenance=(f'ChArUco raw-image training fit across {len(args.capture_dirs)} compatible capture dataset(s), '
                    'declared measured print pitch; independent held-out pixel review'),
        review=metrics, robot_motion_authorized=False,
        status='pixel_review_passed_needs_metric_validation' if metrics['passes_pixel_review'] else 'pixel_review_failed_do_not_use')
    if args.measured_square_mm is not None:
        calibration['board_pitch_override_mm'] = args.measured_square_mm
    camera_parameters(calibration)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir/'observations.json', observations)
    write_json(args.output_dir/'summary.json', calibration)
    # A failed fit remains available for diagnosis, but never at the requested
    # active calibration destination. The physical preview refuses failed fits.
    if metrics['passes_pixel_review']:
        args.output_calibration.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output_calibration, calibration)
    lines = ['# Physical camera intrinsic calibration', '', f'Camera: {profile["model"]} ({profile["camera"]}).',
        f'Train/check views: {metrics["train_views"]}/{metrics["validation_views"]}.',
        f'Training RMS: {metrics["training_reprojection_rms_px"]:.4f} px.',
        f'Held-out RMS: {metrics["heldout_reprojection_rms_px"]:.4f} px.',
        f'Pixel review: **{metrics["passes_pixel_review"]}**, threshold {args.max_reprojection_rms_px} px.',
        '', 'Metric distance remains UNVALIDATED. No base transform, hand-eye or TCP calibration was inferred.',
        'Control readbacks and declared device identity require manual verification; OpenCV cannot authenticate a camera serial.',
        'See observations.json for per-image corner/blur/rejection metadata and summary.json for per-view errors and intrinsic uncertainty.']
    (args.output_dir/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines[2:7]))
    print('Calibration saved.' if metrics['passes_pixel_review'] else 'Pixel review failed: active calibration file was NOT created.')
    return 0 if metrics['passes_pixel_review'] else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
