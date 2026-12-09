"""Fit a stationary camera pose from clicked, known plate-grid hole centers.

The solve produces T_plate_from_camera. A base-frame transform is composed only
from the separately declared T_base_from_plate and inherits its validation status.
No robot connection, configuration mutation, or motion authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.labware_pose import load_calibration
from pipette_sim.transforms import validate_transform_matrix


def _noncollinear(points):
    xy = np.asarray([point['point_plate_m'][:2] for point in points], float)
    return len(xy) >= 4 and np.linalg.matrix_rank(xy[1:] - xy[0]) == 2


def solve_plate_pose(points, calibration, fit_labels, validation_labels):
    by_label = {int(point['label']): point for point in points}
    if len(by_label) != len(points):
        raise ValueError('Clicked labels must be unique')
    if set(fit_labels) & set(validation_labels):
        raise ValueError('Fit and validation labels must be disjoint')
    missing = (set(fit_labels) | set(validation_labels)) - set(by_label)
    if missing:
        raise ValueError(f'Selected labels are missing clicks: {sorted(missing)}')
    fit = [by_label[label] for label in fit_labels]
    validation = [by_label[label] for label in validation_labels]
    if not _noncollinear(fit) or not _noncollinear(validation):
        raise ValueError('Fit and validation selections must each be non-collinear')
    matrix = np.asarray(calibration['camera_matrix'], float)
    distortion = np.asarray(calibration['distortion_coefficients'], float)
    objects = np.asarray([point['point_plate_m'] for point in fit], np.float64)
    pixels = np.asarray([point['pixel_xy'] for point in fit], np.float64)
    ok, rvec, tvec = cv2.solvePnP(objects, pixels, matrix, distortion, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('SQPnP plate pose solve failed')
    rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, matrix, distortion, rvec, tvec)
    rotation_camera_from_plate = cv2.Rodrigues(rvec)[0]
    camera_from_plate = np.eye(4)
    camera_from_plate[:3, :3] = rotation_camera_from_plate
    camera_from_plate[:3, 3] = tvec.ravel()
    plate_from_camera = np.linalg.inv(camera_from_plate)
    selected = fit + validation
    all_objects = np.asarray([point['point_plate_m'] for point in selected], float)
    all_pixels = np.asarray([point['pixel_xy'] for point in selected], float)
    projected = cv2.projectPoints(all_objects, rvec, tvec, matrix, distortion)[0].reshape(-1, 2)
    pixel_errors = np.linalg.norm(projected - all_pixels, axis=1)
    origin_plate = plate_from_camera[:3, 3]
    rotation_plate_from_camera = plate_from_camera[:3, :3]
    rows = []
    for point, pixel_error in zip(selected, pixel_errors):
        pixel = np.asarray(point['pixel_xy'], float).reshape(1, 1, 2)
        normalized = cv2.undistortPoints(pixel, matrix, distortion).reshape(2)
        direction_plate = rotation_plate_from_camera @ np.array([normalized[0], normalized[1], 1.])
        if abs(direction_plate[2]) < 1e-9:
            raise ValueError('Camera ray is parallel to plate')
        distance = -origin_plate[2] / direction_plate[2]
        if distance <= 0:
            raise ValueError('Plate intersection is behind camera')
        intersection = origin_plate + distance * direction_plate
        reference = np.asarray(point['point_plate_m'], float)
        plane_error = float(np.linalg.norm(intersection[:2] - reference[:2]))
        rows.append(dict(label=int(point['label']), split='fit' if point in fit else 'validation',
            reference_plate_m=reference.tolist(), clicked_pixel_xy=point['pixel_xy'],
            projected_pixel_xy=projected[len(rows)].tolist(), reprojection_error_px=float(pixel_error),
            ray_intersection_plate_m=intersection.tolist(), plane_position_error_m=plane_error))
    return plate_from_camera, rows


def _stats(values):
    values = np.asarray(values, float)
    return dict(count=len(values), rms=float(np.sqrt(np.mean(values**2))),
                mean=float(np.mean(values)), max=float(np.max(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clicks', type=Path)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--plate-frame', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    clicks = json.loads(args.clicks.read_text(encoding='utf-8'))
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    plate_frame = json.loads(args.plate_frame.read_text(encoding='utf-8'))
    calibration = load_calibration(args.calibration)
    if clicks.get('schema_version') != 1 or clicks.get('purpose') != 'plate_grid_pixel_correspondences':
        raise ValueError('Not a plate-grid click file')
    image_path = Path(clicks['image'])
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != clicks.get('image_sha256'):
        raise ValueError('Annotated source image changed after clicking')
    if list(calibration['image_size_px']) != clicks.get('image_size_px'):
        raise ValueError('Click image size differs from intrinsic calibration')
    if selection.get('schema_version') != 1 or selection.get('purpose') != 'plate_grid_extrinsic_fit_selection':
        raise ValueError('Invalid fit/validation selection')
    fit_labels = [int(label) for label in selection['fit_labels']]
    validation_labels = [int(label) for label in selection['validation_labels']]
    plate_from_camera, rows = solve_plate_pose(clicks['points'], calibration, fit_labels, validation_labels)
    validation = [row for row in rows if row['split'] == 'validation']
    pixel_stats = _stats([row['reprojection_error_px'] for row in validation])
    plane_stats = _stats([row['plane_position_error_m'] for row in validation])
    max_plane = float(selection['max_validation_plane_error_m'])
    max_pixel = float(selection['max_validation_reprojection_error_px'])
    passed = plane_stats['max'] <= max_plane and pixel_stats['max'] <= max_pixel
    declared = plate_frame['base_mount'].get('T_base_from_plate')
    if declared is None:  # Backward compatibility for earlier measurement manifests.
        declared = plate_frame['base_mount']['T_base_from_plate_provisional']
    base_from_plate = validate_transform_matrix(declared['matrix'])
    base_from_camera = base_from_plate @ plate_from_camera
    dependency_validated = str(declared.get('status', '')).startswith('validated')
    result = dict(schema_version=1, scope='stationary_side_camera_plate_grid_extrinsic',
        passed=passed, robot_motion_authorized=False,
        inputs=dict(clicks=str(args.clicks), selection=str(args.selection), calibration=str(args.calibration),
                    plate_frame=str(args.plate_frame), image_sha256=clicks['image_sha256']),
        fit_labels=fit_labels, validation_labels=validation_labels,
        excluded_labels=selection.get('excluded_labels', {}), rows=rows,
        thresholds=dict(validation_plane_position_error_m=max_plane,
                        validation_reprojection_error_px=max_pixel),
        validation_stats=dict(plane_position_error_m=plane_stats, reprojection_error_px=pixel_stats),
        T_plate_from_side_camera=dict(matrix=plate_from_camera.tolist(), status='validated' if passed else 'rejected'),
        T_base_from_side_camera=dict(matrix=base_from_camera.tolist(),
            status='validated' if passed and dependency_validated else
                   ('provisional_plate_base_alignment' if passed else 'rejected'),
            dependency_status=declared.get('status'),
            plate_base_rotation_uncertainty_bound_deg=declared.get('rotation_uncertainty_bound_deg')),
        limitations=[
            'The nominal plate/base rotation carries the declared yaw uncertainty bound and must be included in workspace error budgets.',
            'Manual pixel clicks and a single stationary image validate the plate plane, not arbitrary 3D workspace points.',
            'This result does not authorize autonomous robot motion or validate a wrist-camera or TCP transform.'])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    summary = ['# Side-camera plate-grid extrinsic', '', f'Plate-frame solve: **{"PASS" if passed else "FAIL"}**.',
        f'Fit/held-out points: {len(fit_labels)}/{len(validation_labels)}.',
        f'Held-out plane error: RMS {plane_stats["rms"]*1000:.3f} mm; max {plane_stats["max"]*1000:.3f} mm.',
        f'Held-out reprojection error: RMS {pixel_stats["rms"]:.3f} px; max {pixel_stats["max"]:.3f} px.', '',
        'T_plate_from_side_camera is the validated result of this check.',
        ('T_base_from_side_camera is validated within the declared plate/base alignment bound.'
         if passed and dependency_validated else
         'T_base_from_side_camera remains provisional because T_base_from_plate is not accuracy-certified.'),
        'This report does not authorize autonomous robot motion.']
    (args.output_dir/'summary.md').write_text('\n'.join(summary)+'\n', encoding='utf-8')
    print('PASS' if passed else 'FAIL', '|', args.output_dir/'summary.md')
    return 0 if passed else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError, cv2.error) as exc:
        raise SystemExit(str(exc))
