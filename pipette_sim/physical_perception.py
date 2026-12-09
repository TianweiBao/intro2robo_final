"""Stationary RGB color/labware preview, explicitly without robot-base poses."""
from __future__ import annotations

from dataclasses import asdict

import cv2
import numpy as np

from .basin_vision import annotate_observations
from .camera_calibration import board_observation, board_pose
from .labware_pose import annotate_frames, estimate_labware
from .physical_camera import validate_session_match
from .transforms import RigidTransform
from .hsv_calibration import validate_hsv_profile


def observe_physical_frame(bgr, calibration, geometry, vision, *, target='labware', board=None,
                           board_definition=None, timestamp_s=None, diagnostic_only=False):
    """Only pixels, intrinsics and fixed local geometry. No measurements/robot state."""
    validate_session_match(calibration, calibration['device_profile'])
    bound_hsv = validate_hsv_profile(vision, calibration['device_profile'])
    pixel_review_passed = bool(calibration.get('review', {}).get('passes_pixel_review'))
    if not pixel_review_passed and not diagnostic_only:
        raise ValueError('Calibration has not passed held-out pixel review')
    if list(bgr.shape[1::-1]) != calibration['image_size_px']:
        raise ValueError('Image resolution differs from calibration; no resize is applied')
    colors = vision.observe(bgr, camera=calibration['camera'], timestamp_s=timestamp_s)
    result = dict(schema_version=1, scope='physical_camera_frame_preview',
        camera=calibration['camera'], robot_motion_authorized=False, base_positions_available=False,
        diagnostic_only=bool(diagnostic_only), intrinsic_pixel_review_passed=pixel_review_passed,
        colors=[asdict(o) for o in colors], observed_colors=sorted({o.color for o in colors}),
        hsv_config_id=vision.identifier, metric_accuracy_validated=False,
        hsv_camera_binding_present=bound_hsv, hsv_target_type=vision.target_type,
        note='Color regions are 2D observations, not tube identities/occupancy or 3D targets. Device identity is user-declared. Physical mounts must match supplied local geometry.')
    annotated = annotate_observations(bgr, colors)
    if target == 'board':
        if board is None or board_definition is None:
            raise ValueError('Board preview requires its captured definition')
        observed = board_observation(bgr, board)
        pose = board_pose(observed, board, calibration, board_definition)
        result.update(objects={'board': pose}, board_observation=observed)
        if pose['valid']:
            matrix = np.array(pose['T_camera_from_object'])
            rvec, _ = cv2.Rodrigues(matrix[:3, :3])
            cv2.drawFrameAxes(annotated, np.array(calibration['camera_matrix']), np.array(calibration['distortion_coefficients']),
                              rvec, matrix[:3, 3], .04)
    elif target == 'labware':
        # Estimate from RAW pixels, not the annotated preview.
        prediction = estimate_labware(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), calibration, geometry)
        objects = {}
        for name, obj in prediction['objects'].items():
            row = dict(valid=obj['valid'], reason=obj['status'], position_camera_m=None,
                       T_camera_from_object=obj['T_camera_from_object'],
                       contributing_ids=obj['contributing_ids'], flags=obj['flags'],
                       reprojection_rmse_px=obj['reprojection_rmse_px'],
                       distance_reference='rack_top_center' if name == 'rack' else 'inside_dish_floor_center')
            if obj['valid']:
                pose = RigidTransform(calibration['camera']+'_camera', name, obj['T_camera_from_object']).matrix
                point = pose[:3, 3]
                row.update(position_camera_m=point.tolist(), range_m=float(np.linalg.norm(point)), forward_depth_m=float(point[2]))
            objects[name] = row
        result.update(objects=objects, labware=prediction)
        annotated = cv2.cvtColor(annotate_frames(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), prediction, calibration), cv2.COLOR_RGB2BGR)
    else:
        raise ValueError('Target must be labware or board')
    labels = [
        ('DIAGNOSTIC ONLY | FAILED INTRINSIC REVIEW | NO ROBOT MOTION'
         if diagnostic_only and not pixel_review_passed else
         'CAMERA FRAME ONLY | NO ROBOT MOTION | metric accuracy requires independent validation')
    ]
    for name, obj in result['objects'].items():
        labels.append(f'{name}: {obj["reason"]}' + (f' | range {obj["range_m"]:.4f} m | Z {obj["forward_depth_m"]:.4f} m' if obj['valid'] else ' | no pose'))
    panel = np.full((len(labels)*24+12, bgr.shape[1], 3), 25, np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(panel, label, (8, (index+1)*24), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 225, 255), 1)
    return result, np.vstack((annotated, panel))
