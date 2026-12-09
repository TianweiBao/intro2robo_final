"""ChArUco observations, intrinsic fitting and independent camera-frame scoring.

No camera/robot/simulator state is accepted by the perception calculations.
Physical measurements are evaluation inputs, applied only after prediction.
"""
from __future__ import annotations

import hashlib
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from .labware_pose import camera_parameters, project, rotation_error_deg
from .physical_camera import autofocus_enabled
from .transforms import make_transform_matrix, transform_points_matrix

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOARD = ROOT / 'aruco/calibration/board_definition.json'


def load_board(path=DEFAULT_BOARD):
    definition = json.loads(Path(path).read_text(encoding='utf-8'))
    return definition, board_from_definition(definition)


def rescale_board_definition(definition, measured_square_mm):
    """Uniform measured pitch override; do not alter the original capture files."""
    if not np.isfinite(measured_square_mm) or measured_square_mm <= 0:
        raise ValueError('Measured square pitch must be finite and positive')
    result = copy.deepcopy(definition)
    factor = measured_square_mm/1000/result['square_length_m']
    for key in ('square_length_m','marker_length_m'):
        result[key] *= factor
    for key in ('pattern_size_m','chessboard_corners_m','marker_corners_m'):
        if key in result:
            result[key] = (np.asarray(result[key])*factor).tolist()
    result['physical_measurement'] = dict(square_pitch_mm=measured_square_mm,
        source='user-reported measured print; uniform X/Y scale required, not independently verified')
    board_from_definition(result)
    return result


def board_from_definition(definition):
    if definition.get('schema_version') != 1 or definition.get('units') != 'meters':
        raise ValueError('Board must use schema 1 and meters')
    x, y = definition['squares_x'], definition['squares_y']
    square, marker = definition['square_length_m'], definition['marker_length_m']
    ids = np.asarray(definition['marker_ids'])
    if (type(x) is not int or type(y) is not int or min(x, y) < 3
            or not np.isfinite([square, marker]).all() or not 0 < marker < square
            or ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(ids) != x*y//2 or len(set(ids.tolist())) != len(ids)
            or definition.get('border_bits') != 1):
        raise ValueError('Invalid board dimensions, marker IDs or border')
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, definition['dictionary']))
    if (ids < 0).any() or (ids >= len(dictionary.bytesList)).any():
        raise ValueError('Board IDs outside dictionary')
    board = cv2.aruco.CharucoBoard((x, y), square, marker, dictionary, ids.astype(np.int32))
    board.setLegacyPattern(bool(definition.get('legacy_pattern', False)))
    # Serialized object points guard against accidental size/layout edits. When
    # changing measured pitch uniformly, regenerate points with the same board API.
    for key, actual in (('chessboard_corners_m', board.getChessboardCorners()),
                        ('marker_corners_m', np.asarray(board.getObjPoints()))):
        if key in definition and not np.allclose(np.asarray(definition[key]), actual, rtol=0, atol=1e-7):
            raise ValueError(f'Board {key} disagrees with dimensions/layout; regenerate its point definition')
    return board


def board_observation(bgr, board, *, min_corners=12, min_blur=50.):
    if not 4 <= min_corners <= len(board.getChessboardCorners()) or not np.isfinite(min_blur) or min_blur < 0:
        raise ValueError('Invalid minimum corner count or blur threshold')
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR image')
    corners, ids, marker_corners, marker_ids = cv2.aruco.CharucoDetector(board).detectBoard(bgr)
    count = 0 if ids is None else len(ids)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    valid, reason = True, 'ok'
    points = np.empty((0, 2)) if corners is None else corners.reshape(-1, 2)
    span = np.ptp(points, axis=0)/np.array(bgr.shape[1::-1]) if count else np.zeros(2)
    if count < min_corners:
        valid, reason = False, 'too_few_charuco_corners'
    elif board.checkCharucoCornersCollinear(ids):
        valid, reason = False, 'collinear_charuco_corners'
    elif blur < min_blur:
        valid, reason = False, 'blur_score_below_threshold'
    elif np.prod(span) < .01:
        valid, reason = False, 'corners_cover_too_little_image'
    return dict(valid=valid, reason=reason, corners_px=points.tolist(),
        charuco_ids=[] if ids is None else ids.ravel().tolist(),
        marker_ids=[] if marker_ids is None else marker_ids.ravel().tolist(),
        corner_count=count, blur_score=blur, span_fraction_xy=span.tolist(),
        center_fraction_xy=(points.mean(axis=0)/np.array(bgr.shape[1::-1])).tolist() if count else None)


def matched_points(observation, board):
    ids = np.asarray(observation['charuco_ids'], np.int32)
    pixels = np.asarray(observation['corners_px'], np.float32).reshape(-1, 2)
    if (len(ids) < 4 or len(set(ids.tolist())) != len(ids) or len(ids) != len(pixels)
            or (ids < 0).any() or (ids >= len(board.getChessboardCorners())).any()
            or not np.isfinite(pixels).all()):
        raise ValueError('Invalid ChArUco corner correspondence')
    return np.asarray(board.getChessboardCorners()[ids], np.float32), pixels


def board_pose(observation, board, calibration, definition):
    """Pixel-only planar fit. Ambiguous different 6DOF solutions safely reject."""
    if not observation['valid']:
        return dict(valid=False, reason=observation['reason'])
    matrix, distortion, _ = camera_parameters(calibration)
    objects, pixels = matched_points(observation, board)
    result = cv2.solvePnPGeneric(objects, pixels, matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for rvec, tvec in zip(result[1], result[2]):
        rotation, _ = cv2.Rodrigues(rvec)
        pose = make_transform_matrix(rotation, tvec.ravel())
        if (transform_points_matrix(pose, objects)[:, 2] <= 0).any():
            continue
        rmse = float(np.sqrt(np.mean(np.sum((project(objects, pose, matrix, distortion)-pixels)**2, axis=1))))
        candidates.append((rmse, pose))
    candidates.sort(key=lambda p: p[0])
    if not candidates:
        return dict(valid=False, reason='no_front_board_pose')
    rmse, pose = candidates[0]
    if rmse > 1.5:
        return dict(valid=False, reason='board_reprojection_error', reprojection_rmse_px=rmse)
    if len(candidates) > 1:
        second_error, second = candidates[1]
        if second_error-rmse < .15 and (rotation_error_deg(pose, second) > 5
                                      or np.linalg.norm(pose[:3, 3]-second[:3, 3]) > .002):
            return dict(valid=False, reason='board_pose_ambiguous', reprojection_rmse_px=rmse)
    center = [definition['squares_x']*definition['square_length_m']/2,
              definition['squares_y']*definition['square_length_m']/2, 0]
    point = transform_points_matrix(pose, center)
    return dict(valid=True, reason='ok', T_camera_from_object=pose.tolist(),
                position_camera_m=point.tolist(), forward_depth_m=float(point[2]),
                range_m=float(np.linalg.norm(point)), distance_reference='patterned_board_center',
                reprojection_rmse_px=rmse)


def fit_intrinsics(train, validation, board, image_size, *, min_train=12, min_validation=5, max_rmse=.5):
    """Fit declared train observations only; validation extrinsics never refit K/D."""
    if not np.isfinite(max_rmse) or max_rmse <= 0:
        raise ValueError('Reprojection threshold must be finite and positive')
    if len(train) < min_train or len(validation) < min_validation:
        raise ValueError(f'Need at least {min_train} accepted training and {min_validation} independent validation views')
    centers = np.array([x['center_fraction_xy'] for x in train])
    areas = np.array([np.prod(x['span_fraction_xy']) for x in train])
    if (np.ptp(centers, axis=0) < .12).any() or areas.max()/max(areas.min(), 1e-12) < 1.3:
        raise ValueError('Insufficient image coverage/distance diversity: vary position and board size in image')
    pairs = [matched_points(x, board) for x in train]
    rms, matrix, distortion, rvecs, tvecs, std_intrinsics, _, per_view = cv2.calibrateCameraExtended(
        [p[0] for p in pairs], [p[1] for p in pairs], tuple(image_size), None, None)
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError('Calibration returned nonfinite parameters')
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rvecs])
    if (np.ptp(normals[:, :2], axis=0) < .15).any():
        raise ValueError('Insufficient board tilt diversity about both image axes')
    errors, residuals = [], []
    for observation in validation:
        objects, pixels = matched_points(observation, board)
        ok, rvec, tvec = cv2.solvePnP(objects, pixels, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError('Held-out pose fit failed')
        rotation, _ = cv2.Rodrigues(rvec)
        pose = make_transform_matrix(rotation, tvec.ravel())
        if (transform_points_matrix(pose, objects)[:, 2] <= 0).any():
            raise ValueError('Held-out points behind camera')
        squared = np.sum((project(objects, pose, matrix, distortion)-pixels)**2, axis=1)
        residuals.extend(squared.tolist())
        errors.append(float(np.sqrt(np.mean(squared))))
    heldout_rms = float(np.sqrt(np.mean(residuals)))
    metrics = dict(training_reprojection_rms_px=float(rms), heldout_reprojection_rms_px=heldout_rms,
        training_view_rmse_px=per_view.ravel().tolist(), validation_view_rmse_px=errors,
        std_intrinsics=std_intrinsics.ravel().tolist(), train_views=len(train), validation_views=len(validation),
        center_span_fraction_xy=np.ptp(centers, axis=0).tolist(),
        board_normal_span_xy=np.ptp(normals[:, :2], axis=0).tolist(),
        max_reprojection_rms_px=max_rmse,
        passes_pixel_review=bool(rms <= max_rmse and heldout_rms <= max_rmse),
        metric_accuracy_validated=False,
        note='Held-out poses fit their own extrinsics with fixed K/D. Pixel residuals do not validate metric scale or distance.')
    return matrix, distortion.ravel(), metrics


def safe_image_path(root, relative):
    path = (Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Image path escapes dataset directory')
    return path


def read_calibration_dataset(directory, *, min_corners=12, min_blur=50.):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('purpose') != 'physical_camera_intrinsics_capture':
        raise ValueError('Not a physical calibration capture manifest')
    board_path = directory/'board_definition.json'
    if hashlib.sha256(board_path.read_bytes()).hexdigest() != manifest['board_definition_sha256']:
        raise ValueError('Board definition changed since capture')
    definition, board = load_board(board_path)
    groups, rows, hashes = dict(train=[], validation=[]), [], set()
    previous_controls = None
    for item in manifest['images']:
        path = safe_image_path(directory, item['image'])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            raise ValueError('Duplicate image bytes across calibration views; collect distinct views')
        hashes.add(digest)
        if item.get('sha256') != digest:
            raise ValueError(f'Capture image hash mismatch: {item["image"]}')
        bgr = cv2.imread(str(path))
        if bgr is None or list(bgr.shape[1::-1]) != manifest['device_profile']['image_size_px']:
            raise ValueError('Unreadable image or mixed image sizes in calibration dataset')
        if item['split'] not in groups:
            raise ValueError('Declare train/validation split at capture')
        camera_metadata = item.get('camera_metadata', {})
        controls = camera_metadata.get('reported_controls', {})
        if autofocus_enabled(controls.get('autofocus'), camera_metadata.get('backend')):
            raise ValueError('Autofocus reported enabled during capture: lock focus and recapture')
        if previous_controls:
            for key in ('focus', 'zoom'):
                if controls.get(key) is not None and previous_controls.get(key) is not None and abs(controls[key]-previous_controls[key]) > .5:
                    raise ValueError(f'Camera {key} changed during capture; recapture with fixed optics')
        previous_controls = controls
        observation = board_observation(bgr, board, min_corners=min_corners, min_blur=min_blur)
        rows.append(dict(image=item['image'], split=item['split'], **observation))
        if observation['valid']:
            groups[item['split']].append(observation)
    return manifest, definition, board, groups, rows


def score_reference(prediction, reference, position_threshold=.005, range_threshold=.005, orientation_threshold_deg=5.):
    """Score AFTER prediction. Range-only references cannot certify 3D position."""
    target, value, reference_pose = None, None, None
    if reference.get('rotation_camera_from_target') is not None:
        reference_pose = make_transform_matrix(reference['rotation_camera_from_target'])
    if reference.get('position_camera_m') is not None:
        target = np.asarray(reference['position_camera_m'], float)
        if target.shape != (3,) or not np.isfinite(target).all() or target[2] <= 0:
            raise ValueError('Reference position must be finite camera-frame XYZ with Z>0')
    if reference.get('range_m') is not None:
        value = float(reference['range_m'])
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Reference range must be finite and positive')
    if target is None and value is None:
        raise ValueError('Independent reference range_m or position_camera_m is required')
    if not prediction['valid']:
        return dict(outcome='safe_rejected', reason=prediction['reason'], position_error_m=None, range_error_m=None,
                    orientation_error_deg=None, position_delta_m=None, range_bias_m=None)
    point = np.asarray(prediction['position_camera_m'], float)
    errors = {}
    if target is not None:
        errors['position_error_m'] = float(np.linalg.norm(point-target))
    if value is not None:
        errors['range_error_m'] = float(abs(np.linalg.norm(point)-value))
    if reference_pose is not None:
        errors['orientation_error_deg'] = rotation_error_deg(np.asarray(prediction['T_camera_from_object']), reference_pose)
    passed = (errors.get('position_error_m', 0) <= position_threshold and errors.get('range_error_m', 0) <= range_threshold
              and errors.get('orientation_error_deg', 0) <= orientation_threshold_deg)
    return dict(outcome='correct_valid' if passed else 'wrong_valid', position_error_m=errors.get('position_error_m'),
                range_error_m=errors.get('range_error_m'),
                orientation_error_deg=errors.get('orientation_error_deg'),
                position_delta_m=None if target is None else (point-target).tolist(),
                range_bias_m=None if value is None else float(np.linalg.norm(point)-value),
                validation_scope='3D_position' if 'position_error_m' in errors else 'range_only')
