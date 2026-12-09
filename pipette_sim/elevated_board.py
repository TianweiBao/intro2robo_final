"""Measured, face-up horizontal ChArUco fixture geometry. No hardware API."""
import cv2
import numpy as np

from .stationary_targeting import pixel_to_base_plane


def backing_corner_anchors(reference):
    """Convert measured backing-surface distances to plate-hole offsets.

    One backing corner is plumb over a known hole; its straight reference edge
    is parallel to the 1..9 row. Measurements are two perpendicular distances
    on the top face, not camera-derived coordinates or nominal backing size.
    """
    if reference.get('corner_plumb_aligned') is not True or reference.get('edge_parallel_checked') is not True:
        raise ValueError('Confirm backing corner plumb alignment and edge parallelism')
    along_sign = {'toward_1':1,'toward_9':-1}.get(reference.get('edge_direction'))
    inward_sign = {'toward_14_10':1,'away_from_14_10':-1}.get(reference.get('board_interior_direction'))
    if along_sign is None or inward_sign is None:
        raise ValueError('Specify reference edge direction and board interior side in plate coordinates')
    anchors = []
    for point in reference.get('intersections',[]):
        along,inward = point.get('along_edge_mm'),point.get('perpendicular_inward_mm')
        if (not isinstance(along,(int,float)) or not isinstance(inward,(int,float))
                or not np.isfinite([along,inward]).all() or min(along,inward)<0):
            raise ValueError('Measure finite nonnegative along-edge and perpendicular-inward distances to each printed intersection')
        anchors.append(dict(corner_id=point['corner_id'],plate_hole=reference.get('origin_plate_hole'),
                            offset_plate_xy_mm=[inward_sign*inward,along_sign*along],
                            height_above_plate_mm=point.get('height_above_plate_mm')))
    if len(anchors)!=2:
        raise ValueError('Measure both printed intersections relative to the fixed backing reference')
    return anchors


def measured_board_points(corners_m, references, grid, level_checked, uncertainty_mm):
    """Map board corners from two mechanically measured plate XY anchors.

    Printed +X is right and +Y is down as viewed from above. For a face-up
    horizontal print their XY basis has negative determinant in plate +Z-up.
    The two anchors determine translation/yaw; scale comes ONLY from print size.
    """
    corners = np.asarray(corners_m, float)
    if corners.ndim != 2 or corners.shape[1] != 3 or not np.isfinite(corners).all():
        raise ValueError('Finite Nx3 board corners required')
    if (not level_checked or not isinstance(uncertainty_mm,(int,float))
            or not np.isfinite(uncertainty_mm) or uncertainty_mm <= 0):
        raise ValueError('Confirm a level face-up board and provide positive measurement uncertainty')
    if len(references) != 2:
        raise ValueError('Two independent measured anchor references required')
    anchors = []
    labels = {point['label']: point for point in grid['points']}
    for reference in references:
        identifier = reference.get('corner_id')
        label = reference.get('plate_hole')
        offset = np.asarray(reference.get('offset_plate_xy_mm'), float)
        height = reference.get('height_above_plate_mm')
        if (type(identifier) is not int or not 0 <= identifier < len(corners)
                or label not in labels or offset.shape != (2,) or not np.isfinite(offset).all()
                or height is None or not np.isfinite(height) or height <= 0):
            raise ValueError('Each anchor needs a valid corner ID, plate hole, measured XY offsets and positive height')
        xy = np.asarray(labels[label]['grid_steps_xy'])*grid['grid_pitch_m'] + offset/1000
        anchors.append((identifier, xy, height/1000))
    if anchors[0][0] == anchors[1][0]:
        raise ValueError('Anchor IDs must differ')
    if abs(anchors[0][2]-anchors[1][2])*1000 > 1.:
        raise ValueError('Anchor heights differ by over 1 mm; level the board, do not average away tilt')
    first, second = anchors
    reflection = np.diag([1., -1.])
    board_delta = reflection @ (corners[second[0], :2]-corners[first[0], :2])
    measured_delta = second[1]-first[1]
    baseline = np.linalg.norm(board_delta)
    if baseline < .08:
        raise ValueError('Choose anchors at least 80 mm apart on the board')
    baseline_error_mm = float((np.linalg.norm(measured_delta)-baseline)*1000)
    if abs(baseline_error_mm) > 2*uncertainty_mm:
        raise ValueError('Measured anchor spacing disagrees with printed board; recheck IDs, pitch and offsets')
    angle = np.arctan2(measured_delta[1], measured_delta[0])-np.arctan2(board_delta[1], board_delta[0])
    cosine, sine = np.cos(angle), np.sin(angle)
    mapping = np.array([[cosine,-sine],[sine,cosine]]) @ reflection
    # Treat both noisy endpoints symmetrically, without fitting a print-scale change.
    translation = np.mean([xy-mapping@corners[identifier,:2] for identifier,xy,_ in anchors], axis=0)
    points = np.c_[corners[:,:2] @ mapping.T + translation,
                   np.full(len(corners), np.mean([item[2] for item in anchors]))]
    return points, dict(anchor_baseline_error_mm=baseline_error_mm,
                        XY_basis_determinant=float(np.linalg.det(mapping)),
                        height_above_plate_mm=float(points[0,2]*1000),
                        reference_uncertainty_mm=float(uncertainty_mm),
                        limitation='Anchor errors, level and print scale affect all derived corner coordinates; excluded corner pixels are not independent fixture metrology')


def fit_and_score(points, calibration, old_pose):
    """Fit explicit fit points; retain separately selected check pixels."""
    fit = [point for point in points if point['split'] == 'fit']
    check = [point for point in points if point['split'] == 'check']
    if len(fit) < 8 or len(check) < 4:
        raise ValueError('At least eight fit and four check points required')
    objects = np.asarray([p['base_m'] for p in fit], float)
    if np.linalg.matrix_rank(objects-objects.mean(axis=0)) != 3:
        raise ValueError('Fit must include noncoplanar plate and elevated points')
    pixels = np.asarray([p['pixel_xy'] for p in fit], float)
    matrix = np.asarray(calibration['camera_matrix'], float)
    distortion = np.asarray(calibration['distortion_coefficients'], float)
    ok, rotation, translation = cv2.solvePnP(objects,pixels,matrix,distortion,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError('Noncoplanar pose fit failed')
    rotation, translation = cv2.solvePnPRefineLM(objects,pixels,matrix,distortion,rotation,translation)
    camera_from_base = np.eye(4)
    camera_from_base[:3,:3] = cv2.Rodrigues(rotation)[0]
    camera_from_base[:3,3] = translation.ravel()
    pose = np.linalg.inv(camera_from_base)
    all_objects = np.asarray([p['base_m'] for p in points])
    if np.any((all_objects @ camera_from_base[:3,:3].T + camera_from_base[:3,3])[:,2] <= 0):
        raise ValueError('Fitted camera places reference points behind image plane')
    rows = []
    for point in points:
        expected = np.asarray(point['base_m'])
        predicted = pixel_to_base_plane(point['pixel_xy'],calibration,pose,expected[2])
        original = pixel_to_base_plane(point['pixel_xy'],calibration,old_pose,expected[2])
        rows.append(dict(label=point['label'],split=point['split'],group=point['group'],
                         expected_base_mm=(expected*1000).tolist(),pixel_xy=point['pixel_xy'],
                         candidate_error_xy_mm=((predicted-expected)[:2]*1000).tolist(),
                         candidate_error_mm=float(np.linalg.norm(predicted[:2]-expected[:2])*1000),
                         original_error_mm=float(np.linalg.norm(original[:2]-expected[:2])*1000)))
    maximum = max(row['candidate_error_mm'] for row in rows if row['split']=='check')
    plate_maximum = max(row['candidate_error_mm'] for row in rows if row['split']=='check' and row['group']=='plate')
    return dict(schema_version=1,camera='overhead',scope='measured_noncoplanar_registration_candidate',
                T_base_from_overhead_camera=pose.tolist(),
                passed_plate_plane_review=plate_maximum<=2.,plate_check_max_mm=plate_maximum,
                rows=rows,check_max_mm=maximum,passes_saved_point_review=maximum<=2.,
                working_height_validated=False,robot_motion_authorized=False,accepted_for_hardware=False,
                limitation='Same fixture-derived checks share anchor uncertainty; fresh independent physical validation required')
