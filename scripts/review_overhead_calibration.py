"""Offline annotation/coverage/model review. Writes separate, unaccepted candidates."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from pipette_sim.camera_calibration import matched_points, read_calibration_dataset
from pipette_sim.stationary_targeting import pixel_to_base_plane
from scripts.calibrate_plate_grid_extrinsic import solve_plate_pose
from pipette_sim.artifact_paths import repo_artifact_path


def refine_hole(gray, pixel):
    """Dark-core contour centroids at multiple thresholds, close to operator click.

    This is a diagnostic proposal, not a replacement for operator labels. A
    reflective hole's dark core is not guaranteed to be its geometric center.
    """
    x, y = np.round(pixel).astype(int)
    radius = 7
    patch = gray[y-radius:y+radius+1, x-radius:x+radius+1]
    if patch.shape != (15, 15):
        raise ValueError('Hole patch crosses image boundary')
    centers = []
    for threshold in (65, 85, 105, 125):
        contours, _ = cv2.findContours((patch < threshold).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        candidates = []
        for contour in contours:
            moments = cv2.moments(contour)
            if not 2 <= moments['m00'] <= 65:
                continue
            center = np.array([moments['m10'], moments['m01']])/moments['m00']
            distance = np.linalg.norm(center-radius)
            if distance <= 4:
                candidates.append((distance, center))
        if candidates:
            center = min(candidates, key=lambda row: row[0])[1]
            centers.append(center + [x-radius, y-radius])
    if len(centers) < 3 or np.max(np.std(centers, axis=0)) > .75:
        return list(pixel), dict(proposed=False, reason='ambiguous dark core')
    proposed = np.mean(centers, axis=0)
    return proposed.tolist(), dict(proposed=True, shift_px=(proposed-pixel).tolist(),
                                   threshold_std_px=np.std(centers, axis=0).tolist())


def evaluate(calibration, points, original_points, fit, check, base, targets):
    plate_pose, _ = solve_plate_pose(points, calibration, fit, check)
    pose = base @ plate_pose
    # Score untouched original check clicks, even for refined fitting proposals.
    _, original_rows = solve_plate_pose(points, calibration, fit, check)
    checks = []
    for point in original_points:
        if point['label'] in check:
            expected = (base @ np.r_[point['point_plate_m'], 1])[:3]
            observed = pixel_to_base_plane(point['pixel_xy'], calibration, pose, expected[2])
            checks.append(float(np.linalg.norm(observed[:2]-expected[:2])*1000))
    elevated = []
    for target in targets:
        observed = pixel_to_base_plane(target['pixel_xy'], calibration, pose, target['expected_m'][2])
        error = (observed-target['expected_m'])*1000
        elevated.append(dict(source=target['source'], hole=target['hole'],
                             height_mm=target['expected_m'][2]*1000,
                             error_xy_mm=error[:2].tolist(), error_mm=float(np.linalg.norm(error[:2]))))
    return dict(T_base_from_camera=pose.tolist(),
                original_plate_check_max_mm=max(checks), elevated_replay=elevated,
                refined_plate_rows=original_rows, accepted_for_hardware=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if ROOT not in output.parents or output.exists():
        parser.error('Choose a new output directory inside this repository')
    output.mkdir(parents=True)
    capture = ROOT/'outputs/calibration_overhead-c920_20261208T231423831151Z/intrinsic_captures'
    candidate_dir = ROOT/'outputs/overhead_grid_1inch_candidate_2026-12-08'
    calibration = json.loads((capture.parent/'intrinsics_candidate.json').read_text())
    clicks = json.loads((candidate_dir/'plate_clicks_candidate.json').read_text())
    registration = json.loads((candidate_dir/'registration_candidate.json').read_text())
    fixture = json.loads((ROOT/'config/physical_plate_frame.json').read_text())
    base = np.array(fixture['base_mount']['T_base_from_plate']['matrix'], float)
    image_path = repo_artifact_path(clicks['image'])
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != clicks['image_sha256']:
        raise ValueError('Plate image hash mismatch')
    raw = cv2.imread(str(image_path))
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    original = clicks['points']
    refined = copy.deepcopy(original)
    proposals = []
    overlay = raw.copy()
    for old, new in zip(original, refined):
        new['pixel_xy'], detail = refine_hole(gray, old['pixel_xy'])
        proposals.append(dict(label=old['label'], original=old['pixel_xy'],
                              candidate=new['pixel_xy'], **detail))
        point = tuple(np.round(old['pixel_xy']).astype(int))
        cv2.drawMarker(overlay, point, (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.circle(overlay, tuple(np.round(new['pixel_xy']).astype(int)), 3, (0, 255, 0), 1)
        cv2.putText(overlay, str(old['label']), (point[0]+6, point[1]-5),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 0, 0), 1)
    cv2.imwrite(str(output/'plate_annotations.png'), overlay)
    # Enlarged native pixel crops: no geometric evidence comes from interpolation.
    tiles = []
    for point in original:
        x, y = np.round(point['pixel_xy']).astype(int)
        tile = cv2.resize(raw[y-10:y+11, x-10:x+11], (126, 126), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(tile, (63, 63), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(tile, str(point['label']), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(output/'hole_crops.png'), np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    manifest, definition, board, groups, observations = read_calibration_dataset(capture)
    corners = np.vstack([row['corners_px'] for row in groups['train']])
    coverage = raw.copy()
    for x, y in corners:
        cv2.circle(coverage, (round(x), round(y)), 2, (0, 255, 0), -1)
    cv2.imwrite(str(output/'intrinsic_corner_coverage.png'), coverage)
    grid = json.loads((candidate_dir/'plate_grid_points_candidate.json').read_text())
    targets = []
    for stamp, filename in [('003531675323','report_height_corrected.json'), ('004107457929','report.json'),
                            ('004345453923','report.json'), ('002630243927','report.json')]:
        path = ROOT/'outputs'/('overhead_height_check_20261209T'+stamp+'Z')/filename
        target = json.loads(path.read_text())
        point = next(p for p in grid['points'] if p['label'] == target['hole'])
        expected = (base @ np.r_[np.array(point['grid_steps_xy'])*grid['grid_pitch_m'],
                                target['height_above_plate_mm']/1000, 1])[:3]
        targets.append(dict(source=str(path), hole=target['hole'], pixel_xy=target['pixel_xy'], expected_m=expected))
    variants = [('original', calibration)]
    train_pairs = [matched_points(row, board) for row in groups['train']]
    for name, flags in [('fixed_k3', cv2.CALIB_FIX_K3),
                        ('fixed_k3_zero_tangential', cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)]:
        rms, matrix, distortion, _, _ = cv2.calibrateCamera(
            [p[0] for p in train_pairs], [p[1] for p in train_pairs],
            tuple(calibration['image_size_px']), None, None, flags=flags)
        squared = []
        for row in groups['validation']:
            objects, pixels = matched_points(row, board)
            ok, rv, tv = cv2.solvePnP(objects, pixels, matrix, distortion)
            if not ok:
                raise ValueError('Validation pose fit failed')
            predicted = cv2.projectPoints(objects, rv, tv, matrix, distortion)[0].reshape(-1, 2)
            squared.extend(np.sum((predicted-pixels)**2, axis=1).tolist())
        candidate = copy.deepcopy(calibration)
        candidate.update(camera_matrix=matrix.tolist(), distortion_coefficients=distortion.ravel().tolist())
        candidate['review']['training_reprojection_rms_px'] = float(rms)
        candidate['review']['heldout_reprojection_rms_px'] = float(np.sqrt(np.mean(squared)))
        candidate['review']['passes_pixel_review'] = bool(rms <= .5 and np.sqrt(np.mean(squared)) <= .5)
        candidate['status'] = 'offline_model_comparison_not_accepted'
        (output/(name+'_intrinsics.json')).write_text(json.dumps(candidate, indent=2)+'\n')
        variants.append((name, candidate))
    results = []
    for name, intrinsics in variants:
        for annotation, points in [('original_clicks', original), ('dark_core_proposal', refined)]:
            score = evaluate(intrinsics, points, original, registration['fit_labels'],
                             registration['check_labels'], base, targets)
            score.update(model=name, annotations=annotation,
                         heldout_intrinsic_rms_px=intrinsics['review']['heldout_reprojection_rms_px'])
            results.append(score)
    report = dict(scope='offline_overhead_annotation_and_geometry_review',
                  measured_pitch_mm=25.4, original_data_preserved=True, active_configuration_changed=False,
                  robot_motion_authorized=False, target_placement_uncertainty_quantified=False,
                  intrinsic_train_corner_bounds_px=[corners.min(axis=0).tolist(), corners.max(axis=0).tolist()],
                  intrinsic_training_corners_right_of_900=int(np.sum(corners[:,0]>900)),
                  intrinsic_training_corner_count=len(corners), proposals=proposals, models=results,
                  limitations=['Model comparison reuses previously inspected check data; fresh validation is needed',
                               'Dark-core centroids are diagnostic proposals, not guaranteed geometric hole centers',
                               'Ruler/plumb-line uncertainty is unquantified; physical target placement cannot be proved from an RGB image'])
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    refined_clicks = copy.deepcopy(clicks)
    refined_clicks['points'] = refined
    refined_clicks['annotation_review'] = 'Unaccepted dark-core proposals; originals preserved separately'
    (output/'plate_clicks_dark_core_proposal.json').write_text(json.dumps(refined_clicks, indent=2)+'\n')
    print('Training corner bounds:', report['intrinsic_train_corner_bounds_px'])
    print('Training corners right of x=900:', report['intrinsic_training_corners_right_of_900'], '/', len(corners))
    for row in results:
        print(row['model'], row['annotations'], 'intrinsic check RMS', round(row['heldout_intrinsic_rms_px'],4),
              'plate check max mm', round(row['original_plate_check_max_mm'],3),
              'elevated mm', [round(t['error_mm'],3) for t in row['elevated_replay']])
    print('Saved', output, '; no candidate accepted or active calibration modified.')


if __name__ == '__main__':
    main()
