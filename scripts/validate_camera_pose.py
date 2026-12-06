"""Score stationary physical RGB estimates against independent measurements.

Input JSON: {"schema_version":1,"cases":[{"image":"view.png","target":"rack",
"reference":{"range_m":0.6},"expected_colors":["red","green","blue"]}]}.
Reference range is optical-center to target-origin (board uses patterned center).
Use position_camera_m:[x,y,z] for a 3D reference; range alone is not 3D validation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.camera_calibration import board_from_definition, safe_image_path, score_reference
from pipette_sim.labware_pose import load_calibration
from pipette_sim.physical_print import load_physical_object_frames
from pipette_sim.physical_camera import load_profile, validate_session_match, write_json
from pipette_sim.physical_perception import observe_physical_frame
from pipette_sim.vision_config import load_vision_config
from pipette_sim.hsv_calibration import validate_hsv_profile


def error_stats(values):
    if not values:
        return None
    data = np.asarray(values)
    return dict(count=len(data), mean_m=float(data.mean()), rms_m=float(np.sqrt(np.mean(data**2))),
                p95_m=float(np.percentile(data, 95)), max_m=float(data.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements', type=Path)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--hsv-config', type=Path)
    parser.add_argument('--min-area', type=float)
    parser.add_argument('--position-threshold-m', type=float, default=.005)
    parser.add_argument('--range-threshold-m', type=float, default=.005)
    parser.add_argument('--orientation-threshold-deg', type=float, default=5.)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite([args.position_threshold_m, args.range_threshold_m, args.orientation_threshold_deg]).all() or min(args.position_threshold_m, args.range_threshold_m, args.orientation_threshold_deg) <= 0:
        parser.error('Error thresholds must be finite and positive')
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    dataset = json.loads(args.measurements.read_text(encoding='utf-8'))
    if dataset.get('schema_version') != 1 or not dataset.get('cases'):
        parser.error('Measurement manifest requires schema 1 and nonempty cases')
    calibration, profile = load_calibration(args.calibration), load_profile(args.profile)
    validate_session_match(calibration, profile)
    area = args.min_area if args.min_area is not None else (500. if args.hsv_config is None else None)
    geometry, vision = load_physical_object_frames(args.geometry), load_vision_config(args.hsv_config, area)
    validate_hsv_profile(vision, profile)
    definition = calibration['board_definition']
    board = board_from_definition(definition)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case in enumerate(dataset['cases']):
        if case.get('target') not in ('board', 'rack', 'dish'):
            raise ValueError('Measurement target must be board, rack or dish')
        image = cv2.imread(str(safe_image_path(args.measurements.parent, case['image'])))
        if image is None:
            raise ValueError(f'Cannot read measurement image {case["image"]}')
        # Boundary: references/expected colors are never perception inputs.
        prediction, annotated = observe_physical_frame(image, calibration, geometry, vision,
            target='board' if case['target'] == 'board' else 'labware', board=board, board_definition=definition)
        estimate = prediction['objects'][case['target']]
        reference = case.get('reference', {})
        score = score_reference(estimate, reference, args.position_threshold_m, args.range_threshold_m, args.orientation_threshold_deg)
        expected = case.get('expected_colors')
        if expected is not None and (not isinstance(expected, list) or not set(expected) <= {'red', 'green', 'blue'}):
            raise ValueError('expected_colors must list red/green/blue labels')
        colors_match = None if expected is None else set(expected) == set(prediction['observed_colors'])
        reference_range = reference.get('range_m')
        if reference_range is None and reference.get('position_camera_m') is not None:
            reference_range = float(np.linalg.norm(reference['position_camera_m']))
        row = dict(scene=index, image=case['image'], target=case['target'], reference=reference,
                   reference_notes=case.get('reference_notes', ''), reference_range_m=reference_range,
                   **score, prediction=prediction, expected_colors=expected, colors_match=colors_match)
        rows.append(row)
        if not cv2.imwrite(str(args.output_dir/f'scene_{index:04d}.png'), annotated):
            raise ValueError('Cannot save annotated evaluation image')
    counts = dict(Counter(row['outcome'] for row in rows))
    summary = dict(schema_version=1, scope='independent_stationary_physical_image_evaluation',
        scenes=len(rows), outcomes=counts, pose_acceptance_rate=sum(r['outcome'] != 'safe_rejected' for r in rows)/len(rows),
        thresholds=dict(position_error_m=args.position_threshold_m, range_error_m=args.range_threshold_m, orientation_error_deg=args.orientation_threshold_deg),
        position_errors=error_stats([r['position_error_m'] for r in rows if r['position_error_m'] is not None]),
        range_errors=error_stats([r['range_error_m'] for r in rows if r['range_error_m'] is not None]),
        color_presence_checks=sum(r['colors_match'] is not None for r in rows),
        color_presence_matches=sum(r['colors_match'] is True for r in rows),
        robot_motion_authorized=False,
        note='Range-only references do not validate 3D position. Colors score frame-level presence only, not tube association. All references are user measurements; their uncertainty is not inferred.')
    summary['by_target'] = {target: dict(Counter(r['outcome'] for r in rows if r['target'] == target))
                            for target in sorted({r['target'] for r in rows})}
    biases = [r['range_bias_m'] for r in rows if r['range_bias_m'] is not None]
    deltas = [r['position_delta_m'] for r in rows if r['position_delta_m'] is not None]
    summary['mean_range_bias_m'] = None if not biases else float(np.mean(biases))
    summary['mean_position_delta_camera_m'] = None if not deltas else np.mean(deltas,axis=0).tolist()
    summary['by_reference_range_rounded_cm'] = {}
    for label in sorted({f'{r["reference_range_m"]:.2f}' for r in rows if r['reference_range_m'] is not None}):
        subset = [r for r in rows if r['reference_range_m'] is not None and f'{r["reference_range_m"]:.2f}' == label]
        summary['by_reference_range_rounded_cm'][label] = dict(outcomes=dict(Counter(r['outcome'] for r in subset)),
            position_errors=error_stats([r['position_error_m'] for r in subset if r['position_error_m'] is not None]),
            range_errors=error_stats([r['range_error_m'] for r in subset if r['range_error_m'] is not None]))
    angles = [r['orientation_error_deg'] for r in rows if r['orientation_error_deg'] is not None]
    summary['orientation_errors'] = None if not angles else dict(count=len(angles), mean_deg=float(np.mean(angles)),
        p95_deg=float(np.percentile(angles,95)), max_deg=float(np.max(angles)))
    write_json(args.output_dir/'results.json', rows)
    write_json(args.output_dir/'summary.json', summary)
    text = ['# Independent physical camera pose evaluation', '', f'Scenes: {len(rows)}. Outcomes: {counts}.',
        f'Pose acceptance rate: {summary["pose_acceptance_rate"]:.1%}.',
        f'3D position error: {summary["position_errors"]}.', f'Range error: {summary["range_errors"]}.',
        f'Mean signed range bias: {summary["mean_range_bias_m"]} m. Orientation error: {summary["orientation_errors"]}.',
        f'Color presence matches: {summary["color_presence_matches"]}/{summary["color_presence_checks"]}.',
        '', summary['note'], 'No robot is connected. Pixel fit success does not establish measured accuracy.', '',
        '| Scene | Target | Outcome | Position error m | Range error m | Colors match |', '|---|---|---|---:|---:|---|']
    text.extend(f'| {r["scene"]} | {r["target"]} | {r["outcome"]} | {r["position_error_m"]} | {r["range_error_m"]} | {r["colors_match"]} |' for r in rows)
    (args.output_dir/'summary.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('Outcomes:', counts, '| report:', args.output_dir/'summary.md')
    return 0 if not counts.get('wrong_valid') and any(r['outcome'] == 'correct_valid' for r in rows) and not any(r['colors_match'] is False for r in rows) else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
