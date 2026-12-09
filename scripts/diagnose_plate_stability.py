"""Hands-off camera/base stability sample from known plate pixels. No robot API.

Tracks reference pixels with forward/backward LK checks. Image movement does not
identify which physical component moved, and is not a metric calibration pass.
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
from pipette_sim.physical_camera import PhysicalCamera, load_profile, resolve_source, source_arguments, write_json


def track_reference(reference_gray, current_gray, points, max_fb_px=.5):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        reference_gray, current_gray, points, None, winSize=(21, 21), maxLevel=3)
    back, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray, reference_gray, tracked, None, winSize=(21, 21), maxLevel=3)
    good = (status.ravel().astype(bool) & backward_status.ravel().astype(bool)
            & (np.linalg.norm(back-points, axis=2).ravel() < max_fb_px))
    selected = points.reshape(-1, 2)[good]
    valid = len(selected) >= 8 and np.linalg.matrix_rank(selected-selected.mean(axis=0)) >= 2
    shift = (tracked-points).reshape(-1, 2)[good]
    return dict(valid=bool(valid), tracked_points=int(good.sum()),
                median_shift_xy_px=np.median(shift, axis=0).astype(float).tolist() if valid else None,
                median_shift_magnitude_px=float(np.median(np.linalg.norm(shift, axis=1))) if valid else None)


def summarize(rows):
    valid = [r for r in rows if r['valid']]
    shifts = np.array([r['median_shift_xy_px'] for r in valid])
    return dict(samples=len(rows), usable_samples=len(valid),
                status='measured' if valid else 'insufficient_reference_coverage',
                max_median_shift_from_first_sample_px=float(np.max(np.linalg.norm(shifts-shifts[0], axis=1))) if valid else None,
                shift_span_xy_px=np.ptp(shifts, axis=0).tolist() if valid else None,
                note='Image stability only. A constant displacement from the calibration reference still requires re-registration; this does not qualify metric accuracy or robot motion.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    source_arguments(parser)
    parser.add_argument('--reference-clicks', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--settle-s', type=float, default=5.)
    parser.add_argument('--duration-s', type=float, default=8.)
    args = parser.parse_args()
    if not (np.isfinite(args.settle_s) and 0 <= args.settle_s <= 20 and
            np.isfinite(args.duration_s) and 2 <= args.duration_s <= 30):
        parser.error('Use settle 0..20 s and sample duration 2..30 s')
    if args.output_dir.exists() or ROOT not in args.output_dir.resolve().parents:
        parser.error('Choose a new output directory inside this project')
    clicks = json.loads(args.reference_clicks.read_text(encoding='utf-8'))
    reference_image = Path(clicks['image'])
    if hashlib.sha256(reference_image.read_bytes()).hexdigest() != clicks['image_sha256']:
        raise ValueError('Reference image hash changed')
    reference = cv2.imread(str(reference_image), cv2.IMREAD_GRAYSCALE)
    profile = load_profile(args.profile)
    if list(reference.shape[1::-1]) != profile['image_size_px']:
        raise ValueError('Reference and requested camera resolution differ')
    points = [p['pixel_xy'] for p in clicks['points']]
    args.output_dir.mkdir(parents=True)
    camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend, focus=args.focus)
    try:
        write_json(args.output_dir/'camera_session.json', camera.metadata())
        print(f'Hands off bench/laptop/tripod. Settling for {args.settle_s:g} seconds...', flush=True)
        until = time.monotonic()+args.settle_s
        while time.monotonic() < until:
            camera.read()
        start = time.monotonic(); next_sample = start; rows = []; worst = -1.; first_shift = None
        print(f'Recording {args.duration_s:g} seconds automatically...', flush=True)
        while time.monotonic()-start < args.duration_s:
            frame, stamp = camera.read()
            now = time.monotonic()
            if now < next_sample:
                continue
            next_sample = now+.2
            row = track_reference(reference, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), points)
            row.update(elapsed_s=now-start, timestamp=stamp)
            rows.append(row)
            if len(rows) == 1 and not cv2.imwrite(str(args.output_dir/'first_raw.png'), frame):
                raise ValueError('Could not save first frame')
            if row['valid']:
                shift = np.array(row['median_shift_xy_px'])
                if first_shift is None: first_shift = shift
                movement = float(np.linalg.norm(shift-first_shift))
                if movement > worst:
                    worst = movement
                    if not cv2.imwrite(str(args.output_dir/'most_shifted_raw.png'), frame):
                        raise ValueError('Could not save shifted frame')
        report = dict(schema_version=1, scope='hands_off_plate_pixel_stability',
                      reference_clicks=str(args.reference_clicks),
                      reference_image_sha256=clicks['image_sha256'], settle_s=args.settle_s,
                      duration_s=args.duration_s, robot_motion_authorized=False,
                      active_calibration_modified=False, summary=summarize(rows), rows=rows)
        write_json(args.output_dir/'report.json', report)
        print(json.dumps(report['summary'], indent=2), flush=True)
        print('Saved', args.output_dir/'report.json', flush=True)
    finally:
        camera.close()
    return 0 if report['summary']['usable_samples'] else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, cv2.error) as exc:
        raise SystemExit(str(exc))
