"""Capture ChArUco train/check images from a physical webcam or explicit stream.

C: capture training view. V: capture independent validation view. Q/Esc: quit.
No robot connection. --probe checks source decoding without a calibration session.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.camera_calibration import DEFAULT_BOARD, board_observation, load_board, rescale_board_definition
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, resolve_source,
                                        source_arguments, utc_now, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    source_arguments(parser)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--board', type=Path, default=DEFAULT_BOARD)
    parser.add_argument('--measured-square-mm', type=float,
                        help='measured uniform printed square pitch; X/Y must agree; marker/point dimensions scale with print')
    parser.add_argument('--min-corners', type=int, default=12)
    parser.add_argument('--min-blur', type=float, default=50.)
    parser.add_argument('--probe', action='store_true', help='read one frame and report actual size, without GUI or dataset')
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if not args.probe and (not args.output_dir or args.measured_square_mm is None):
        parser.error('Capture requires a new --output-dir and --measured-square-mm after checking print scale')
    if args.output_dir and args.output_dir.exists() and not args.probe:
        parser.error('Choose a new capture directory; existing calibration data is preserved')
    definition, _ = load_board(args.board)
    if args.measured_square_mm is not None:
        if not np.isfinite(args.measured_square_mm) or args.measured_square_mm <= 0:
            parser.error('Measured square pitch must be finite and positive')
        definition = rescale_board_definition(definition,args.measured_square_mm)
        definition['physical_measurement']['recorded_utc'] = utc_now()
    camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend, focus=args.focus)
    try:
        bgr, stamp = camera.read()
        metadata = camera.metadata()
        print('Reported focus controls:', {k:metadata['reported_controls'][k] for k in ('autofocus','focus','zoom')})
        for warning in metadata['warnings']:
            print('Camera setting:', warning)
        if args.probe:
            print('Decoded BGR frame:', list(bgr.shape[1::-1]), '|', profile['device_label'], '|', camera.metadata()['backend'])
            print('Device identity is user-declared. A decoded frame does not prove network exposure freshness.')
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir/'images').mkdir()
        write_json(args.output_dir/'board_definition.json', definition)
        _, board = load_board(args.output_dir/'board_definition.json')
        manifest = dict(schema_version=1, purpose='physical_camera_intrinsics_capture',
            created_utc=utc_now(), device_profile=profile, capture_metadata=camera.metadata(),
            board_definition_sha256=hashlib.sha256((args.output_dir/'board_definition.json').read_bytes()).hexdigest(), images=[])
        write_json(args.output_dir/'manifest.json', manifest)
        print('C: training | V: independent validation | Q/Esc: finish. Move/tilt board across image, vary distance.')
        while True:
            observation = board_observation(bgr, board, min_corners=args.min_corners, min_blur=args.min_blur)
            view = bgr.copy()
            if observation['corner_count']:
                cv2.aruco.drawDetectedCornersCharuco(view, np.asarray(observation['corners_px'], np.float32).reshape(-1, 1, 2),
                    np.asarray(observation['charuco_ids'], np.int32).reshape(-1, 1))
            counts = {split: sum(row['split'] == split for row in manifest['images']) for split in ('train', 'validation')}
            label = f'{profile["camera"]} {observation["reason"]} | corners {observation["corner_count"]} blur {observation["blur_score"]:.0f} | train {counts["train"]} check {counts["validation"]}'
            cv2.putText(view, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            cv2.putText(view, 'C train | V check | Q quit | Confirm sharp LOCKED focus; no robot motion', (12, 51), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
            cv2.imshow('Physical camera calibration capture', view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), 27) or cv2.getWindowProperty('Physical camera calibration capture', cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('c'), ord('v')):
                if not observation['valid']:
                    print('Not saved:', observation['reason'])
                else:
                    relative = f'images/frame_{len(manifest["images"]):05d}.png'
                    # Exact duplicates across splits are not independent check images.
                    pixel_digest = hashlib.sha256(bgr.tobytes()).hexdigest()
                    if any(row['pixel_sha256'] == pixel_digest for row in manifest['images']):
                        print('Not saved: duplicate image; move the board')
                    else:
                        if not cv2.imwrite(str(args.output_dir/relative), bgr):
                            raise ValueError('Failed to save raw calibration image')
                        manifest['images'].append(dict(image=relative, split='train' if key == ord('c') else 'validation',
                            sha256=hashlib.sha256((args.output_dir/relative).read_bytes()).hexdigest(), pixel_sha256=pixel_digest,
                            timestamp=stamp, observation=observation, camera_metadata=camera.metadata()))
                        manifest['capture_metadata'] = camera.metadata()
                        write_json(args.output_dir/'manifest.json', manifest)
                        print('Saved', relative, manifest['images'][-1]['split'])
            bgr, stamp = camera.read()
    finally:
        camera.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
