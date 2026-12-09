"""Read-only RGB color and rack/dish (or ChArUco) frames from real images/video.

No robot connection. S saves raw/annotated RGB and current prediction; Q quits.
Use --image for a headless saved-image check, or an explicit --source/--source-env.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from pipette_sim.camera_calibration import board_from_definition
from pipette_sim.labware_pose import load_calibration
from pipette_sim.physical_print import load_physical_object_frames
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, resolve_source,
    source_arguments, utc_now, validate_session_match, write_json)
from pipette_sim.physical_perception import observe_physical_frame
from pipette_sim.vision_config import load_vision_config
from pipette_sim.hsv_calibration import validate_hsv_profile


def fitted_display_size(image, max_width=1280, max_height=720):
    """Return an aspect-preserving desktop size that shows the complete image."""
    height, width = image.shape[:2]
    scale = min(max_width/width, max_height/height, 1.)
    return max(1, round(width*scale)), max(1, round(height*scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--image', type=Path)
    # Source group is optional only for offline --image input.
    source_arguments(parser, required=False)
    parser.add_argument('--hsv-config', type=Path, help='saved per-camera HSV settings; otherwise unbound baseline')
    parser.add_argument('--min-area', type=float, help='explicit override; otherwise use saved settings (baseline: 500)')
    parser.add_argument('--geometry', type=Path, help='override recorded physical-print geometry; physical tag mounts still need measurement')
    parser.add_argument('--target', choices=('labware', 'board'), default='labware')
    parser.add_argument('--diagnostic-only', action='store_true',
                        help='allow a failed intrinsic review for labeled camera-only diagnostics; never authorizes motion')
    parser.add_argument('--display', action='store_true', help='also display offline image')
    parser.add_argument('--output-dir', type=Path, required=True, help='new directory for saved snapshots')
    args = parser.parse_args()
    if bool(args.image) == bool(args.source is not None or args.source_env):
        parser.error('Choose exactly one of --image or --source/--source-env')
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    calibration, profile = load_calibration(args.calibration), load_profile(args.profile)
    validate_session_match(calibration, profile)
    area = args.min_area if args.min_area is not None else (500. if args.hsv_config is None else None)
    vision, geometry = load_vision_config(args.hsv_config, area), load_physical_object_frames(args.geometry)
    if not validate_hsv_profile(vision, profile):
        print('Using unbound HSV baseline; collect/tune/validate physical colors for this camera.')
    definition = calibration['board_definition']
    # Reconstruct from the capture's exact board, including measured scale/IDs.
    board = board_from_definition(definition)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    count = 0
    def process(bgr, stamp, save=False):
        nonlocal count
        result, annotated = observe_physical_frame(bgr, calibration, geometry, vision, target=args.target,
            board=board, board_definition=definition, timestamp_s=stamp.get('received_monotonic_s'),
            diagnostic_only=args.diagnostic_only)
        result['timestamp'] = stamp
        if save:
            stem = f'frame_{count:05d}'
            for suffix, image in (('raw', bgr), ('annotated', annotated)):
                if not cv2.imwrite(str(args.output_dir/f'{stem}_{suffix}.png'), image):
                    raise ValueError('Could not write snapshot')
            write_json(args.output_dir/f'{stem}.json', result)
            count += 1
            print('Saved', stem, '| colors:', result['observed_colors'], '|', {k:v['reason'] for k,v in result['objects'].items()})
        return annotated
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError('Could not read image')
        annotated = process(image, dict(received_utc=utc_now(), timestamp_source='offline_file; exposure unavailable'), save=True)
        if args.display:
            window = 'Physical RGB pose preview'
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, *fitted_display_size(annotated))
            display = annotated.copy()
            cv2.rectangle(display, (0, 0), (display.shape[1]-1, display.shape[0]-1), (0, 220, 255), 3)
            cv2.imshow(window, display)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0
    camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend, focus=args.focus)
    try:
        bgr, stamp = camera.read()
        validate_session_match(calibration, profile, camera.metadata())
        validate_hsv_profile(vision, profile, camera.metadata())
        write_json(args.output_dir/'camera_session.json', camera.metadata())
        window = 'Physical RGB pose preview'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        print('S save snapshot | Q/Esc quit. Color regions do not identify occupied tube slots.')
        first_display = True
        while True:
            annotated = process(bgr, stamp)
            if first_display:
                display_size = fitted_display_size(annotated)
                cv2.resizeWindow(window, *display_size)
                print(f'Display scales the complete annotated {annotated.shape[1]}x{annotated.shape[0]} image to {display_size[0]}x{display_size[1]}; saved camera frames remain full resolution.')
                first_display = False
            display = annotated.copy()
            cv2.rectangle(display, (0, 0), (display.shape[1]-1, display.shape[0]-1), (0, 220, 255), 3)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('s'), ord('S')):
                process(bgr, stamp, save=True)
            bgr, stamp = camera.read()
            validate_session_match(calibration, profile, camera.metadata())
            validate_hsv_profile(vision, profile, camera.metadata())
    finally:
        camera.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
