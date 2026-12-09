"""Focus a camera or capture ChArUco train/check images from a physical source.

C: capture training view. V: capture independent validation view. Q/Esc: quit.
No robot connection. --probe checks one frame. --focus-assist opens a live,
read-only setup view without creating a calibration dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.camera_calibration import DEFAULT_BOARD, board_observation, load_board, rescale_board_definition
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, resolve_source,
                                        source_arguments, utc_now, write_json)
from pipette_sim.realsense_camera import open_calibration_camera
from pipette_sim.calibration_display import instruction_view


def coverage_roi_missing(observations, roi):
    """ROI corners outside the convex hull of saved training detections."""
    if roi is None:
        return []
    left, top, right, bottom = roi
    required = [(left, top), (right, top), (right, bottom), (left, bottom)]
    points = [point for observation in observations for point in observation['corners_px']]
    if len(points) < 3:
        return required
    hull = cv2.convexHull(np.asarray(points, np.float32).reshape(-1, 1, 2))
    return [point for point in required if cv2.pointPolygonTest(hull, point, False) < 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    source_arguments(parser, allow_realsense=True)
    parser.add_argument('--guided', action='store_true', help='S collects train then check views and finishes at the target counts')
    parser.add_argument('--train-views', type=int, default=24)
    parser.add_argument('--check-views', type=int, default=8)
    parser.add_argument('--coverage-roi', type=int, nargs=4, metavar=('LEFT','TOP','RIGHT','BOTTOM'),
                        help='require training corner hull to cover this raw-pixel working region')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--board', type=Path, default=DEFAULT_BOARD)
    parser.add_argument('--measured-square-mm', type=float,
                        help='measured uniform printed square pitch; X/Y must agree; marker/point dimensions scale with print')
    parser.add_argument('--min-corners', type=int, default=12)
    parser.add_argument('--min-blur', type=float, default=50.)
    parser.add_argument('--probe', action='store_true', help='read one frame and report actual size, without GUI or dataset')
    parser.add_argument('--focus-assist', action='store_true',
                        help='live full-frame and center-detail views with ChArUco/blur feedback; saves nothing')
    args = parser.parse_args()
    if args.guided and (args.train_views < 12 or args.check_views < 5):
        parser.error('Guided capture needs at least 12 train and 5 independent check views')
    profile = load_profile(args.profile)
    if args.coverage_roi is not None:
        left, top, right, bottom = args.coverage_roi
        width, height = profile['image_size_px']
        if not (0 <= left < right < width and 0 <= top < bottom < height):
            parser.error('--coverage-roi must lie inside the raw image')
    if args.focus is not None:
        profile['controls'].update(autofocus=0, focus=args.focus)
    if args.probe and args.focus_assist:
        parser.error('--probe and --focus-assist are mutually exclusive')
    collecting = not args.probe and not args.focus_assist
    if collecting and (not args.output_dir or args.measured_square_mm is None):
        parser.error('Capture requires a new --output-dir and --measured-square-mm after checking print scale')
    if args.output_dir and args.output_dir.exists() and collecting:
        parser.error('Choose a new capture directory; existing calibration data is preserved')
    definition, board = load_board(args.board)
    if args.measured_square_mm is not None:
        if not np.isfinite(args.measured_square_mm) or args.measured_square_mm <= 0:
            parser.error('Measured square pitch must be finite and positive')
        definition = rescale_board_definition(definition,args.measured_square_mm)
        definition['physical_measurement']['recorded_utc'] = utc_now()
    factory = open_calibration_camera if args.backend == 'realsense' else PhysicalCamera
    camera = factory(resolve_source(args), profile, backend=args.backend, focus=args.focus)
    try:
        bgr, stamp = camera.read()
        metadata = camera.metadata()
        if metadata.get('serial_number'):
            print('SDK camera identity:', metadata.get('device_name'), '| serial:', metadata['serial_number'])
        print('Reported focus controls:', {k:metadata['reported_controls'][k] for k in ('autofocus','focus','zoom')})
        for warning in metadata['warnings']:
            print('Camera setting:', warning)
        if args.probe:
            print('Decoded BGR frame:', list(bgr.shape[1::-1]), '|', profile['device_label'], '|', camera.metadata()['backend'])
            print('Reported stream:', {'fourcc': metadata['reported_fourcc'], 'fps': metadata['reported_fps']})
            print('Reported controls:', metadata['reported_controls'])
            print('Device identity is user-declared. A decoded frame does not prove network exposure freshness.')
            return 0
        if args.focus_assist:
            full_window = 'Camera focus assist - full frame'
            detail_window = 'Camera focus assist - center 50 percent'
            cv2.namedWindow(full_window, cv2.WINDOW_NORMAL)
            cv2.namedWindow(detail_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(full_window, 1100, 840)
            cv2.resizeWindow(detail_window, 820, 650)
            print('Focus assist saves nothing. Put the stationary board at working distance, rotate the physical lens slowly, and press Q/Esc when sharp.')
            while True:
                observation = board_observation(bgr, board, min_corners=args.min_corners, min_blur=args.min_blur)
                view = bgr.copy()
                if observation['corner_count']:
                    cv2.aruco.drawDetectedCornersCharuco(view,
                        np.asarray(observation['corners_px'], np.float32).reshape(-1, 1, 2),
                        np.asarray(observation['charuco_ids'], np.int32).reshape(-1, 1))
                color = (0, 220, 0) if observation['valid'] else (0, 180, 255)
                label = (f'{observation["reason"]} | corners {observation["corner_count"]}/24 | '
                         f'blur {observation["blur_score"]:.0f} (need >= {args.min_blur:.0f})')
                cv2.putText(view, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
                cv2.putText(view, 'Board stationary, fill 50-70% of frame; rotate lens slowly; Q quits',
                            (12, 60), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
                height, width = bgr.shape[:2]
                center = bgr[height//4:3*height//4, width//4:3*width//4]
                detail = cv2.resize(center, (width, height), interpolation=cv2.INTER_NEAREST)
                cv2.putText(detail, '2x center detail - judge printed edges here', (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 255), 2)
                cv2.imshow(full_window, instruction_view(view, 'STEP 1 - CHECK FOCUS (no photos saved here)', [
                    'Put the ChArUco board at the distance where the rack will normally be.',
                    'Hold it still. If the printed edges are sharp, leave the lens alone.',
                    'If blurry, slowly turn the physical lens; use the detail window to judge edges.',
                    'When sharp: select this window and press Q to finish this step.',
                    'NEXT: board captures - 24 training views, then 8 new check views.'
                ], status=label, color=color))
                cv2.imshow(detail_window, instruction_view(detail, 'FOCUS DETAIL - magnified center only', [
                    'Use this magnified view to judge the printed black/white edges.',
                    'This window saves nothing. Press Q when focus is sharp.'
                ], status=label, color=color, width=820, max_image_height=460))
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), ord('Q'), 27):
                    break
                if (cv2.getWindowProperty(full_window, cv2.WND_PROP_VISIBLE) < 1
                        or cv2.getWindowProperty(detail_window, cv2.WND_PROP_VISIBLE) < 1):
                    break
                bgr, stamp = camera.read()
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir/'images').mkdir()
        write_json(args.output_dir/'board_definition.json', definition)
        _, board = load_board(args.output_dir/'board_definition.json')
        manifest = dict(schema_version=1, purpose='physical_camera_intrinsics_capture',
            created_utc=utc_now(), device_profile=profile, capture_metadata=camera.metadata(),
            board_definition_sha256=hashlib.sha256((args.output_dir/'board_definition.json').read_bytes()).hexdigest(), images=[])
        write_json(args.output_dir/'manifest.json', manifest)
        feedback = 'No photos saved yet. Hold the board still, then press S.' if args.guided else 'No photos saved yet.'
        feedback_until = 0.
        capture_window = 'Physical camera calibration capture'
        cv2.namedWindow(capture_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(capture_window, 1100, 900)
        print('C: training | V: independent validation | Q/Esc: finish. Move/tilt board across image, vary distance.')
        if args.guided:
            print(f'Guided: S saves {args.train_views} training views, then {args.check_views} new check poses. Fit runs next in the workflow.')
        print(f'Display is a scaled view of the complete {profile["image_size_px"][0]}x{profile["image_size_px"][1]} frame; saved PNGs remain full resolution.')
        while True:
            observation = board_observation(bgr, board, min_corners=args.min_corners, min_blur=args.min_blur)
            view = bgr.copy()
            height, width = view.shape[:2]
            for fraction in (1/3, 2/3):
                cv2.line(view, (round(width*fraction), 0), (round(width*fraction), height), (90, 90, 90), 1)
                cv2.line(view, (0, round(height*fraction)), (width, round(height*fraction)), (90, 90, 90), 1)
            if observation['corner_count']:
                cv2.aruco.drawDetectedCornersCharuco(view, np.asarray(observation['corners_px'], np.float32).reshape(-1, 1, 2),
                    np.asarray(observation['charuco_ids'], np.int32).reshape(-1, 1))
            counts = {split: sum(row['split'] == split for row in manifest['images']) for split in ('train', 'validation')}
            missing = coverage_roi_missing(
                [row['observation'] for row in manifest['images'] if row['split'] == 'train'], args.coverage_roi)
            train_ready = counts['train'] >= args.train_views and not missing
            covered_cells = set()
            for row in manifest['images']:
                center = row['observation'].get('center_fraction_xy')
                if center:
                    covered_cells.add((min(2, int(center[0]*3)), min(2, int(center[1]*3))))
            label = f'{profile["camera"]} {observation["reason"]} | corners {observation["corner_count"]} blur {observation["blur_score"]:.0f} | train {counts["train"]} check {counts["validation"]}'
            cv2.putText(view, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            if observation['center_fraction_xy']:
                center = observation['center_fraction_xy']
                span = observation['span_fraction_xy']
                geometry = (f'center {center[0]:.2f},{center[1]:.2f} | span {span[0]:.2f},{span[1]:.2f} '
                            f'| covered grid cells {len(covered_cells)}/9')
            else:
                geometry = f'center/span unavailable | covered grid cells {len(covered_cells)}/9'
            cv2.putText(view, geometry, (12, 51), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
            hint = (f'S save: {"NEW CHECK POSE" if train_ready else "TRAIN"} | Q quit' if args.guided else
                    'C train | V check | Q quit | Fill all 9 grid cells; include span >=0.40 views')
            cv2.putText(view, hint,
                        (12, 75), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
            cv2.rectangle(view, (0, 0), (width-1, height-1), (0, 220, 255), 3)
            if args.coverage_roi is not None:
                left, top, right, bottom = args.coverage_roi
                cv2.rectangle(view, (left, top), (right, bottom), (0,180,255) if missing else (0,220,0), 2)
                cv2.putText(view, f'TRAIN corner coverage: {4-len(missing)}/4 ROI corners', (12,100),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0,220,255), 1)
                for point in missing:
                    cv2.drawMarker(view, point, (0,0,255), cv2.MARKER_CROSS, 20, 2)
            if args.guided:
                # S saves training until the count AND ROI coverage are met (train_ready).
                training = not train_ready
                title = (f'STEP 2 - TRAINING: {counts["train"]}/{args.train_views} saved' if training else
                         f'STEP 2 - NEW CHECK POSES: {counts["validation"]}/{args.check_views} saved')
                ready = ('READY - press S to save one photo' if observation['valid'] else
                         'WAIT - '+observation['reason'].replace('_',' '))
                instructions = [
                    'Pick up the board; keep its backing flat and the printed pattern visible.',
                    'Between photos: move to a NEW image position, including edges and corners.',
                    'Tilt left/right AND up/down. Use several distances, including working distance.',
                    'Hold still, then press S once. Keep the camera/tripod and lens fixed.',
                    (f'Collect {args.train_views} different training views first.' if counts['train'] < args.train_views else
                     'Add training views covering the red-cross ROI corners.' if training else
                     f'Training is complete. Use {args.check_views} NEW poses for this independent check set.'),
                    'After both counts are complete, fitting starts automatically. Q stops early.',
                    feedback if time.monotonic() < feedback_until else f'Board centers visited {len(covered_cells)}/9 grid areas.'
                ]
            else:
                title = 'CAMERA INTRINSIC CAPTURE'
                ready = label
                instructions = ['C: save training | V: save check | Q: finish',
                                'Move/tilt the board across the image; vary distance. Keep camera fixed.']
            cv2.imshow(capture_window, instruction_view(view, title, instructions, status=ready,
                       color=(0,220,0) if observation['valid'] else (0,180,255)))
            key = cv2.waitKey(1) & 0xff
            if args.guided and key in (ord('s'), ord('S')):
                key = ord('v') if train_ready else ord('c')
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(capture_window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('c'), ord('C'), ord('v'), ord('V')):
                if not observation['valid']:
                    print('Not saved:', observation['reason'])
                    feedback = 'NOT SAVED: '+observation['reason'].replace('_',' ')
                    feedback_until = time.monotonic()+5.
                else:
                    relative = f'images/frame_{len(manifest["images"]):05d}.png'
                    # Exact duplicates across splits are not independent check images.
                    pixel_digest = hashlib.sha256(bgr.tobytes()).hexdigest()
                    if any(row['pixel_sha256'] == pixel_digest for row in manifest['images']):
                        print('Not saved: duplicate image; move the board')
                        feedback = 'NOT SAVED: duplicate image. Move/tilt the board before the next photo.'
                        feedback_until = time.monotonic()+5.
                    else:
                        if not cv2.imwrite(str(args.output_dir/relative), bgr):
                            raise ValueError('Failed to save raw calibration image')
                        manifest['images'].append(dict(image=relative, split='train' if key in (ord('c'), ord('C')) else 'validation',
                            sha256=hashlib.sha256((args.output_dir/relative).read_bytes()).hexdigest(), pixel_sha256=pixel_digest,
                            timestamp=stamp, observation=observation, camera_metadata=camera.metadata()))
                        manifest['capture_metadata'] = camera.metadata()
                        write_json(args.output_dir/'manifest.json', manifest)
                        print('Saved', relative, manifest['images'][-1]['split'])
                        feedback = 'PHOTO SAVED - move/tilt the board to a different pose.'
                        feedback_until = time.monotonic()+4.
                        if args.guided:
                            train_count = sum(row['split'] == 'train' for row in manifest['images'])
                            check_count = sum(row['split'] == 'validation' for row in manifest['images'])
                            after_missing = coverage_roi_missing(
                                [row['observation'] for row in manifest['images'] if row['split'] == 'train'], args.coverage_roi)
                            if train_count >= args.train_views and not after_missing and not train_ready:
                                print('Training complete. Use NEW board poses for the independent check set.')
                            elif train_count >= args.train_views and after_missing:
                                print('Keep collecting TRAIN views; working-region corners not covered:', after_missing)
                            if train_count >= args.train_views and not after_missing and check_count >= args.check_views:
                                print('Guided capture complete.')
                                break
            bgr, stamp = camera.read()
    finally:
        camera.close()
        cv2.destroyAllWindows()
    if args.coverage_roi is not None and coverage_roi_missing(
            [row['observation'] for row in manifest['images'] if row['split'] == 'train'], args.coverage_roi):
        raise ValueError('Working-region training coverage incomplete; saved images preserved, fitting not authorized')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
