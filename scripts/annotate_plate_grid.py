"""Click known plate-grid hole centers in a saved full-resolution camera image.

Left click records the prompted hole. Right click or U undoes the last click.
K skips an obscured hole. S saves after every point is clicked or skipped,
provided each split retains four non-collinear points. Q/Esc cancels.
No robot connection and no motion commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def load_grid_spec(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    points = value.get('points', [])
    labels = [point.get('label') for point in points]
    coordinates = [point.get('grid_steps_xy') for point in points]
    if (value.get('schema_version') != 1 or value.get('frame') != 'plate'
            or not isinstance(value.get('grid_pitch_m'), (int, float))
            or not np.isfinite(value['grid_pitch_m']) or value['grid_pitch_m'] <= 0
            or len(points) < 8 or len(labels) != len(set(labels))):
        raise ValueError('Grid specification requires schema 1, unique labels, positive pitch and at least 8 points')
    for point, coordinate in zip(points, coordinates):
        if (point.get('split') not in ('fit', 'validation') or not isinstance(coordinate, list)
                or len(coordinate) != 2 or any(type(item) is not int for item in coordinate)):
            raise ValueError('Each grid point requires integer [x,y] steps and fit/validation split')
    if len({tuple(coordinate) for coordinate in coordinates}) != len(coordinates):
        raise ValueError('Grid coordinates must be unique')
    for split in ('fit', 'validation'):
        selected = np.asarray([p['grid_steps_xy'] for p in points if p['split'] == split], float)
        if len(selected) < 4 or np.linalg.matrix_rank(selected[1:] - selected[0]) < 2:
            raise ValueError(f'{split} points must contain at least four non-collinear coordinates')
    return value


def parse_roi(text, width, height):
    if text is None:
        return 0, 0, width, height
    try:
        x, y, w, h = (int(item) for item in text.split(','))
    except (TypeError, ValueError) as exc:
        raise ValueError('ROI must be x,y,width,height integers') from exc
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError('ROI lies outside the image')
    return x, y, w, h


def validate_click_coverage(spec, clicks):
    if len(clicks) != len(spec['points']):
        raise ValueError('Account for every prompted hole first (click or K to skip)')
    for split in ('fit', 'validation'):
        selected = np.asarray([p['grid_steps_xy'] for p, click in zip(spec['points'], clicks)
                               if click is not None and p['split'] == split], float)
        if len(selected) < 4 or np.linalg.matrix_rank(selected[1:] - selected[0]) < 2:
            raise ValueError(f'{split} needs at least four visible, non-collinear holes; undo skips with U')


def display_size(width, height, max_width=1280, max_height=800):
    scale = min(max_width/width, max_height/height)
    return max(1, round(width*scale)), max(1, round(height*scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--roi', help='optional x,y,width,height crop in original pixels')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    spec = load_grid_spec(args.points)
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError('Could not read image')
    height, width = image.shape[:2]
    x0, y0, roi_width, roi_height = parse_roi(args.roi, width, height)
    shown_width, shown_height = display_size(roi_width, roi_height)
    scale_x, scale_y = roi_width/shown_width, roi_height/shown_height
    clicks = []
    window = 'Plate grid annotation'

    def mouse(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(spec['points']):
            clicks.append([x0 + x*scale_x, y0 + y*scale_y])
        elif event == cv2.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, mouse)
    saved = False
    while True:
        crop = image[y0:y0+roi_height, x0:x0+roi_width]
        view = cv2.resize(crop, (shown_width, shown_height), interpolation=cv2.INTER_AREA)
        for index, pixel in enumerate(clicks):
            if pixel is None:
                continue
            x = round((pixel[0]-x0)/scale_x)
            y = round((pixel[1]-y0)/scale_y)
            label = spec['points'][index]['label']
            cv2.circle(view, (x, y), 7, (0, 255, 0), 2)
            cv2.putText(view, str(label), (x+9, y-9), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)
        if len(clicks) < len(spec['points']):
            point = spec['points'][len(clicks)]
            prompt = f'HOLE {point["label"]}, grid {point["grid_steps_xy"]}: click center | K skip hidden | U undo'
        else:
            prompt = 'All holes accounted for: S saves | right-click/U undoes | Q cancels'
        cv2.rectangle(view, (0, 0), (view.shape[1]-1, 44), (0, 0, 0), -1)
        cv2.putText(view, prompt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 220, 255), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(20) & 0xff
        if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord('u'), ord('U')) and clicks:
            clicks.pop()
        if key in (ord('k'), ord('K')) and len(clicks) < len(spec['points']):
            print('Skipped hidden hole', spec['points'][len(clicks)]['label'])
            clicks.append(None)
        if key in (ord('s'), ord('S')) and len(clicks) == len(spec['points']):
            try:
                validate_click_coverage(spec, clicks)
            except ValueError as exc:
                print(str(exc), flush=True)
                continue
            rows = []
            for point, pixel in zip(spec['points'], clicks):
                if pixel is None:
                    continue
                rows.append({**point, 'point_plate_m': [point['grid_steps_xy'][0]*spec['grid_pitch_m'],
                                                        point['grid_steps_xy'][1]*spec['grid_pitch_m'], 0.0],
                             'pixel_xy': pixel})
            result = dict(schema_version=1, purpose='plate_grid_pixel_correspondences',
                image=str(args.image), image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                image_size_px=[width, height], annotation_roi_px=[x0, y0, roi_width, roi_height],
                grid_spec=str(args.points), grid_pitch_m=spec['grid_pitch_m'], points=rows,
                skipped_labels=[p['label'] for p, click in zip(spec['points'], clicks) if click is None],
                note='Manual clicks at visible plate-hole centers; no robot motion or camera pose was used as an annotation input.')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            print('Saved', args.output)
            saved = True
            break
    cv2.destroyAllWindows()
    return 0 if saved else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError, cv2.error) as exc:
        raise SystemExit(str(exc))
