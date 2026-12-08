"""Reviewed color masks -> HSV candidates; no robot, scene or geometry input.

Only development labels fit ranges. Negative/held-out images are scored by the
existing dataset evaluator, never used as positive pixels. Capture bindings are
user-declared camera identities and backend-dependent control readbacks.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .basin_vision import COLOR_ORDER
from .vision_dataset import dataset_path, load_dataset, read_mask

PROFILE_KEYS = ('camera', 'device_label', 'model', 'image_size_px', 'stream_description')


def known_control(name, value):
    return value is not None and np.isfinite(value) and (name == 'exposure' or value >= 0)


def validate_hsv_profile(config, profile, metadata=None):
    """Bound physical settings must match device/mode and known fixed controls.

    Legacy unbound baselines stay usable for comparisons. The return value says
    whether the config has a physical binding, not whether it passed validation.
    """
    binding = config.camera_binding
    if not binding:
        return False
    for key in PROFILE_KEYS:
        if binding['device_profile'].get(key) != profile.get(key):
            raise ValueError(f'HSV configuration/profile mismatch: {key}; fit this camera separately')
    if metadata:
        reported = metadata['reported_controls']
        for key, expected in binding.get('fixed_controls', {}).items():
            actual = reported.get(key)
            if known_control(key, actual) and abs(actual-expected) > .5:
                raise ValueError(f'HSV camera {key} changed since capture; restore settings or refit/revalidate')
    return True


def development_items(manifest, source, camera):
    root, dataset = load_dataset(manifest)
    items = [item for item in dataset['images'] if item['split'] == 'development'
             and item['source'] == source and item['camera'] == camera and item['annotation_status'] != 'pending']
    if not items:
        raise ValueError('No reviewed development images for selected source/camera')
    types = {item.get('target_type', 'ring') for item in items}
    if len(types) != 1:
        raise ValueError('Do not mix ring-only masks with whole-tube color masks')
    return root, items, types.pop()


def capture_binding(items):
    profiles = [item.get('metadata', {}).get('device_profile') for item in items]
    if not any(profiles):
        return None  # Old datasets remain supported, explicitly without device checks.
    if not all(profiles):
        raise ValueError('Do not mix profiled and unprofiled HSV captures')
    first = profiles[0]
    if any(any(profile.get(k) != first.get(k) for k in PROFILE_KEYS) for profile in profiles[1:]):
        raise ValueError('Mixed camera devices/modes in HSV development data')
    captures = [item.get('metadata', {}).get('capture') or {} for item in items]
    fixed = {}
    # Focus/zoom affect image formation; photometric values bind only when
    # explicitly configured manually, or white balance reports switched off.
    keys = {'focus', 'zoom'} | set(first.get('controls', {}))
    if captures and captures[0].get('reported_controls', {}).get('auto_white_balance') == 0:
        keys.add('white_balance_temperature')
    for key in sorted(keys):
        values = [c.get('reported_controls', {}).get(key) for c in captures]
        known = [float(v) for v in values if known_control(key, v)]
        if known and max(known)-min(known) > .5:
            raise ValueError(f'Camera {key} changed within HSV fitting data; use consistent settings')
        if len(known) == len(values) and known:
            fixed[key] = known[0]
    return dict(device_profile=copy.deepcopy(first), fixed_controls=fixed,
                control_observations=captures,
                note='Declared identity; unsupported controls are not verified. Automatic exposure/white balance can change colors; validate operating lighting separately.')


def hue_intervals(start, end, saturation_min, saturation_max, value_min, value_max):
    """Inclusive OpenCV hue arc; start>end crosses red's 179->0 seam."""
    values = (start, end, saturation_min, saturation_max, value_min, value_max)
    if any(type(v) is not int for v in values) or not (0 <= start <= 179 and 0 <= end <= 179
            and 0 <= saturation_min <= saturation_max <= 255 and 0 <= value_min <= value_max <= 255):
        raise ValueError('HSV bounds require H 0..179, S/V 0..255, and S/V minimum <= maximum')
    arcs = [(start, end)] if start <= end else [(start, 179), (0, end)]
    return [dict(lower=[lo, saturation_min, value_min], upper=[hi, saturation_max, value_max]) for lo, hi in arcs]


def fit_hsv(manifest, source, camera, base_config):
    root, items, target_type = development_items(manifest, source, camera)
    binding = capture_binding(items)
    samples = {color: [] for color in COLOR_ORDER}
    for item in items:
        bgr = cv2.imread(str(dataset_path(root, item['image'])))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ignore = read_mask(root, item['ignore_mask'], hsv.shape[:2]) if item.get('ignore_mask') else np.zeros(hsv.shape[:2], bool)
        for target in item['targets']:
            if target['visibility'] not in ('visible', 'partial'):
                continue
            mask = read_mask(root, target['mask'], hsv.shape[:2]) & ~ignore
            pixels = hsv[mask & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 30)].astype(float)
            if len(pixels):
                samples[target['color']].append(pixels)
    data = copy.deepcopy(base_config)
    data.pop('manual_adjustment', None)
    data.update(name=f'candidate_{source}_{camera}', target_type=target_type)
    data.pop('camera_binding', None)
    if binding:
        data['camera_binding'] = binding
    counts = {}
    for color, chunks in samples.items():
        if not chunks:
            raise ValueError(f'No usable development pixels for {color}; collect/review more labeled scenes')
        pixels = np.concatenate(chunks)
        counts[color] = len(pixels)
        if color == 'red':
            pixels[pixels[:, 0] >= 90, 0] -= 180
        low, high = np.quantile(pixels, [.005, .995], axis=0)
        hlow, hhigh = int(np.floor(low[0]-3)), int(np.ceil(high[0]+3))
        saturation, value = max(40, int(low[1]-20)), max(30, int(low[2]-20))
        if color == 'red':
            if hhigh-hlow >= 179:
                hlow, hhigh = 0, 179
            else:
                hlow, hhigh = hlow % 180, hhigh % 180
        else:
            hlow, hhigh = max(0, hlow), min(179, hhigh)
        data['hsv_ranges'][color] = hue_intervals(hlow, hhigh, saturation, 255, value, 255)
    data['fit_provenance'] = dict(split='development', source=source, camera=camera,
        image_ids=[i['id'] for i in items], session_ids=sorted({i['session_id'] for i in items}),
        development_images_sha256={i['id']: hashlib.sha256(dataset_path(root, i['image']).read_bytes()).hexdigest() for i in items},
        development_masks_sha256={i['id']:{p:hashlib.sha256(dataset_path(root,p).read_bytes()).hexdigest()
            for p in [*[t['mask'] for t in i['targets'] if t.get('mask')],*([i['ignore_mask']] if i.get('ignore_mask') else [])]} for i in items},
        pixel_counts=counts, method='0.5/99.5 percentiles + H=3/SV=20 margins; red unwrapped; low-chroma pixels excluded',
        validation_status='not_evaluated; run held-out evaluation before selecting this configuration')
    return data


def slider_values(intervals):
    """Represent one interval or a two-interval seam crossing without widening."""
    if len(intervals) == 1:
        first, last = intervals[0], intervals[0]
    elif len(intervals) == 2:
        first = next((x for x in intervals if x['upper'][0] == 179), None)
        last = next((x for x in intervals if x['lower'][0] == 0), None)
        if first is None or last is None or first['lower'][1:] != last['lower'][1:] or first['upper'][1:] != last['upper'][1:]:
            raise ValueError('Slider editing supports one hue interval or a seam pair with matching S/V bounds')
    else:
        raise ValueError('Slider editing supports at most two hue intervals')
    return [first['lower'][0], last['upper'][0], first['lower'][1], first['upper'][1], first['lower'][2], first['upper'][2]]


def apply_sliders(data, color, values, kernel_radius, min_area):
    if type(kernel_radius) is not int or not 0 <= kernel_radius <= 10 or min_area <= 0:
        raise ValueError('Invalid cleanup radius or minimum area')
    result = copy.deepcopy(data)
    result['hsv_ranges'][color] = hue_intervals(*values)
    result['kernel_size'] = kernel_radius*2+1
    result['min_area_px'] = float(min_area)
    return result
