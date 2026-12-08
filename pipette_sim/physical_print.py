"""Measured uniform print scale for physical marker geometry, never scene poses.

Only black-square lengths and local corners change. Rack dimensions, slot centers,
marker-center transforms and orientations do not shrink with the printed paper.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .object_frames import apply, load_object_frames, square_corners

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEASUREMENTS = ROOT/'config/physical_print_measurements.json'
DEFAULT_GEOMETRY = ROOT/'config/object_frames_physical.json'


def load_print_measurements(path=DEFAULT_MEASUREMENTS):
    measurements = json.loads(Path(path).read_text(encoding='utf-8'))
    if measurements.get('schema_version') != 1 or measurements.get('units') != 'millimeters':
        raise ValueError('Print measurements require schema 1 and millimeters')
    factors = {}
    for name in ('charuco','labware_tags'):
        row = measurements[name]
        values = [row['nominal_scale_bar_mm'],row['measured_scale_bar_mm']]
        if row.get('uniform_xy_confirmed') is not True or not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(f'{name}: require positive dimensions and confirmed uniform horizontal/vertical scale')
        factors[name] = values[1]/values[0]
    return measurements,factors


def scale_physical_markers(nominal_geometry, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Physical print factor must be finite and positive')
    if nominal_geometry.get('physical_print'):
        raise ValueError('Input already has a print correction; start from nominal geometry to avoid double scaling')
    geometry = copy.deepcopy(nominal_geometry)
    for obj in geometry['objects'].values():
        for marker in obj['markers']:
            marker['marker_length_m'] *= factor
            marker['corners_object_m'] = apply(marker['T_object_from_marker'],square_corners(marker['marker_length_m'])).tolist()
    geometry['scope'] = 'physical_print_geometry'
    geometry['physical_print'] = dict(labware_tag_scale=factor,
        dimensions_source='uniform physical print scale; black-square dimensions inferred from scale-bar measurement',
        mount_status='Source marker-center positions/orientations retained. Tags 12/13 centers use reported white-edge offsets; other mounts and all rotations remain nominal, not a completed physical calibration.')
    geometry['provenance'] = 'Nominal local model geometry plus user-reported physical print scale; no simulator scene state'
    geometry['notes'] += ' Physical print scaling changes tag sizes/corners only. Verify the current print batch and actual marker mounts.'
    return geometry


def load_physical_object_frames(path=None):
    """Physical commands default to the recorded print batch; --geometry overrides."""
    geometry = load_object_frames(path or DEFAULT_GEOMETRY)
    if path is None and geometry.get('scope') != 'physical_print_geometry':
        raise ValueError('Default physical geometry must declare its physical print scope')
    return geometry
