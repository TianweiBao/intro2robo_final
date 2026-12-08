"""Versioned HSV settings shared by demos and both evaluation sources."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .basin_vision import DEFAULT_HSV_RANGES, HSVRange, observe_basins

SIM_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "hsv_thin_rings.json"


@dataclass(frozen=True)
class VisionConfig:
    name: str
    identifier: str
    hsv_ranges: dict[str, tuple[HSVRange, ...]]
    min_area_px: float = 20.0
    kernel_size: int = 3
    camera_binding: dict | None = None
    target_type: str = 'ring'

    def observe(self, bgr: np.ndarray, camera: str, timestamp_s: float | None = None):
        return observe_basins(bgr, camera, timestamp_s, self.min_area_px,
                              self.hsv_ranges, self.kernel_size)

    def masks(self, bgr: np.ndarray) -> dict[str, np.ndarray]:
        from .basin_vision import color_mask
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return {color: color_mask(hsv, color, self.hsv_ranges, self.kernel_size) > 0
                for color in self.hsv_ranges}


def load_vision_config(path: str | Path | None = None, min_area_px: float | None = None) -> VisionConfig:
    if path is None:
        data = {"schema_version": 1, "name": "baseline", "min_area_px": 20.0, "kernel_size": 3,
                "hsv_ranges": {c: [{"lower": r.lower, "upper": r.upper} for r in ranges]
                               for c, ranges in DEFAULT_HSV_RANGES.items()}}
    else:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    return vision_config_from_dict(data, min_area_px)


def vision_config_from_dict(data, min_area_px=None):
    """Validate in-memory slider candidates through the same schema as files."""
    data = dict(data)
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported HSV configuration schema_version")
    if data.get('target_type', 'ring') not in ('ring', 'tube_color_region'):
        raise ValueError('Unknown HSV target type')
    binding = data.get('camera_binding')
    if binding is not None:
        if (not isinstance(binding, dict) or not isinstance(binding.get('device_profile'), dict)
                or binding['device_profile'].get('camera') not in ('side', 'wrist', 'overhead')
                or not binding['device_profile'].get('device_label')):
            raise ValueError('Invalid HSV camera binding')
    if min_area_px is not None:
        data["min_area_px"] = min_area_px
    area, kernel = float(data["min_area_px"]), data.get("kernel_size", 3)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("min_area_px must be finite and positive")
    if type(kernel) is not int or kernel < 1 or kernel % 2 != 1:
        raise ValueError("kernel_size must be a positive odd integer")
    if set(data["hsv_ranges"]) != set(DEFAULT_HSV_RANGES):
        raise ValueError("Configure exactly red, green, and blue")
    ranges = {}
    for color, intervals in data["hsv_ranges"].items():
        if not intervals:
            raise ValueError(f"No intervals for {color}")
        ranges[color] = []
        for interval in intervals:
            lo, hi = interval["lower"], interval["upper"]
            if len(lo) != 3 or len(hi) != 3 or any(
                type(a) is not int or type(b) is not int or not 0 <= a <= b <= limit
                for a, b, limit in zip(lo, hi, (179, 255, 255))
            ):
                raise ValueError(f"Invalid OpenCV HSV interval for {color}")
            ranges[color].append(HSVRange(tuple(lo), tuple(hi)))
        ranges[color] = tuple(ranges[color])
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    return VisionConfig(data.get("name", "unnamed"), digest, ranges, area, kernel, binding, data.get('target_type', 'ring'))
