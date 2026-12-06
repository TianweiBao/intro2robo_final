"""Fit reviewed development pixels; optionally adjust HSV with raw/mask preview.

The editor only displays development images. Validation/test masks never fit
ranges. Saving requires a new config path; held-out evaluation is separate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from pipette_sim.hsv_calibration import capture_binding, development_items, fit_hsv, validate_hsv_profile
from pipette_sim.hsv_tuning_ui import interactive_adjust
from pipette_sim.physical_camera import write_json
from pipette_sim.vision_config import load_vision_config, vision_config_from_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--source', choices=('physical', 'simulation'), required=True)
    parser.add_argument('--camera', choices=('side', 'wrist'), required=True)
    parser.add_argument('--output-config', type=Path, required=True)
    parser.add_argument('--base-config', type=Path, default=ROOT/'config/hsv_baseline.json')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--adjust-only', action='store_true', help='edit base config without refitting; requires --interactive')
    args = parser.parse_args()
    if args.output_config.exists():
        parser.error('Choose a new configuration path; existing settings are preserved')
    if args.adjust_only and not args.interactive:
        parser.error('--adjust-only requires --interactive')
    base = json.loads(args.base_config.read_text(encoding='utf-8'))
    load_vision_config(args.base_config)
    data = base if args.adjust_only else fit_hsv(args.manifest, args.source, args.camera, base)
    if args.interactive:
        root, items, target_type = development_items(args.manifest, args.source, args.camera)
        binding = capture_binding(items)
        if args.adjust_only:
            if data.get('target_type', 'ring') != target_type:
                parser.error('Base settings target type differs from labels')
            if binding:
                validate_hsv_profile(vision_config_from_dict(data), binding['device_profile'])
                data['camera_binding'] = binding
        data = interactive_adjust(data, root, items)
        if data is None:
            print('Cancelled; no configuration saved.')
            return 0
    vision_config_from_dict(data)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_config, data)
    fitted = load_vision_config(args.output_config)
    print(f'Wrote candidate {fitted.name} ({fitted.identifier}); compare baseline/candidate on validation, then freeze before final test.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
