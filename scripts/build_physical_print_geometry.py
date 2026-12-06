"""Export physical tag geometry for a measured print batch; never modify simulation.

Writes a NEW destination. Use --output-geometry for subsequent print-batch versions.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

from pipette_sim.object_frames import load_object_frames
from pipette_sim.physical_camera import write_json
from pipette_sim.physical_print import (DEFAULT_GEOMETRY, DEFAULT_MEASUREMENTS,
    load_print_measurements, scale_physical_markers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements',type=Path,default=DEFAULT_MEASUREMENTS)
    parser.add_argument('--nominal-geometry',type=Path,default=ROOT/'config/object_frames.json')
    parser.add_argument('--output-geometry',type=Path,default=DEFAULT_GEOMETRY)
    args = parser.parse_args()
    if args.output_geometry.exists():
        parser.error('Choose a new --output-geometry; existing physical geometry is preserved')
    measurements,factors = load_print_measurements(args.measurements)
    geometry = scale_physical_markers(load_object_frames(args.nominal_geometry),factors['labware_tags'])
    geometry['physical_print']['reported_measurements'] = measurements
    geometry['physical_print']['charuco_scale'] = factors['charuco']
    # Existing source-hash validation also detects changes to this batch's inputs.
    for path in (args.measurements,args.nominal_geometry,ROOT/'pipette_sim/physical_print.py'):
        relative = path.resolve().relative_to(ROOT).as_posix()
        geometry['sources_sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output_geometry.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output_geometry,geometry)
    print(f'Physical tag scale {factors["labware_tags"]:.6f}; wrote {args.output_geometry}')
    print('Simulation definitions and physical tag-center mounts were not changed.')


if __name__ == '__main__':
    raise SystemExit(main())
