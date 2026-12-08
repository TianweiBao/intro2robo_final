"""Recompute a saved paired rim teach after camera/base re-registration.

Reads the original rim photo and recorded robot pose. No camera is opened and
no robot connection is made. The base/camera/plate relationship must have been
unchanged between the rim photo and the new plate-registration photo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.hardware_work import teach_from_rim, targets_from_teach
from pipette_sim.labware_pose import estimate_labware, load_calibration
from pipette_sim.physical_print import load_physical_object_frames
from pipette_sim.physical_camera import write_json, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teach", type=Path)
    parser.add_argument("--physical-calibration", type=Path, default=ROOT / "config/physical_calibration.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing measurements are preserved")
    old = json.loads(args.teach.read_text(encoding="utf-8"))
    image_path = args.teach.parent / "rim_side_raw.png"
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError("Saved rim photo is unavailable")
    intrinsics = load_calibration(old["side_intrinsics"])
    physical = json.loads(args.physical_calibration.read_text(encoding="utf-8"))
    mount = physical["transforms"]["T_base_from_side_camera"]
    if mount["status"] != "calibrated":
        raise ValueError("Camera-to-base transform is not active")
    prediction = estimate_labware(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), intrinsics, load_physical_object_frames())
    rack = prediction["objects"]["rack"]
    if not rack["valid"] or rack["status"] != "ok_multi_tag" or len(rack["contributing_ids"]) < 2:
        raise ValueError("Original photo does not give a usable multi-tag rack pose")
    camera_from_rack = np.asarray(rack["T_camera_from_object"], float)
    base_from_rack = np.asarray(mount["matrix"], float) @ camera_from_rack
    opening = old["taught_opening_rack_xyz_m"]
    teach = dict(old)
    teach.update(teach_from_rim(base_from_rack, opening, old["taught_tool_pose"]))
    teach.update(recomputed_utc=utc_now(), source_teach=str(args.teach),
                 source_image=str(image_path), source_image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                 side_extrinsics=str(args.physical_calibration), side_extrinsics_provenance=mount["provenance"],
                 T_side_camera_from_rack=camera_from_rack.tolist(),
                 contributing_tag_ids=rack["contributing_ids"], reprojection_rmse_px=rack["reprojection_rmse_px"])
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "rack_work_candidate.json", teach)
    targets = targets_from_teach(teach, base_from_rack, opening)
    write_json(args.output_dir / "proposed_targets.json", targets)
    print("Recomputed:", args.output_dir / "rack_work_candidate.json")
    print("Tool-minus-opening at rim (mm):", [v * 1000 for v in teach["tool_minus_opening_at_rim_base_xyz_m"]])
    print(json.dumps(targets, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
