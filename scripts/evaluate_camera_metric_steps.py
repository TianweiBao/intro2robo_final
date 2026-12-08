"""Evaluate known board translations using saved ChArUco observations.

Expected capture order (all with the camera stationary):
  1 origin, 2 X+step, 3 X+2*step, 4 origin,
  5 Y+step, 6 Y+2*step, 7 origin,
  8 board-normal +z_step, 9 board-normal +2*z_step.

Only displacement magnitudes are scored, so the physical X/Y direction chosen
by the operator does not need to match camera axes.  This script is offline and
does not connect to or move the robot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pipette_sim.camera_calibration import board_from_definition, board_pose
from pipette_sim.labware_pose import rotation_error_deg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--xy-step-mm", type=float, default=25.0)
    parser.add_argument("--z-step-mm", type=float, default=10.0)
    parser.add_argument("--z-first-mm", type=float,
                        help="explicit first raised offset; overrides --z-step-mm")
    parser.add_argument("--z-second-mm", type=float,
                        help="explicit second raised offset; overrides 2*--z-step-mm")
    parser.add_argument("--max-translation-error-mm", type=float, default=2.0)
    parser.add_argument("--max-return-error-mm", type=float, default=1.0)
    parser.add_argument("--max-rotation-change-deg", type=float, default=0.5)
    args = parser.parse_args()

    z_first_mm = args.z_step_mm if args.z_first_mm is None else args.z_first_mm
    z_second_mm = 2 * args.z_step_mm if args.z_second_mm is None else args.z_second_mm
    positive = (args.xy_step_mm, z_first_mm, z_second_mm, args.max_translation_error_mm,
                args.max_return_error_mm, args.max_rotation_change_deg)
    if not np.isfinite(positive).all() or min(positive) <= 0:
        parser.error("step sizes and thresholds must be finite and positive")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    calibration = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    images = manifest.get("images", [])
    if len(images) != 9:
        parser.error(f"Expected exactly 9 ordered captures; found {len(images)}")
    if calibration["image_size_px"] != manifest["device_profile"]["image_size_px"]:
        parser.error("Calibration image size differs from capture profile")

    definition = calibration.get("board_definition")
    if not definition:
        parser.error("Calibration does not contain its board definition")
    board = board_from_definition(definition)
    poses = []
    reprojection = []
    for index, item in enumerate(images, 1):
        result = board_pose(item["observation"], board, calibration, definition)
        if not result["valid"]:
            raise ValueError(f"Capture {index} board pose rejected: {result}")
        poses.append(np.asarray(result["T_camera_from_object"], dtype=float))
        reprojection.append(float(result["reprojection_rmse_px"]))

    pairs = [
        ("x_25", 0, 1, args.xy_step_mm, args.max_translation_error_mm),
        ("x_50", 0, 2, 2 * args.xy_step_mm, args.max_translation_error_mm),
        ("origin_return_1", 0, 3, 0.0, args.max_return_error_mm),
        ("y_25", 3, 4, args.xy_step_mm, args.max_translation_error_mm),
        ("y_50", 3, 5, 2 * args.xy_step_mm, args.max_translation_error_mm),
        ("origin_return_2", 0, 6, 0.0, args.max_return_error_mm),
        ("z_first", 6, 7, z_first_mm, args.max_translation_error_mm),
        ("z_second", 6, 8, z_second_mm, args.max_translation_error_mm),
    ]
    rows = []
    for label, first, second, expected_mm, threshold_mm in pairs:
        measured_mm = float(np.linalg.norm(poses[second][:3, 3] - poses[first][:3, 3]) * 1000.0)
        error_mm = abs(measured_mm - expected_mm)
        rotation_deg = rotation_error_deg(poses[first], poses[second])
        rows.append({
            "label": label,
            "captures": [first + 1, second + 1],
            "expected_mm": expected_mm,
            "measured_mm": measured_mm,
            "absolute_error_mm": error_mm,
            "rotation_change_deg": rotation_deg,
            "translation_passed": error_mm <= threshold_mm,
            "rotation_passed": rotation_deg <= args.max_rotation_change_deg,
            "passed": error_mm <= threshold_mm and rotation_deg <= args.max_rotation_change_deg,
        })

    result = {
        "schema_version": 1,
        "scope": "offline_wrist_camera_metric_step_validation",
        "capture_count": len(images),
        "intrinsics": str(args.intrinsics),
        "reprojection_rmse_px": {
            "mean": float(np.mean(reprojection)),
            "max": float(np.max(reprojection)),
        },
        "thresholds": {
            "max_translation_error_mm": args.max_translation_error_mm,
            "max_return_error_mm": args.max_return_error_mm,
            "max_rotation_change_deg": args.max_rotation_change_deg,
        },
        "checks": rows,
        "passed": all(row["passed"] for row in rows),
        "robot_motion_authorized": False,
        "note": "Passing validates this camera/board setup over the measured local step range only.",
    }
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
