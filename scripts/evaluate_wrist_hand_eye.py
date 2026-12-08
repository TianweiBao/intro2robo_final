"""Evaluate an offline wrist-camera hand-eye capture manifest.

This script reads recorded camera/robot poses only.  It does not connect to
the robot, authorize motion, or modify the physical calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipette_sim.camera_calibration import board_from_definition, board_pose
from pipette_sim.physical_extrinsics import mean_transform, pose_diversity, transform_error
from pipette_sim.transforms import invert_transform_matrix


METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def solve(gripper_poses, target_poses, method):
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in gripper_poses],
        [pose[:3, 3] for pose in gripper_poses],
        [pose[:3, :3] for pose in target_poses],
        [pose[:3, 3] for pose in target_poses],
        method=method,
    )
    result = np.eye(4)
    left, _, right = np.linalg.svd(rotation)
    correction = np.diag([1.0, 1.0, np.linalg.det(left @ right)])
    result[:3, :3] = left @ correction @ right
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def error_summary(reference, estimates):
    rows = [transform_error(reference, estimate) for estimate in estimates]
    translations = np.array([row["position_error_m"] for row in rows]) * 1000.0
    rotations = np.array([row["rotation_error_deg"] for row in rows])
    return {
        "translation_mean_mm": float(translations.mean()),
        "translation_max_mm": float(translations.max()),
        "rotation_mean_deg": float(rotations.mean()),
        "rotation_max_deg": float(rotations.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--min-corners", type=int, default=0)
    parser.add_argument("--max-reprojection-px", type=float, default=float("inf"))
    parser.add_argument("--first-captures", type=int)
    parser.add_argument("--intrinsics", type=Path,
                        help="recompute board poses with this calibration instead of stored poses")
    parser.add_argument("--focal-scale", type=float, default=1.0,
                        help="diagnostic multiplier for fx/fy; requires --intrinsics")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    alternate_intrinsics = None
    board = None
    if args.focal_scale <= 0 or not np.isfinite(args.focal_scale):
        raise ValueError("--focal-scale must be finite and positive")
    if args.focal_scale != 1.0 and args.intrinsics is None:
        raise ValueError("--focal-scale requires --intrinsics")
    if args.intrinsics is not None:
        alternate_intrinsics = json.loads(args.intrinsics.read_text(encoding="utf-8"))
        if alternate_intrinsics["image_size_px"] != manifest["device_profile"]["image_size_px"]:
            raise ValueError("Alternate intrinsics image size differs from capture profile")
        alternate_intrinsics["camera_matrix"][0][0] *= args.focal_scale
        alternate_intrinsics["camera_matrix"][1][1] *= args.focal_scale
        board = board_from_definition(manifest["board_definition"])

    source_captures = manifest["captures"]
    if args.first_captures is not None:
        if args.first_captures < 8:
            raise ValueError("--first-captures must retain at least eight captures")
        source_captures = source_captures[:args.first_captures]
    captures = [
        capture for capture in source_captures
        if capture["observation"]["corner_count"] >= args.min_corners
        and capture["board_reprojection_rmse_px"] <= args.max_reprojection_px
    ]
    if len(captures) < 8:
        raise ValueError("At least eight captures must remain after quality filtering")

    tool_from_flange = invert_transform_matrix(manifest["T_flange_from_kinova_tool"])
    gripper_poses = []
    target_poses = []
    for capture in captures:
        before = np.asarray(capture["robot_pose_before"]["T_base_from_kinova_tool"], dtype=float)
        after = np.asarray(capture["robot_pose_after"]["T_base_from_kinova_tool"], dtype=float)
        tool_pose = mean_transform([before, after])
        gripper_poses.append(tool_pose @ tool_from_flange)
        if alternate_intrinsics is None:
            target_pose = np.asarray(capture["T_wrist_camera_from_board"], dtype=float)
        else:
            pose_result = board_pose(capture["observation"], board, alternate_intrinsics,
                                     manifest["board_definition"])
            if not pose_result["valid"]:
                raise ValueError(f"Alternate intrinsics rejected capture {capture['index']}: {pose_result}")
            target_pose = np.asarray(pose_result["T_camera_from_object"], dtype=float)
        target_poses.append(target_pose)

    result = {
        "capture_count": len(gripper_poses),
        "quality_filter": {
            "first_captures": args.first_captures,
            "min_corners": args.min_corners,
            "max_reprojection_px": args.max_reprojection_px,
        },
        "intrinsics_override": None if args.intrinsics is None else {
            "path": str(args.intrinsics),
            "focal_scale": args.focal_scale,
        },
        "robot_pose_diversity": pose_diversity(gripper_poses),
        "methods": {},
    }
    indices = np.arange(len(gripper_poses))
    heldout_folds = [indices[start:start + 2] for start in range(0, len(indices), 2)]

    for name, method in METHODS.items():
        candidate = solve(gripper_poses, target_poses, method)
        reconstructed = [g @ candidate @ c for g, c in zip(gripper_poses, target_poses)]
        center = mean_transform(reconstructed)
        method_result = {"all": error_summary(center, reconstructed), "held_out": []}

        for heldout in heldout_folds:
            fit = np.array([index for index in indices if index not in heldout])
            fold_candidate = solve(
                [gripper_poses[index] for index in fit],
                [target_poses[index] for index in fit],
                method,
            )
            fit_reconstructed = [
                gripper_poses[index] @ fold_candidate @ target_poses[index] for index in fit
            ]
            fit_center = mean_transform(fit_reconstructed)
            heldout_reconstructed = [
                gripper_poses[index] @ fold_candidate @ target_poses[index] for index in heldout
            ]
            summary = error_summary(fit_center, heldout_reconstructed)
            summary["indices"] = [int(index + 1) for index in heldout]
            method_result["held_out"].append(summary)

        heldout_rows = method_result["held_out"]
        method_result["held_out_worst"] = {
            "translation_mean_mm": float(np.mean([row["translation_mean_mm"] for row in heldout_rows])),
            "translation_max_mm": float(max(row["translation_max_mm"] for row in heldout_rows)),
            "rotation_mean_deg": float(np.mean([row["rotation_mean_deg"] for row in heldout_rows])),
            "rotation_max_deg": float(max(row["rotation_max_deg"] for row in heldout_rows)),
        }
        del method_result["held_out"]
        result["methods"][name] = method_result

    diagnostic_method = "HORAUD"
    candidate = solve(gripper_poses, target_poses, METHODS[diagnostic_method])
    reconstructed = [g @ candidate @ c for g, c in zip(gripper_poses, target_poses)]
    center = mean_transform(reconstructed)
    result["diagnostic"] = {
        "method": diagnostic_method,
        "per_capture": [
            {
                "index": index + 1,
                "board_reprojection_rmse_px": float(capture["board_reprojection_rmse_px"]),
                "max_bracketing_joint_delta_deg": float(capture["max_bracketing_joint_delta_deg"]),
                "translation_error_mm": transform_error(center, estimate)["position_error_m"] * 1000.0,
                "rotation_error_deg": transform_error(center, estimate)["rotation_error_deg"],
            }
            for index, (capture, estimate) in enumerate(zip(captures, reconstructed))
        ],
    }

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
