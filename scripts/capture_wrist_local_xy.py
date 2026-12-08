"""Capture wrist color centroids paired with read-only Kinova poses.

The operator moves the robot only through the Kinova Web App.  This program
contains no motion command path.  Keep tool orientation/Z fixed, jog in base
X/Y, and press C at each settled sample; Q/Esc finishes.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.basin_vision import annotate_observations
from pipette_sim.hsv_calibration import validate_hsv_profile
from pipette_sim.labware_pose import rotation_error_deg
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, resolve_source,
                                         source_arguments, utc_now, write_json)
from pipette_sim.vision_config import load_vision_config
from scripts.capture_wrist_hand_eye import PoseBridge, wrapped_joint_delta_deg


def mean_pose(first, second):
    """Mean translation and chordal-mean rotation for two homogeneous poses."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    left, _, right = np.linalg.svd(first[:3, :3] + second[:3, :3])
    correction = np.diag([1.0, 1.0, np.linalg.det(left @ right)])
    result = np.eye(4)
    result[:3, :3] = left @ correction @ right
    result[:3, 3] = (first[:3, 3] + second[:3, 3]) / 2.0
    return result


def selected_observation(observations, color):
    candidates = [observation for observation in observations if observation.color == color]
    return max(candidates, key=lambda observation: observation.area_px) if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--hsv-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", choices=("red", "green", "blue"), required=True)
    source_arguments(parser)
    parser.add_argument("--kinova-python", type=Path,
                        default=Path.home() / "miniconda3" / "envs" / "kinova" / "python.exe")
    parser.add_argument("--robot-ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--max-settle-joint-deg", type=float, default=0.05)
    parser.add_argument("--max-z-drift-mm", type=float, default=1.5)
    parser.add_argument("--max-orientation-drift-deg", type=float, default=0.3)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    parser.add_argument("--reference-manifest", type=Path,
                        help="enforce Z/orientation against the first pose in an earlier local-XY capture")
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing local-XY data is preserved")
    if not args.kinova_python.is_file():
        parser.error(f"Kinova Python not found: {args.kinova_python}")

    profile = load_profile(args.profile)
    vision = load_vision_config(args.hsv_config)
    reference_pose = None
    if args.reference_manifest is not None:
        reference_data = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
        reference_captures = reference_data.get("captures", [])
        if not reference_captures:
            parser.error("Reference manifest contains no captures")
        reference_pose = np.asarray(reference_captures[0]["T_base_from_kinova_tool_mean"], float)
    password = getpass.getpass(f"Password for {args.username}@{args.robot_ip}: ")
    camera = None
    bridge = None
    try:
        camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend, focus=args.focus)
        metadata = camera.metadata()
        validate_hsv_profile(vision, profile, metadata)
        bridge = PoseBridge(args.kinova_python, args.robot_ip, args.username, password)

        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "images").mkdir()
        (args.output_dir / "annotated").mkdir()
        manifest = {
            "schema_version": 1,
            "purpose": "wrist_fixed_orientation_local_xy_capture",
            "created_utc": utc_now(),
            "robot_motion_authority": "none_read_only_pose_rpc",
            "device_profile": profile,
            "camera_metadata": metadata,
            "hsv_config": str(args.hsv_config),
            "hsv_config_id": vision.identifier,
            "requested_color": args.color,
            "reference_manifest": None if args.reference_manifest is None else str(args.reference_manifest),
            "limits": {
                "max_settle_joint_deg": args.max_settle_joint_deg,
                "max_z_drift_mm": args.max_z_drift_mm,
                "max_orientation_drift_deg": args.max_orientation_drift_deg,
                "min_confidence": args.min_confidence,
            },
            "captures": [],
        }
        write_json(args.output_dir / "manifest.json", manifest)
        window = "Wrist local XY - C capture / Q quit"
        latest_live_pose = None
        latest_live_read_s = 0.0
        print("Move only through the Kinova Web App. Keep rack fixed during this short run, and keep tool Z/orientation unchanged.")
        while True:
            frame, stamp = camera.read()
            observations = vision.observe(frame, camera="wrist", timestamp_s=time.monotonic())
            selected = selected_observation(observations, args.color)
            callouts = [] if selected is None else [(selected, f"SELECTED {args.color.upper()}")]
            view = annotate_observations(frame, observations, callouts)
            status = "NO TARGET" if selected is None else (
                f"target {selected.image_center_px} confidence {selected.confidence:.2f} area {selected.area_px:.0f}"
            )
            cv2.putText(view, status, (10, view.shape[0] - 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 220, 255), 2, cv2.LINE_AA)
            if reference_pose is not None and time.monotonic() - latest_live_read_s >= 0.5:
                live = bridge.read()
                latest_live_pose = np.asarray(live["T_base_from_kinova_tool"], float)
                latest_live_read_s = time.monotonic()
            if reference_pose is not None and latest_live_pose is not None:
                live_z_mm = float((latest_live_pose[2, 3] - reference_pose[2, 3]) * 1000.0)
                live_rotation = rotation_error_deg(reference_pose, latest_live_pose)
                cv2.putText(view, f"reference dz {live_z_mm:+.2f} mm | dR {live_rotation:.3f} deg",
                            (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(view, f"saved {len(manifest['captures'])} | C capture | Q quit",
                        (10, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                if selected is None or selected.confidence < args.min_confidence:
                    print("Rejected: selected color is absent or below confidence threshold")
                    continue
                x, y, width, height = selected.bbox_px
                if x <= 0 or y <= 0 or x + width >= frame.shape[1] or y + height >= frame.shape[0]:
                    print("Rejected: selected color region touches the image edge")
                    continue
                before = bridge.read()
                after = bridge.read()
                joint_delta = wrapped_joint_delta_deg(before["joint_angles_deg"], after["joint_angles_deg"])
                max_joint_delta = float(np.max(joint_delta))
                if max_joint_delta > args.max_settle_joint_deg:
                    print(f"Rejected: robot moved during capture ({max_joint_delta:.4f} deg)")
                    continue
                pose = mean_pose(before["T_base_from_kinova_tool"], after["T_base_from_kinova_tool"])
                if reference_pose is None:
                    reference_pose = pose
                z_drift_mm = abs(float(pose[2, 3] - reference_pose[2, 3])) * 1000.0
                orientation_drift = rotation_error_deg(reference_pose, pose)
                if z_drift_mm > args.max_z_drift_mm or orientation_drift > args.max_orientation_drift_deg:
                    print(f"Rejected: preserve Z/orientation (dz={z_drift_mm:.3f} mm, dR={orientation_drift:.3f} deg)")
                    continue

                index = len(manifest["captures"])
                relative = f"images/frame_{index:03d}.png"
                annotated = f"annotated/frame_{index:03d}.png"
                if not cv2.imwrite(str(args.output_dir / relative), frame):
                    raise RuntimeError("Failed to save raw image")
                if not cv2.imwrite(str(args.output_dir / annotated), view):
                    raise RuntimeError("Failed to save annotated image")
                manifest["captures"].append({
                    "index": index + 1,
                    "captured_utc": utc_now(),
                    "image": relative,
                    "annotated_image": annotated,
                    "image_sha256": hashlib.sha256((args.output_dir / relative).read_bytes()).hexdigest(),
                    "camera_timestamp": stamp,
                    "centroid_px": list(selected.image_center_px),
                    "bbox_px": list(selected.bbox_px),
                    "area_px": selected.area_px,
                    "confidence": selected.confidence,
                    "same_color_candidates": sum(o.color == args.color for o in observations),
                    "robot_pose_before": before,
                    "robot_pose_after": after,
                    "T_base_from_kinova_tool_mean": pose.tolist(),
                    "max_bracketing_joint_delta_deg": max_joint_delta,
                    "z_drift_from_first_mm": z_drift_mm,
                    "orientation_drift_from_first_deg": orientation_drift,
                    "motion_command_sent": False,
                })
                write_json(args.output_dir / "manifest.json", manifest)
                print(f"Saved capture {index + 1}: centroid={selected.image_center_px}, dz={z_drift_mm:.3f} mm, dR={orientation_drift:.3f} deg")
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if bridge is not None:
            bridge.close()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()
    print(f"Saved {len(manifest['captures']) if 'manifest' in locals() else 0} captures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
