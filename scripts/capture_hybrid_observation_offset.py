"""Capture manual tip-aligned / wrist-observation pose pairs.

The operator moves the robot only through the Kinova Web App and may reposition
the rack only between completed pairs.  A records a physically aligned hover;
O records the subsequent wrist observation pose.  The side camera verifies that
the multi-tag rack pose did not change within a pair.  No motion RPC exists here.
"""
from __future__ import annotations

import argparse
import getpass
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
from pipette_sim.labware_pose import (annotate_frames, estimate_labware, load_calibration,
                                      rotation_error_deg)
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, utc_now,
                                         validate_session_match, write_json)
from pipette_sim.physical_extrinsics import transform_error
from pipette_sim.physical_print import load_physical_object_frames
from pipette_sim.vision_config import load_vision_config
from scripts.capture_wrist_hand_eye import PoseBridge, wrapped_joint_delta_deg
from scripts.capture_wrist_local_xy import mean_pose, selected_observation


def rack_observation(frame, calibration, geometry):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    prediction = estimate_labware(rgb, calibration, geometry)
    rack = prediction["objects"]["rack"]
    annotated = cv2.cvtColor(annotate_frames(rgb, prediction, calibration), cv2.COLOR_RGB2BGR)
    valid = bool(rack["valid"] and rack["status"] == "ok_multi_tag"
                 and len(rack["contributing_ids"]) >= 2)
    return rack, annotated, valid


def robot_sample(bridge, max_settle_joint_deg):
    before, after = bridge.read(), bridge.read()
    delta = wrapped_joint_delta_deg(before["joint_angles_deg"], after["joint_angles_deg"])
    maximum = float(np.max(delta))
    if maximum > max_settle_joint_deg:
        raise ValueError(f"robot moved during capture ({maximum:.4f} deg)")
    pose = mean_pose(before["T_base_from_kinova_tool"], after["T_base_from_kinova_tool"])
    return before, after, pose, maximum


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Failed to save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrist-profile", type=Path, required=True)
    parser.add_argument("--wrist-source", type=int, required=True)
    parser.add_argument("--hsv-config", type=Path, required=True)
    parser.add_argument("--side-profile", type=Path, required=True)
    parser.add_argument("--side-calibration", type=Path, required=True)
    parser.add_argument("--side-source", type=int, required=True)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", choices=("red", "green", "blue"), required=True)
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "v4l2"), default="dshow")
    parser.add_argument("--kinova-python", type=Path,
                        default=Path.home() / "miniconda3" / "envs" / "kinova" / "python.exe")
    parser.add_argument("--robot-ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--max-settle-joint-deg", type=float, default=0.05)
    parser.add_argument("--max-z-drift-mm", type=float, default=0.5)
    parser.add_argument("--max-orientation-drift-deg", type=float, default=0.2)
    parser.add_argument("--max-rack-shift-mm", type=float, default=3.0)
    parser.add_argument("--max-rack-rotation-deg", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing hybrid data is preserved")
    if not args.kinova_python.is_file():
        parser.error(f"Kinova Python not found: {args.kinova_python}")

    wrist_profile, side_profile = load_profile(args.wrist_profile), load_profile(args.side_profile)
    vision = load_vision_config(args.hsv_config)
    side_calibration = load_calibration(args.side_calibration)
    validate_session_match(side_calibration, side_profile)
    reference = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    reference_pose = np.asarray(reference["captures"][0]["T_base_from_kinova_tool_mean"], float)
    geometry = load_physical_object_frames()
    password = getpass.getpass(f"Password for {args.username}@{args.robot_ip}: ")

    wrist_camera = side_camera = bridge = None
    pending = None
    try:
        wrist_camera = PhysicalCamera(args.wrist_source, wrist_profile, backend=args.backend)
        side_camera = PhysicalCamera(args.side_source, side_profile, backend=args.backend)
        validate_hsv_profile(vision, wrist_profile, wrist_camera.metadata())
        validate_session_match(side_calibration, side_profile, side_camera.metadata())
        bridge = PoseBridge(args.kinova_python, args.robot_ip, args.username, password)

        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "images").mkdir()
        manifest = {
            "schema_version": 1,
            "purpose": "hybrid_side_verified_wrist_observation_to_tip_offset",
            "created_utc": utc_now(),
            "robot_motion_authority": "none_read_only_pose_rpc",
            "wrist_profile": wrist_profile,
            "side_profile": side_profile,
            "side_calibration": str(args.side_calibration),
            "hsv_config": str(args.hsv_config),
            "hsv_config_id": vision.identifier,
            "requested_color": args.color,
            "reference_manifest": str(args.reference_manifest),
            "limits": {
                "max_settle_joint_deg": args.max_settle_joint_deg,
                "max_z_drift_mm": args.max_z_drift_mm,
                "max_orientation_drift_deg": args.max_orientation_drift_deg,
                "max_rack_shift_mm": args.max_rack_shift_mm,
                "max_rack_rotation_deg": args.max_rack_rotation_deg,
                "min_confidence": args.min_confidence,
            },
            "pairs": [],
            "pending_alignment": None,
        }
        write_json(args.output_dir / "manifest.json", manifest)
        print("A: record physically tip-aligned hover. Then keep rack fixed, move robot XY to a clear wrist observation, and press O. Q quits.")

        wrist_window = "Hybrid wrist view - A aligned / O observation / Q quit"
        side_window = "Hybrid side rack/tip verification"
        cv2.namedWindow(wrist_window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.namedWindow(side_window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(wrist_window, 960, 540)
        cv2.resizeWindow(side_window, 960, 620)
        latest_live_pose = None
        latest_live_read_s = 0.0
        while True:
            wrist_frame, wrist_stamp = wrist_camera.read()
            side_frame, side_stamp = side_camera.read()
            observations = vision.observe(wrist_frame, camera="wrist", timestamp_s=time.monotonic())
            selected = selected_observation(observations, args.color)
            wrist_view = annotate_observations(
                wrist_frame, observations,
                [] if selected is None else [(selected, f"SELECTED {args.color.upper()}")])
            rack, side_view, rack_valid = rack_observation(side_frame, side_calibration, geometry)
            rack_text = (f"rack {rack['status']} IDs {rack['contributing_ids']} "
                         + (f"RMSE {rack['reprojection_rmse_px']:.2f}px" if rack["valid"] else ""))
            cv2.putText(side_view, rack_text, (10, side_view.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
            state = "READY FOR A" if pending is None else "ALIGNED SAVED: keep rack fixed, move robot XY, press O"
            cv2.putText(wrist_view, state, (10, wrist_view.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2, cv2.LINE_AA)
            if time.monotonic() - latest_live_read_s >= 0.5:
                live = bridge.read()
                latest_live_pose = np.asarray(live["T_base_from_kinova_tool"], float)
                latest_live_read_s = time.monotonic()
            if latest_live_pose is not None:
                live_z_mm = float((latest_live_pose[2, 3] - reference_pose[2, 3]) * 1000.0)
                live_rotation = rotation_error_deg(reference_pose, latest_live_pose)
                cv2.putText(wrist_view, f"reference dz {live_z_mm:+.2f} mm | dR {live_rotation:.3f} deg",
                            (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.imshow(wrist_window, wrist_view)
            cv2.imshow(side_window, side_view)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("a"), ord("A")):
                if pending is not None:
                    print("Rejected A: finish the pending pair with O first")
                    continue
                if not rack_valid:
                    print("Rejected A: require a valid multi-tag rack pose")
                    continue
                try:
                    before, after, pose, joint_delta = robot_sample(bridge, args.max_settle_joint_deg)
                except ValueError as exc:
                    print("Rejected A:", exc)
                    continue
                z_drift = abs(float(pose[2, 3] - reference_pose[2, 3])) * 1000.0
                orientation_drift = rotation_error_deg(reference_pose, pose)
                if z_drift > args.max_z_drift_mm or orientation_drift > args.max_orientation_drift_deg:
                    print(f"Rejected A: preserve reference Z/orientation (dz={z_drift:.3f} mm, dR={orientation_drift:.3f} deg)")
                    continue
                pair_index = len(manifest["pairs"])
                side_raw = f"images/pair_{pair_index:02d}_aligned_side_raw.png"
                side_annotated = f"images/pair_{pair_index:02d}_aligned_side_annotated.png"
                save_image(args.output_dir / side_raw, side_frame)
                save_image(args.output_dir / side_annotated, side_view)
                pending = {
                    "captured_utc": utc_now(), "side_raw": side_raw, "side_annotated": side_annotated,
                    "side_timestamp": side_stamp, "rack_status": rack["status"],
                    "rack_ids": rack["contributing_ids"],
                    "rack_reprojection_rmse_px": rack["reprojection_rmse_px"],
                    "T_side_camera_from_rack": rack["T_camera_from_object"],
                    "robot_pose_before": before, "robot_pose_after": after,
                    "T_base_from_kinova_tool_mean": pose.tolist(),
                    "max_bracketing_joint_delta_deg": joint_delta,
                    "z_drift_from_reference_mm": z_drift,
                    "orientation_drift_from_reference_deg": orientation_drift,
                    "motion_command_sent": False,
                }
                manifest["pending_alignment"] = pending
                write_json(args.output_dir / "manifest.json", manifest)
                print(f"Saved aligned pose A for pair {pair_index + 1}; keep rack fixed and move robot only in XY")

            if key in (ord("o"), ord("O")):
                if pending is None:
                    print("Rejected O: record aligned pose A first")
                    continue
                if not rack_valid:
                    print("Rejected O: require a valid multi-tag rack pose")
                    continue
                if selected is None or selected.confidence < args.min_confidence:
                    print("Rejected O: selected wrist color is absent or below confidence threshold")
                    continue
                x, y, width, height = selected.bbox_px
                if x <= 0 or y <= 0 or x + width >= wrist_frame.shape[1] or y + height >= wrist_frame.shape[0]:
                    print("Rejected O: wrist color region touches the image edge")
                    continue
                try:
                    before, after, pose, joint_delta = robot_sample(bridge, args.max_settle_joint_deg)
                except ValueError as exc:
                    print("Rejected O:", exc)
                    continue
                z_drift = abs(float(pose[2, 3] - reference_pose[2, 3])) * 1000.0
                orientation_drift = rotation_error_deg(reference_pose, pose)
                if z_drift > args.max_z_drift_mm or orientation_drift > args.max_orientation_drift_deg:
                    print(f"Rejected O: preserve reference Z/orientation (dz={z_drift:.3f} mm, dR={orientation_drift:.3f} deg)")
                    continue
                rack_error = transform_error(np.asarray(pending["T_side_camera_from_rack"], float),
                                             np.asarray(rack["T_camera_from_object"], float))
                rack_shift_mm = rack_error["position_error_m"] * 1000.0
                rack_rotation = rack_error["rotation_error_deg"]
                if rack_shift_mm > args.max_rack_shift_mm or rack_rotation > args.max_rack_rotation_deg:
                    print(f"Rejected O: rack moved within pair (d={rack_shift_mm:.3f} mm, dR={rack_rotation:.3f} deg)")
                    continue
                pair_index = len(manifest["pairs"])
                wrist_raw = f"images/pair_{pair_index:02d}_observation_wrist_raw.png"
                wrist_annotated = f"images/pair_{pair_index:02d}_observation_wrist_annotated.png"
                side_raw = f"images/pair_{pair_index:02d}_observation_side_raw.png"
                side_annotated = f"images/pair_{pair_index:02d}_observation_side_annotated.png"
                for relative, image in ((wrist_raw, wrist_frame), (wrist_annotated, wrist_view),
                                        (side_raw, side_frame), (side_annotated, side_view)):
                    save_image(args.output_dir / relative, image)
                observation = {
                    "captured_utc": utc_now(), "wrist_raw": wrist_raw,
                    "wrist_annotated": wrist_annotated, "side_raw": side_raw,
                    "side_annotated": side_annotated, "wrist_timestamp": wrist_stamp,
                    "side_timestamp": side_stamp, "centroid_px": list(selected.image_center_px),
                    "bbox_px": list(selected.bbox_px), "area_px": selected.area_px,
                    "confidence": selected.confidence, "rack_status": rack["status"],
                    "rack_ids": rack["contributing_ids"],
                    "rack_reprojection_rmse_px": rack["reprojection_rmse_px"],
                    "T_side_camera_from_rack": rack["T_camera_from_object"],
                    "rack_shift_within_pair_mm": rack_shift_mm,
                    "rack_rotation_within_pair_deg": rack_rotation,
                    "robot_pose_before": before, "robot_pose_after": after,
                    "T_base_from_kinova_tool_mean": pose.tolist(),
                    "max_bracketing_joint_delta_deg": joint_delta,
                    "z_drift_from_reference_mm": z_drift,
                    "orientation_drift_from_reference_deg": orientation_drift,
                    "motion_command_sent": False,
                }
                manifest["pairs"].append({"index": pair_index + 1, "aligned": pending,
                                          "observation": observation})
                pending = None
                manifest["pending_alignment"] = None
                write_json(args.output_dir / "manifest.json", manifest)
                print(f"Saved complete pair {pair_index + 1}; rack may now be repositioned for the next trial")

            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(wrist_window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if bridge is not None:
            bridge.close()
        if wrist_camera is not None:
            wrist_camera.close()
        if side_camera is not None:
            side_camera.close()
        cv2.destroyAllWindows()
    print(f"Saved {len(manifest['pairs']) if 'manifest' in locals() else 0} complete pairs")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
