"""Capture stationary-board C920 images paired with read-only Kinova poses.

C captures one pair after checking ChArUco quality and robot stillness. Q/Esc
finishes. The operator moves the robot only through the Kinova Web App; this
program contains no motion command path.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.camera_calibration import board_from_definition, board_observation, board_pose
from pipette_sim.labware_pose import rotation_error_deg
from pipette_sim.physical_camera import (PhysicalCamera, load_profile, resolve_source,
                                         source_arguments, utc_now, validate_session_match,
                                         write_json)


T_FLANGE_FROM_KINOVA_TOOL = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.130],
    [0.0,  0.0, 0.0, 1.0],
])


def wrapped_joint_delta_deg(first, second):
    delta = np.asarray(second, float) - np.asarray(first, float)
    return np.abs((delta + 180.0) % 360.0 - 180.0)


class PoseBridge:
    def __init__(self, python, ip, username, password):
        environment = os.environ.copy()
        environment["KINOVA_PASSWORD"] = password
        command = [str(python), str(ROOT / "scripts" / "kinova_pose_bridge.py"),
                   "--ip", ip, "--username", username]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, env=environment)
        ready = self._receive()
        if ready.get("status") != "ready" or ready.get("degree_of_freedom") != 6:
            self.close()
            raise ValueError(f"Kinova bridge did not identify a ready 6-DoF arm: {ready}")

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise ValueError(f"Kinova bridge exited unexpectedly with code {self.process.poll()}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Kinova bridge returned invalid JSON: {line!r}") from exc

    def read(self):
        if self.process.poll() is not None:
            raise ValueError(f"Kinova bridge exited with code {self.process.returncode}")
        self.process.stdin.write("read\n")
        self.process.stdin.flush()
        result = self._receive()
        if result.get("status") != "ok" or result.get("motion_command_sent") is not False:
            raise ValueError(f"Kinova pose read failed: {result}")
        return result

    def close(self):
        if getattr(self, "process", None) is None:
            return
        if self.process.poll() is None:
            try:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
                self.process.wait(timeout=3)
            except Exception:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    source_arguments(parser)
    parser.add_argument("--kinova-python", type=Path,
        default=Path.home() / "miniconda3" / "envs" / "kinova" / "python.exe")
    parser.add_argument("--robot-ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--min-corners", type=int, default=12)
    parser.add_argument("--min-blur", type=float, default=50.0)
    parser.add_argument("--max-settle-joint-deg", type=float, default=0.05)
    parser.add_argument("--settled-frame-window-s", type=float, default=0.6,
                        help="drain camera while robot stays still before saving the final paired frame")
    args = parser.parse_args()
    if not np.isfinite(args.settled_frame_window_s) or not .3 <= args.settled_frame_window_s <= 5.:
        parser.error("Settled frame window must be between 0.3 and 5 seconds")

    if args.output_dir.exists():
        parser.error("Choose a new output directory; existing hand-eye data is preserved")
    if not args.kinova_python.is_file():
        parser.error(f"Kinova Python not found: {args.kinova_python}")

    profile = load_profile(args.profile)
    calibration = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    validate_session_match(calibration, profile)
    definition = calibration.get("board_definition")
    if not definition or definition.get("physical_measurement", {}).get("square_pitch_mm") != 28.2:
        raise ValueError("Final measured 28.2 mm board definition is missing from wrist intrinsics")
    board = board_from_definition(definition)

    password = getpass.getpass(f"Password for {args.username}@{args.robot_ip}: ")
    camera = None
    bridge = None
    try:
        camera = PhysicalCamera(resolve_source(args), profile, backend=args.backend)
        first, stamp = camera.read()
        metadata = camera.metadata()
        validate_session_match(calibration, profile, metadata)
        bridge = PoseBridge(args.kinova_python, args.robot_ip, args.username, password)

        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "images").mkdir()
        manifest = {
            "schema_version": 1,
            "purpose": "wrist_eye_in_hand_capture",
            "created_utc": utc_now(),
            "robot_motion_authority": "none_read_only_pose_rpc",
            "device_profile": profile,
            "camera_intrinsics": str(args.intrinsics.as_posix()),
            "camera_intrinsics_sha256": hashlib.sha256(args.intrinsics.read_bytes()).hexdigest(),
            "board_definition": definition,
            "T_flange_from_kinova_tool": T_FLANGE_FROM_KINOVA_TOOL.tolist(),
            "kinova_tool_frame_note": "Gen3 Lite 2F gripper tool frame: +130 mm flange Z and +90 deg flange Z rotation",
            "max_settle_joint_deg": args.max_settle_joint_deg,
            "capture_metadata": metadata,
            "settled_frame_window_s": args.settled_frame_window_s,
            "captures": [],
        }
        write_json(args.output_dir / "manifest.json", manifest)

        window = "Wrist hand-eye capture - C capture, Q quit"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 960, 540)
        bgr = first
        print("C: capture image + read-only robot pose | Q/Esc: finish")
        print("Keep the board fixed. Jog only between captures; release controls and let the arm settle before C.")
        while True:
            observation = board_observation(bgr, board, min_corners=args.min_corners, min_blur=args.min_blur)
            view = bgr.copy()
            if observation["corner_count"]:
                cv2.aruco.drawDetectedCornersCharuco(view,
                    np.asarray(observation["corners_px"], np.float32).reshape(-1, 1, 2),
                    np.asarray(observation["charuco_ids"], np.int32).reshape(-1, 1))
            color = (0, 220, 0) if observation["valid"] else (0, 180, 255)
            label = (f'{observation["reason"]} | corners {observation["corner_count"]}/24 | '
                     f'blur {observation["blur_score"]:.0f} | captured {len(manifest["captures"])}/20')
            cv2.putText(view, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
            cv2.putText(view, "Board fixed; robot stopped; C capture; Q finish",
                        (12, 60), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("c"), ord("C")):
                before = bridge.read()
                poses = []
                until = time.monotonic()+args.settled_frame_window_s
                while time.monotonic() < until or len(poses) < 3:
                    captured_bgr, captured_stamp = camera.read()
                    candidate_obs = board_observation(captured_bgr, board, min_corners=args.min_corners, min_blur=args.min_blur)
                    candidate_pose = board_pose(candidate_obs, board, calibration, definition)
                    if candidate_pose["valid"]:
                        poses.append(np.asarray(candidate_pose["T_camera_from_object"], float))
                    else:
                        poses.clear()
                    if time.monotonic() > until+3.:
                        break
                after = bridge.read()
                captured_observation = board_observation(captured_bgr, board,
                    min_corners=args.min_corners, min_blur=args.min_blur)
                pose = board_pose(captured_observation, board, calibration, definition)
                joint_delta = wrapped_joint_delta_deg(before["joint_angles_deg"], after["joint_angles_deg"])
                max_delta = float(joint_delta.max())
                camera_metadata = camera.metadata()
                validate_session_match(calibration, profile, camera_metadata)
                pose_window_stable = (len(poses) >= 3 and all(
                    np.linalg.norm(p[:3, 3]-poses[-1][:3, 3]) <= .0015 and
                    rotation_error_deg(p, poses[-1]) <= .5 for p in poses[-3:]))
                if not captured_observation["valid"]:
                    print("Not saved:", captured_observation["reason"])
                elif not pose["valid"]:
                    print("Not saved:", pose["reason"])
                elif max_delta > args.max_settle_joint_deg:
                    print(f"Not saved: robot still moving (max joint change {max_delta:.4f} deg)")
                elif not pose_window_stable:
                    print("Not saved: board pose did not stabilize across three recent frames; keep the robot still")
                else:
                    index = len(manifest["captures"])
                    relative = f"images/pair_{index:03d}.png"
                    path = args.output_dir / relative
                    if not cv2.imwrite(str(path), captured_bgr):
                        raise ValueError("Failed to save hand-eye image")
                    manifest["captures"].append({
                        "index": index,
                        "image": relative,
                        "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "camera_timestamp": captured_stamp,
                        "observation": captured_observation,
                        "T_wrist_camera_from_board": pose["T_camera_from_object"],
                        "board_reprojection_rmse_px": pose["reprojection_rmse_px"],
                        "robot_pose_before": before,
                        "robot_pose_after": after,
                        "max_bracketing_joint_delta_deg": max_delta,
                        "camera_metadata": camera_metadata,
                        "stable_board_pose_frames": len(poses[-3:]),
                        "timestamp_limit": "host receipt and drained frames do not prove sensor/robot exposure synchronization",
                    })
                    write_json(args.output_dir / "manifest.json", manifest)
                    print(f"Saved pair {index + 1}/20: corners {captured_observation['corner_count']}, "
                          f"blur {captured_observation['blur_score']:.0f}, robot delta {max_delta:.4f} deg")
                    bgr = captured_bgr
                    stamp = captured_stamp
                    continue
            bgr, stamp = camera.read()
        print(f"Finished with {len(manifest['captures'])} accepted image/pose pairs in {args.output_dir}")
        return 0
    finally:
        if bridge is not None:
            bridge.close()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
