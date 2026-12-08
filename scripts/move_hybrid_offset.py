"""Preview or execute the calibrated wrist-center to pipette-tip XY move.

The operator must first place the requested tube centroid at the calibration
reference pixel.  The command preserves the measured tool Z and orientation,
applies only the validated base-frame XY offset, and never descends or actuates
the pipette.  Execution requires both ``--execute`` and an interactive ``MOVE``
confirmation.
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import os
from pathlib import Path
import sys
import threading


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIBRATION = (
    ROOT / "config" / "hybrid_observation_to_tip_red_06_direct_pair_candidate.json"
)
DEFAULT_REFERENCE = ROOT / "data" / "calibration" / "wrist_local_xy_red_02" / "manifest.json"


def wrapped_difference_deg(value: float, reference: float) -> float:
    return abs((value - reference + 180.0) % 360.0 - 180.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--reference-manifest", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--username", default="admin")
    parser.add_argument("--translation-speed-m-s", type=float, default=0.03)
    parser.add_argument("--orientation-speed-deg-s", type=float, default=10.0)
    parser.add_argument("--max-reference-z-error-mm", type=float, default=3.0)
    parser.add_argument("--max-reference-angle-error-deg", type=float, default=1.0)
    # The directly recorded centered-to-aligned pair spans 100.73 mm in XY.
    parser.add_argument("--max-offset-mm", type=float, default=110.0)
    parser.add_argument("--completion-tolerance-mm", type=float, default=3.0)
    parser.add_argument("--timeout-s", type=float, default=15.0)
    parser.add_argument("--execute", action="store_true",
                        help="send the XY trajectory after printing it and receiving MOVE")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    reference = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    if calibration.get("status") not in ("validated_candidate", "supervised_trial_candidate"):
        raise ValueError("Hybrid calibration is not approved for a supervised trial")
    if calibration.get("max_allowed_offset_residual_mm", math.inf) > 4.0:
        raise ValueError("Calibration was accepted with a residual limit above 4 mm")
    if calibration.get("robot_motion_authorized") is not False:
        raise ValueError("Unexpected calibration motion-authority field")

    offset = calibration["centered_observation_to_tip_aligned_base_xy_m"]
    offset_norm_mm = math.hypot(float(offset[0]), float(offset[1])) * 1000.0
    if offset_norm_mm > args.max_offset_mm:
        raise ValueError(f"XY offset {offset_norm_mm:.1f} mm exceeds configured limit")
    reference_pose = calibration.get("reference_tool_pose_kortex")
    if reference_pose is None:
        reference_pose = reference["captures"][0]["robot_pose_after"]["tool_pose_kortex"]

    try:
        from kortex_api import RouterClient, SessionManager, TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Base_pb2, Session_pb2
    except ImportError as exc:
        print("Run this script from the Python 3.9 'kinova' environment.", file=sys.stderr)
        print(f"Details: {exc}", file=sys.stderr)
        return 2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")

    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(
        transport, lambda error: print(f"Kortex router error: {error}", file=sys.stderr)
    )
    session_manager = SessionManager.SessionManager(router)
    session_open = False
    notification_handle = None
    try:
        transport.connect(args.ip, args.port)
        session = Session_pb2.CreateSessionInfo()
        session.username = args.username
        session.password = password
        session.session_inactivity_timeout = 60_000
        session.connection_inactivity_timeout = 2_000
        session_manager.CreateSession(session)
        session_open = True
        base = BaseClient(router)
        start = base.GetMeasuredCartesianPose()

        z_error_mm = abs(start.z - float(reference_pose["z_m"])) * 1000.0
        angle_errors = [
            wrapped_difference_deg(start.theta_x, float(reference_pose["theta_x_deg"])),
            wrapped_difference_deg(start.theta_y, float(reference_pose["theta_y_deg"])),
            wrapped_difference_deg(start.theta_z, float(reference_pose["theta_z_deg"])),
        ]
        if z_error_mm > args.max_reference_z_error_mm:
            raise ValueError(
                f"Current Z differs from calibration by {z_error_mm:.2f} mm; "
                f"current Z={start.z:.6f} m, reference Z={reference_pose['z_m']:.6f} m"
            )
        if max(angle_errors) > args.max_reference_angle_error_deg:
            raise ValueError(
                f"Current orientation differs from calibration by {max(angle_errors):.3f} deg"
            )

        aligned_pose = calibration.get("manually_aligned_tool_pose_kortex")
        if args.execute and aligned_pose is not None:
            distance_from_aligned_mm = math.hypot(
                start.x - aligned_pose["x_m"], start.y - aligned_pose["y_m"]
            ) * 1000.0
            if distance_from_aligned_mm < 5.0:
                raise ValueError(
                    "Robot is already near the recorded tip-aligned XY pose. "
                    "Center the target in the wrist view before applying the offset again."
                )

        target = {
            "x_m": start.x + float(offset[0]),
            "y_m": start.y + float(offset[1]),
            "z_m": start.z,
            "theta_x_deg": start.theta_x,
            "theta_y_deg": start.theta_y,
            "theta_z_deg": start.theta_z,
        }
        preview = {
            "mode": "execute" if args.execute else "preview_only",
            "calibration": str(args.calibration),
            "calibration_status": calibration["status"],
            "reference_z_m": reference_pose["z_m"],
            "start_pose": {
                "x_m": start.x, "y_m": start.y, "z_m": start.z,
                "theta_x_deg": start.theta_x, "theta_y_deg": start.theta_y,
                "theta_z_deg": start.theta_z,
            },
            "base_xy_offset_mm": [float(offset[0]) * 1000.0, float(offset[1]) * 1000.0],
            "target_pose": target,
            "expected_calibration_residual_max_mm": calibration["offset_residual_max_mm"],
            "descent_commanded": False,
        }
        print(json.dumps(preview, indent=2))
        if not args.execute:
            print("Preview only: no motion command sent.")
            return 0
        if input("Confirm the tube is centered in the wrist image and type MOVE: ").strip().upper() != "MOVE":
            print("Cancelled: no motion command sent.")
            return 3

        finished = threading.Event()
        result = {"event": None}

        def action_notification(notification):
            event_name = Base_pb2.ActionEvent.Name(notification.action_event)
            if event_name in ("ACTION_END", "ACTION_ABORT"):
                result["event"] = event_name
                finished.set()

        notification_handle = base.OnNotificationActionTopic(
            action_notification, Base_pb2.NotificationOptions()
        )
        command = Base_pb2.ConstrainedPose()
        command.target_pose.x = target["x_m"]
        command.target_pose.y = target["y_m"]
        command.target_pose.z = target["z_m"]
        command.target_pose.theta_x = target["theta_x_deg"]
        command.target_pose.theta_y = target["theta_y_deg"]
        command.target_pose.theta_z = target["theta_z_deg"]
        command.constraint.speed.translation = args.translation_speed_m_s
        command.constraint.speed.orientation = args.orientation_speed_deg_s
        base.PlayCartesianTrajectory(command)
        if not finished.wait(args.timeout_s):
            base.Stop()
            raise TimeoutError("Motion timed out; stop command sent")
        if result["event"] != "ACTION_END":
            raise RuntimeError(f"Motion ended with {result['event']}")

        measured = base.GetMeasuredCartesianPose()
        completion_error_mm = math.sqrt(
            (measured.x - target["x_m"]) ** 2
            + (measured.y - target["y_m"]) ** 2
            + (measured.z - target["z_m"]) ** 2
        ) * 1000.0
        print(json.dumps({
            "status": "xy_move_complete",
            "completion_error_mm": completion_error_mm,
            "measured_pose": {
                "x_m": measured.x, "y_m": measured.y, "z_m": measured.z,
                "theta_x_deg": measured.theta_x, "theta_y_deg": measured.theta_y,
                "theta_z_deg": measured.theta_z,
            },
            "descent_commanded": False,
        }, indent=2))
        if completion_error_mm > args.completion_tolerance_mm:
            print("Warning: endpoint error exceeds the configured tolerance.", file=sys.stderr)
            return 4
        return 0
    except Exception as exc:
        print(f"Hybrid XY move failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if notification_handle is not None:
            try:
                base.Unsubscribe(notification_handle)
            except Exception:
                pass
        if session_open:
            try:
                session_manager.CloseSession()
            except Exception:
                pass
        try:
            transport.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
