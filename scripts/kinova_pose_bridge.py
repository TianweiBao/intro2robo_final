"""Persistent, read-only Kortex pose service for another local Python process.

Protocol: one JSON object per line on stdout. After the initial ``ready``
object, stdin accepts only ``read`` and ``quit``. No Kortex motion RPC is
imported or called. The password is read from KINOVA_PASSWORD and never logged.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import sys
import time


def rotation_xyz_extrinsic(theta_x_deg, theta_y_deg, theta_z_deg):
    """Kortex fixed-axis X, then Y, then Z orientation as Rz @ Ry @ Rx."""
    x, y, z = map(math.radians, (theta_x_deg, theta_y_deg, theta_z_deg))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]


def transform_from_pose(pose):
    rotation = rotation_xyz_extrinsic(pose.theta_x, pose.theta_y, pose.theta_z)
    return [
        [*rotation[0], pose.x],
        [*rotation[1], pose.y],
        [*rotation[2], pose.z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def emit(value):
    print(json.dumps(value, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--username", default="admin")
    args = parser.parse_args()
    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        emit({"status": "error", "message": "KINOVA_PASSWORD is not set"})
        return 2

    try:
        from kortex_api import RouterClient, SessionManager, TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Session_pb2
    except Exception as exc:
        emit({"status": "error", "message": f"Kortex import failed: {exc}"})
        return 2

    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(
        transport, lambda error: print(f"Kortex router error: {error}", file=sys.stderr, flush=True)
    )
    session_manager = SessionManager.SessionManager(router)
    session_open = False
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
        product = base.GetProductConfiguration()
        emit({"status": "ready", "ip": args.ip, "degree_of_freedom": product.degree_of_freedom})

        for line in sys.stdin:
            command = line.strip().lower()
            if command == "quit":
                break
            if command != "read":
                emit({"status": "error", "message": "expected read or quit"})
                continue
            try:
                started = time.monotonic()
                joints = base.GetMeasuredJointAngles()
                pose = base.GetMeasuredCartesianPose()
                finished = time.monotonic()
                emit({
                    "status": "ok",
                    "received_utc": datetime.now(timezone.utc).isoformat(),
                    "request_started_monotonic_s": started,
                    "request_finished_monotonic_s": finished,
                    "request_duration_s": finished - started,
                    "joint_angles_deg": [joint.value for joint in joints.joint_angles],
                    "tool_pose_kortex": {
                        "x_m": pose.x,
                        "y_m": pose.y,
                        "z_m": pose.z,
                        "theta_x_deg": pose.theta_x,
                        "theta_y_deg": pose.theta_y,
                        "theta_z_deg": pose.theta_z,
                    },
                    "T_base_from_kinova_tool": transform_from_pose(pose),
                    "motion_command_sent": False,
                })
            except Exception as exc:
                emit({"status": "error", "message": f"Kortex read failed: {exc}"})
    except Exception as exc:
        emit({"status": "error", "message": f"Kortex connection failed: {exc}"})
        return 1
    finally:
        if session_open:
            try:
                session_manager.CloseSession()
            except Exception:
                pass
        try:
            transport.disconnect()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
