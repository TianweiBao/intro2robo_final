"""Read Gen3/Gen3 Lite identity, joints, and tool pose without commanding motion.

This script intentionally constructs only read-only Kortex service calls. It does
not clear faults, change servoing mode, actuate the gripper, or send trajectories.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.1.10", help="Robot base IPv4 address")
    parser.add_argument("--port", type=int, default=10000, help="Kortex TCP port")
    parser.add_argument("--username", default="admin", help="Kortex/Web App username")
    parser.add_argument("--controller-state", action="store_true",
                        help="read modes plus a 3-second feedback trace; save trace locally without motion")
    return parser.parse_args()


def enum_name(message: Any, field_name: str) -> str | int:
    """Return a protobuf enum label when available, otherwise its integer value."""
    field = message.DESCRIPTOR.fields_by_name[field_name]
    value = getattr(message, field_name)
    if field.enum_type is None:
        return value
    enum_value = field.enum_type.values_by_number.get(value)
    return enum_value.name if enum_value is not None else value


def signed_radians(degrees: float) -> float:
    """Convert a Kortex 0..360 degree actuator position to signed radians."""
    return (math.radians(degrees) + math.pi) % (2.0 * math.pi) - math.pi


def read_controller_state(base, cyclic, control_config=None):
    """Read robot-side holding state; no mode changes, fault clears or motion."""
    state = {}
    for method, field, label in (
        ("GetControlMode", "mode", "control_mode"),
        ("GetServoingMode", "servoing_mode", "servoing_mode"),
        ("GetArmState", "active_state", "arm_state"),
        ("GetOperatingMode", "operating_mode", "operating_mode"),
    ):
        try:
            service = control_config if method == "GetControlMode" and control_config is not None else base
            if method == "GetControlMode" and control_config is not None:
                field = "control_mode"
            state[label] = enum_name(getattr(service, method)(), field)
        except Exception as exc:
            state[label + "_read_error"] = str(exc)
    samples = []
    started = time.monotonic()
    try:
        for _ in range(12):
            feedback = cyclic.RefreshFeedback()
            current = feedback.base
            measured = [getattr(current, "tool_pose_" + axis) for axis in ("x", "y", "z")]
            commanded = [getattr(current, "commanded_tool_pose_" + axis) for axis in ("x", "y", "z")]
            samples.append({
                "elapsed_s": time.monotonic() - started,
                "measured_tool_xyz_m": measured,
                "commanded_tool_xyz_m": commanded,
                "reported_tool_velocity_m_s": [getattr(current, "tool_twist_linear_" + axis) for axis in ("x", "y", "z")],
                "joint_velocity_deg_s": [joint.velocity for joint in feedback.actuators],
                "joint_motor_current_a": [joint.current_motor for joint in feedback.actuators],
                "joint_motor_temperature_c": [joint.temperature_motor for joint in feedback.actuators],
                "joint_core_temperature_c": [joint.temperature_core for joint in feedback.actuators],
                "base_cpu_temperature_c": current.temperature_cpu,
                "base_ambient_temperature_c": current.temperature_ambient,
                "fault_bank_a": current.fault_bank_a,
                "fault_bank_b": current.fault_bank_b,
                "warning_bank_a": current.warning_bank_a,
                "warning_bank_b": current.warning_bank_b,
                "joint_fault_bank_a": [joint.fault_bank_a for joint in feedback.actuators],
                "joint_fault_bank_b": [joint.fault_bank_b for joint in feedback.actuators],
            })
            time.sleep(.25)
    except Exception as exc:
        state["cyclic_feedback_read_error"] = str(exc)
    if samples:
        gaps_mm = [math.sqrt(sum((a-b)**2 for a, b in zip(
            s["commanded_tool_xyz_m"], s["measured_tool_xyz_m"]))) * 1000 for s in samples]
        zs = [s["measured_tool_xyz_m"][2] for s in samples]
        state.update(
            sample_count=len(samples),
            measured_z_range_mm=(max(zs) - min(zs)) * 1000,
            max_commanded_minus_measured_position_mm=max(gaps_mm),
            last_commanded_tool_xyz_m=samples[-1]["commanded_tool_xyz_m"],
            last_measured_tool_xyz_m=samples[-1]["measured_tool_xyz_m"],
            max_abs_joint_velocity_deg_s=[max(abs(s["joint_velocity_deg_s"][i]) for s in samples)
                                          for i in range(len(samples[0]["joint_velocity_deg_s"]))],
            last_fault_registers={k: samples[-1][k] for k in
                                  ("fault_bank_a", "fault_bank_b", "warning_bank_a", "warning_bank_b")},
            last_joint_fault_registers={k: samples[-1][k] for k in
                                       ("joint_fault_bank_a", "joint_fault_bank_b")},
            last_temperatures={k: samples[-1][k] for k in
                               ("joint_motor_temperature_c", "joint_core_temperature_c",
                                "base_cpu_temperature_c", "base_ambient_temperature_c")},
            note="Reported telemetry; commanded/measured pose agreement is not independent tip accuracy."
        )
    return state, samples


def main() -> int:
    args = parse_args()

    try:
        from kortex_api import RouterClient, SessionManager, TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.messages import Session_pb2
    except ImportError as exc:
        print(
            "Kortex API import failed. Run this script from the dedicated "
            "Python 3.9 'kinova' environment.",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")

    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(
        transport,
        lambda error: print(f"Kortex router error: {error}", file=sys.stderr),
    )
    session_manager = SessionManager.SessionManager(router)
    session_open = False

    try:
        transport.connect(args.ip, args.port)

        session_info = Session_pb2.CreateSessionInfo()
        session_info.username = args.username
        session_info.password = password
        session_info.session_inactivity_timeout = 60_000
        session_info.connection_inactivity_timeout = 2_000
        session_manager.CreateSession(session_info)
        session_open = True

        base = BaseClient(router)
        product = base.GetProductConfiguration()
        joints = base.GetMeasuredJointAngles()
        pose = base.GetMeasuredCartesianPose()

        report = {
            "connection": {"ip": args.ip, "port": args.port},
            "product": {
                "model": enum_name(product, "model"),
                "degree_of_freedom": product.degree_of_freedom,
                "base_type": enum_name(product, "base_type"),
                "end_effector_type": enum_name(product, "end_effector_type"),
            },
            "joint_angles_deg": [
                {
                    "joint_identifier": joint.joint_identifier,
                    "value": joint.value,
                }
                for joint in joints.joint_angles
            ],
            "joint_angles_rad_signed": [
                signed_radians(joint.value) for joint in joints.joint_angles
            ],
            "tool_pose": {
                "frame": "kinova_gripper_tool_frame",
                "x_m": pose.x,
                "y_m": pose.y,
                "z_m": pose.z,
                "theta_x_deg": pose.theta_x,
                "theta_y_deg": pose.theta_y,
                "theta_z_deg": pose.theta_z,
            },
            "motion_command_sent": False,
        }
        if args.controller_state:
            from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
            from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
            summary, samples = read_controller_state(base, BaseCyclicClient(router), ControlConfigClient(router))
            report["controller_state"] = summary
            path = Path(__file__).resolve().parent.parent / "outputs" / (
                "kinova_hold_diagnostic_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"telemetry": report, "samples": samples}, indent=2) + "\n", encoding="utf-8")
            report["diagnostic_trace_file"] = str(path)
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:  # Kortex exception classes vary by API release.
        print(f"Read-only telemetry check failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if session_open:
            try:
                session_manager.CloseSession()
            except Exception as exc:
                print(f"Warning: could not close Kortex session: {exc}", file=sys.stderr)
        try:
            transport.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
