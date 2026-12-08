"""Preview/test one finite UPWARD Cartesian move; no pulse/retry controller.

The target is relative to the robot's commanded pose. Actual displacement is
evaluated relative to its measured pose, keeping those references distinct.
Default: preview only. --execute requires a typed UP confirmation. No homing,
fault clearing, servo-mode changes, downward moves or pipette actuation.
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
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.kinova_feedback_z import settled_pose


POSE_KEYS = ("x_m", "y_m", "z_m", "theta_x_deg", "theta_y_deg", "theta_z_deg")


def read_pair(cyclic):
    message = cyclic.RefreshFeedback().base
    fields = ("x", "y", "z", "theta_x", "theta_y", "theta_z")
    measured = {k: float(getattr(message, "tool_pose_" + f)) for k, f in zip(POSE_KEYS, fields)}
    commanded = {k: float(getattr(message, "commanded_tool_pose_" + f)) for k, f in zip(POSE_KEYS, fields)}
    return commanded, measured


def relative_z_plan(commanded, measured, delta_mm):
    if not math.isfinite(delta_mm) or abs(delta_mm) > 30:
        raise ValueError("Relative Z target must be finite and within 30 mm")
    if not all(math.isfinite(p[k]) for p in (commanded, measured) for k in POSE_KEYS):
        raise ValueError("Invalid tool pose feedback")
    gap_mm = math.sqrt(sum((commanded[k] - measured[k]) ** 2 for k in POSE_KEYS[:3])) * 1000
    angular_gap = max(abs((commanded[k] - measured[k] + 180) % 360 - 180) for k in POSE_KEYS[3:])
    if gap_mm > 5 or angular_gap > 3:
        raise ValueError(f"Commanded/measured references differ too much: {gap_mm:.2f} mm, {angular_gap:.2f} deg")
    target = dict(commanded, z_m=commanded["z_m"] + delta_mm / 1000)
    expected = dict(measured, z_m=measured["z_m"] + delta_mm / 1000)
    return {"commanded_start": commanded, "measured_start": measured,
            "commanded_target": target, "expected_measured_endpoint": expected,
            "requested_displacement_mm": delta_mm,
            "standing_commanded_measured_gap_mm": gap_mm}


def relative_up_plan(commanded, measured, delta_mm):
    if not math.isfinite(delta_mm) or not 0 < delta_mm <= 10:
        raise ValueError("This test permits only an upward move of at most 10 mm")
    plan = relative_z_plan(commanded, measured, delta_mm)
    plan["requested_upward_displacement_mm"] = delta_mm
    return plan


def make_action(target, translation_speed_m_s=.005):
    from kortex_api.autogen.messages import Base_pb2
    action = Base_pb2.Action()
    action.name = "Single finite Cartesian move"
    for field, key in zip(("x", "y", "z", "theta_x", "theta_y", "theta_z"), POSE_KEYS):
        setattr(action.reach_pose.target_pose, field, target[key])
    if not 0 < translation_speed_m_s <= .020:
        raise ValueError("Translation speed must be in (0, 20] mm/s")
    action.reach_pose.constraint.speed.translation = translation_speed_m_s
    action.reach_pose.constraint.speed.orientation = 5.
    return action


def execute_action_once(base, target, timeout_s=30., monitor=None, translation_speed_m_s=.005, action=None):
    """Send one finite action; stop on failure, without endpoint corrections."""
    from kortex_api.autogen.messages import Base_pb2
    finished = threading.Event()
    result = {}
    def callback(message):
        if message.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
            result["event"] = message.action_event
            try:  # Kortex reports a SubErrorCodes reason on abort
                code = message.abort_details
                result["abort"] = f"{Base_pb2.SubErrorCodes.Name(code)} ({code})"
            except Exception:
                result["abort"] = "no abort detail reported"
            finished.set()
    handle = base.OnNotificationActionTopic(callback, Base_pb2.NotificationOptions())
    try:
        base.ExecuteAction(action if action is not None else make_action(target, translation_speed_m_s))
        deadline = time.monotonic() + timeout_s
        while not finished.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Finite action timed out")
            if monitor is not None:
                monitor()
            finished.wait(min(.1, remaining))
        if result.get("event") != Base_pb2.ACTION_END:
            raise RuntimeError(f"Robot aborted the finite action: {result.get('abort', 'unknown reason')}")
    except BaseException:
        base.Stop()
        raise
    finally:
        base.Unsubscribe(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--up-mm", type=float, default=5.)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.up_mm) or not 0 < args.up_mm <= 10:
        parser.error("Upward distance must be in (0, 10] mm")
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Base_pb2, Session_pb2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    output = ROOT / "outputs" / ("finite_z_check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    report = {"status": "opened", "motion_command_sent": False, "samples": []}
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print(f"Kortex: {error}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    session_open, moving = False, False
    handle, base = None, None

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    try:
        transport.connect(args.ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = args.username, password
        info.session_inactivity_timeout = 600_000
        info.connection_inactivity_timeout = 2_000
        sessions.CreateSession(info)
        session_open = True
        base, cyclic = BaseClient(router), BaseCyclicClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected six-axis robot")
        if base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError("Expected existing SINGLE_LEVEL_SERVOING; no mode change was made")

        def stable(phase):
            def log(elapsed, pose):
                report["samples"].append({"phase": phase, "elapsed_s": elapsed, "pose": pose})
            return settled_pose(lambda: read_pair(cyclic)[1], lambda pose: None, on_sample=log)

        print("Waiting for stable starting pose...", flush=True)
        measured = stable("before")
        commanded, current = read_pair(cyclic)
        if math.sqrt(sum((current[k] - measured[k])**2 for k in POSE_KEYS[:3])) > .0002:
            raise ValueError("Starting pose changed after settling")
        plan = relative_up_plan(commanded, measured, args.up_mm)
        report["plan"] = plan
        print(json.dumps(plan, indent=2), flush=True)
        print(f"Log: {output}", flush=True)
        if not args.execute:
            report["status"] = "preview_only"
            print("Preview only: no motion sent.")
            return 0
        if input("Confirm the upward path is clear; type UP for this single move: ").strip().upper() != "UP":
            report["status"] = "cancelled"
            return 0
        new_commanded, new_measured = read_pair(cyclic)
        for original, new in ((commanded, new_commanded), (measured, new_measured)):
            gap = math.sqrt(sum((original[k] - new[k]) ** 2 for k in POSE_KEYS[:3]))
            angle = max(abs((original[k] - new[k] + 180) % 360 - 180) for k in POSE_KEYS[3:])
            if gap > .0002 or angle > .2:
                raise ValueError("Robot pose changed while awaiting confirmation; no move sent")
        finished = threading.Event()
        result = {}
        def callback(message):
            if message.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                result["event"] = message.action_event
                finished.set()
        handle = base.OnNotificationActionTopic(callback, Base_pb2.NotificationOptions())
        report.update(status="moving", motion_command_sent=True)
        save()
        moving = True
        base.ExecuteAction(make_action(plan["commanded_target"]))
        if not finished.wait(30):
            raise TimeoutError("Finite action timed out")
        if result.get("event") != Base_pb2.ACTION_END:
            raise RuntimeError("Robot aborted the finite action")
        print("Action complete; waiting for stable endpoint...", flush=True)
        after = stable("after")
        moving = False
        actual_mm = (after["z_m"] - measured["z_m"]) * 1000
        xy_mm = math.hypot(after["x_m"] - measured["x_m"], after["y_m"] - measured["y_m"]) * 1000
        report.update(measured_after=after, actual_upward_displacement_mm=actual_mm,
                      displacement_error_mm=actual_mm - args.up_mm, xy_drift_mm=xy_mm)
        report["status"] = "passed_single_trial" if abs(actual_mm - args.up_mm) <= .75 and xy_mm <= 1.0 else "endpoint_outside_tolerance"
        print(json.dumps({k: report[k] for k in ("status", "actual_upward_displacement_mm",
                         "displacement_error_mm", "xy_drift_mm")}, indent=2), flush=True)
        print("Test finished. No corrective move or return move was sent.")
        return 0 if report["status"] == "passed_single_trial" else 2
    except (KeyboardInterrupt, EOFError):
        report["status"] = "operator_stopped"
        return 1
    except Exception as exc:
        report.update(status="failed", reason=str(exc))
        print(f"Finite Z test stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        if moving and base is not None:
            try:
                base.Stop()
            except Exception as exc:
                print(f"Stop RPC failed: {exc}; use physical stop.", file=sys.stderr)
        save()
        if handle is not None:
            try:
                base.Unsubscribe(handle)
            except Exception:
                pass
        if session_open:
            try:
                sessions.CloseSession()
            except Exception:
                pass
        try:
            transport.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
