"""Supervised vertical dry-insertion jogs from an already aligned hover.

Run in kinova. D moves down one millimeter, U raises one millimeter,
RIM records the visually observed rim height, HOME withdraws vertically to the
initial hover, and Q quits at the current pose. Each motion needs --execute.
No pipette or gripper actuation. Tip-to-rim contact is not sensed automatically.
Each jog uses one finite action from separate commanded/measured anchors,
followed by settling and an endpoint check. The pulse backend remains disabled.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.kinova_feedback_z import settled_pose
from scripts.check_finite_z_move import read_pair, relative_z_plan, execute_action_once


def as_dict(pose):
    return {"x_m": pose.x, "y_m": pose.y, "z_m": pose.z,
            "theta_x_deg": pose.theta_x, "theta_y_deg": pose.theta_y,
            "theta_z_deg": pose.theta_z}


def check_lateral_pose(current, start):
    xy_mm = math.hypot(current["x_m"] - start["x_m"], current["y_m"] - start["y_m"]) * 1000
    angle = max(abs((current[k] - start[k] + 180) % 360 - 180)
                for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg"))
    if xy_mm > 1.0 or angle > 0.5:
        raise ValueError(f"XY/orientation drift: {xy_mm:.2f} mm, {angle:.3f} deg")


class VerticalTrial:
    def __init__(self, start, max_descent_mm=10.0):
        self.start = dict(start)
        self.command_z = start["z_m"]
        self.floor_z = start["z_m"] - max_descent_mm / 1000
        self.rim_z = None

    def mark_rim(self, measured):
        if self.rim_z is not None:
            raise ValueError("Rim height is already recorded for this trial")
        check_lateral_pose(measured, self.start)
        if abs(measured["z_m"] - self.command_z) > 0.001:
            raise ValueError("Measured Z differs from commanded Z by more than 1 mm")
        self.rim_z = measured["z_m"]

    def plan(self, direction):
        if direction == "d":
            z = self.command_z - 0.001
            floor = self.floor_z
            if self.rim_z is not None:
                floor = max(floor, self.rim_z - 0.002)
            if z < floor - 1e-9:
                raise ValueError("Downward limit reached; use U or HOME to withdraw")
        elif direction == "u":
            z = min(self.command_z + 0.001, self.start["z_m"])
        elif direction == "home":
            z = self.start["z_m"]
        else:
            raise ValueError("Expected D, U, RIM, HOME, or Q")
        return dict(self.start, z_m=z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--max-descent-mm", type=float, default=10.0)
    parser.add_argument("--probe-up-mm", type=float, default=0.0,
                        help="test a single finite upward jog of up to 2 mm, then exit")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_descent_mm) or not 0 < args.max_descent_mm <= 30:
        parser.error("Max descent must be in (0, 30] mm")
    if not math.isfinite(args.probe_up_mm) or not 0 <= args.probe_up_mm <= 2:
        parser.error("Upward probe must be between 0 and 2 mm")

    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Base_pb2, Session_pb2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    output = ROOT / "outputs" / ("dry_insertion_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print(f"Kortex: {error}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    session_open, moving = False, False
    base = None
    report = {"status": "opened", "events": [], "pipette_actuated": False,
              "motion_backend": "finite_cartesian_action",
              "created_utc": datetime.now(timezone.utc).isoformat()}

    def save():
        if output.exists():
            (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    try:
        transport.connect(args.ip, 10000)
        session = Session_pb2.CreateSessionInfo()
        session.username, session.password = args.username, password
        session.session_inactivity_timeout = 600_000
        session.connection_inactivity_timeout = 2_000
        sessions.CreateSession(session)
        session_open = True
        base = BaseClient(router)
        cyclic = BaseCyclicClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected six-axis robot")
        if base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError("Expected existing SINGLE_LEVEL_SERVOING; no mode change made")
        output.mkdir(parents=True)
        print(f"Log: {output / 'report.json'}", flush=True)
        print("Waiting for initial pose to settle...", flush=True)
        report["initial_settling_samples"] = []
        def log_initial(elapsed, pose):
            report["initial_settling_samples"].append({"elapsed_s": elapsed, "pose": pose})
        start = settled_pose(lambda: read_pair(cyclic)[1], lambda p: None,
                             on_sample=log_initial)
        command_anchor, fresh = read_pair(cyclic)
        relative_z_plan(command_anchor, start, 0.)
        if math.sqrt(sum((fresh[k] - start[k])**2 for k in ("x_m", "y_m", "z_m"))) > .0002:
            raise ValueError("Starting measured pose changed after settling")
        last_commanded = dict(command_anchor)
        trial = VerticalTrial(start, args.max_descent_mm)
        report.update(start_pose=start, commanded_start_pose=command_anchor, max_descent_mm=args.max_descent_mm)
        save()
        print("Initial hover:", json.dumps(start), flush=True)
        print("Backend: one finite action per jog; no velocity pulses or automatic corrections.")
        print("D: down 1 mm | U: up 1 mm | RIM: mark observed rim | HOME: withdraw | Q: quit")
        print("Watch the tip from the side. Mark RIM only when the tip is level with the opening.")
        print("Ctrl+C stops active motion. Q leaves the robot at its current pose.")
        if not args.execute:
            print("Preview only. Add --execute to enable interactive jogs.")
            report["status"] = "preview_only"
            return 0
        def jog_to(target):
            nonlocal moving, last_commanded
            current_event = report["events"][-1]
            current_event["settling_samples"] = []
            delta_mm = (target["z_m"] - start["z_m"]) * 1000
            plan = relative_z_plan(command_anchor, start, delta_mm)
            current_event["finite_plan"] = plan
            save()
            print(f"Commanded Z target {plan['commanded_target']['z_m']:.6f} m; "
                  f"expected measured Z {target['z_m']:.6f} m", flush=True)
            moving = True
            execute_action_once(base, plan["commanded_target"])
            print("Action complete; waiting for stable endpoint...", flush=True)
            def log_settling(elapsed, pose):
                current_event["settling_samples"].append({"elapsed_s": elapsed, "pose": pose})
                if len(current_event["settling_samples"]) % 5 == 0:
                    save()
            measured = settled_pose(lambda: read_pair(cyclic)[1],
                                    lambda pose: check_lateral_pose(pose, start), on_sample=log_settling)
            current_event["after"] = measured
            current_event["measured_z_error_mm"] = (measured["z_m"] - target["z_m"]) * 1000
            save()
            if abs(current_event["measured_z_error_mm"]) > .75:
                raise ValueError(f"Finite Z endpoint error {current_event['measured_z_error_mm']:+.2f} mm exceeds 0.75 mm; no correction sent")
            last_commanded = read_pair(cyclic)[0]
            moving = False
            return measured

        if args.probe_up_mm:
            target = dict(start, z_m=start["z_m"] + args.probe_up_mm / 1000)
            event = {"action": "upward_probe", "before": start, "target": target}
            report["events"].append(event)
            save()
            print(f"Upward test: +{args.probe_up_mm:.1f} mm; Z target {target['z_m']:.6f} m", flush=True)
            after = jog_to(target)
            event["after"] = after
            event["measured_z_error_mm"] = (after["z_m"] - target["z_m"]) * 1000
            report["status"] = "upward_probe_complete"
            print(json.dumps(event, indent=2), flush=True)
            return 0
        while True:
            action = input("D / U / RIM / HOME / Q > ").strip().lower()
            if action == "q":
                report["status"] = "operator_finished"
                break
            if not action:
                continue
            print("Waiting for stable pose...", flush=True)
            measured = settled_pose(lambda: read_pair(cyclic)[1],
                                    lambda p: check_lateral_pose(p, start))
            live_commanded = read_pair(cyclic)[0]
            command_shift = math.sqrt(sum((live_commanded[k] - last_commanded[k])**2 for k in ("x_m", "y_m", "z_m")))
            command_rotation = max(abs((live_commanded[k] - last_commanded[k] + 180) % 360 - 180)
                                   for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg"))
            if command_shift > .0002 or command_rotation > .2:
                raise ValueError("Commanded pose changed outside this jog session; stopped")
            check_lateral_pose(measured, trial.start)
            if abs(measured["z_m"] - trial.command_z) > 0.001:
                raise ValueError("Measured Z differs from last command by over 1 mm; stopped")
            if action == "rim":
                trial.mark_rim(measured)
                report["rim_pose"] = measured
                print("Rim recorded. Maximum permitted target depth below rim: 2 mm.", flush=True)
                save()
                continue
            try:
                target = trial.plan(action)
            except ValueError as exc:
                print(str(exc), flush=True)
                continue
            if abs(target["z_m"] - measured["z_m"]) < 0.0001:
                print("Already at that height.")
                continue
            event = {"action": action, "before": measured, "target": target,
                     "created_utc": datetime.now(timezone.utc).isoformat()}
            report["events"].append(event)
            save()
            print(f"Target Z = {target['z_m']:.6f} m | depth below initial hover "
                  f"{(start['z_m'] - target['z_m']) * 1000:.1f} mm", flush=True)
            after = jog_to(target)
            event["after"] = after
            event["measured_z_error_mm"] = (after["z_m"] - target["z_m"]) * 1000
            save()
            trial.command_z = target["z_m"]
            print(f"Measured Z = {after['z_m']:.6f} m | target error {event['measured_z_error_mm']:+.2f} mm", flush=True)
            report["last_measured_pose"] = after
            save()
    except (KeyboardInterrupt, EOFError):
        report["status"] = "operator_stopped"
        print("Stopped; no automatic withdrawal.", flush=True)
    except Exception as exc:
        report.update(status="failed", reason=str(exc))
        print(f"Dry insertion stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        if moving and base is not None:
            try:
                base.Stop()
            except Exception as exc:
                print(f"Stop RPC failed: {exc}; use physical stop.", file=sys.stderr)
        save()
        if session_open:
            try:
                sessions.CloseSession()
            except Exception:
                pass
        try:
            transport.disconnect()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
