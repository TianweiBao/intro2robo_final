"""Pivot (TCP) calibration: find the pipette tip in the current Kortex tool frame.

The operator jogs the robot (Web App / joystick) so the pipette tip lightly
touches ONE fixed bench point from 5-8 clearly different wrist orientations.
This script only READS settled poses; it never sends motion.

For every touch i:  R_i @ t + p_i = p
  R_i, p_i : measured Kortex tool pose (base frame)
  t        : tip position in the tool frame      (unknown)
  p        : fixed point in the base frame       (unknown)
Stacked [R_i  -I][t; p] = -p_i is solved by least squares.

Capture (robot, read-only):
  python scripts/pivot_tcp_calibration.py capture --output-dir outputs/pivot_tcp_01
Re-solve saved poses (offline):
  python scripts/pivot_tcp_calibration.py solve outputs/pivot_tcp_01/poses.json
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.kinova_pose_bridge import rotation_xyz_extrinsic  # noqa: E402

POSE_KEYS = ("x_m", "y_m", "z_m", "theta_x_deg", "theta_y_deg", "theta_z_deg")
# Default acceptance; see docs/PROJECTJESUS.md step 2a.
MAX_RMS_M = .001
MAX_RESIDUAL_M = .002
MIN_POSES = 5
MIN_SPAN_DEG = 30.
MIN_ROTATION_EXCITATION = .25  # smallest singular value of stacked (R_i - R_mean)
MAX_LOO_SPREAD_M = .001


def rotation(pose):
    return np.asarray(rotation_xyz_extrinsic(pose["theta_x_deg"], pose["theta_y_deg"], pose["theta_z_deg"]), float)


def angle_between_deg(a, b):
    cosine = (np.trace(a.T @ b)-1.)/2.
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def solve_pivot(poses):
    """Least-squares tip offset (tool frame) and fixed point (base frame), in meters."""
    if len(poses) < 3:
        raise ValueError("At least three poses are needed to solve; collect five or more")
    rows, rhs = [], []
    for pose in poses:
        rows.append(np.hstack([rotation(pose), -np.eye(3)]))
        rhs.append(-np.asarray([pose["x_m"], pose["y_m"], pose["z_m"]], float))
    a, b = np.vstack(rows), np.concatenate(rhs)
    solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    tip, point = solution[:3], solution[3:]
    residuals = [float(np.linalg.norm(rotation(p) @ tip+np.asarray([p["x_m"], p["y_m"], p["z_m"]])-point))
                 for p in poses]
    return tip, point, residuals


def rotation_quality(poses):
    """Pivot geometry: rotations must span several axes, not one hinge."""
    rotations = [rotation(p) for p in poses]
    mean = np.mean(rotations, axis=0)
    excitation = float(np.linalg.svd(np.vstack([r-mean for r in rotations]), compute_uv=False)[-1])
    span = max((angle_between_deg(a, b) for i, a in enumerate(rotations) for b in rotations[i+1:]), default=0.)
    return {"max_pairwise_rotation_deg": span, "rotation_excitation": excitation}


def leave_one_out(poses):
    if len(poses) < 4:
        return None
    tips = [solve_pivot(poses[:i]+poses[i+1:])[0] for i in range(len(poses))]
    center = np.mean(tips, axis=0)
    return float(max(np.linalg.norm(t-center) for t in tips))


def kortex_tool_transform(current, tip):
    """New Kortex tool translation = current tool transform composed with the tip offset.
    Orientation is left unchanged. Returns None if the current transform is unknown."""
    if current is None:
        return None
    r = rotation(current)
    translation = np.asarray([current["x_m"], current["y_m"], current["z_m"]], float)+r@tip
    return dict(zip(POSE_KEYS, [*translation.tolist(), current["theta_x_deg"],
                                current["theta_y_deg"], current["theta_z_deg"]]))


def teach_cross_check(tip, poses):
    """Compare with the fixed-orientation rim teach (tool minus opening, base frame)."""
    path = ROOT/"config/rack_work_red_01_candidate.json"
    if not path.exists():
        return None
    teach = json.loads(path.read_text(encoding="utf-8"))
    r = rotation(teach["tool_orientation_kortex_deg"])
    teach_tip = r.T @ -np.asarray(teach["tool_minus_opening_at_rim_base_xyz_m"], float)
    return {"source": str(path.relative_to(ROOT)), "teach_tip_in_tool_m": teach_tip.tolist(),
            "difference_mm": float(np.linalg.norm(teach_tip-tip)*1000),
            "note": "The teach was operator-observed against a rim; a few mm of disagreement is expected. "
                    "Tens of mm means a wrong touch, a slipped tool or a different tool frame."}


def evaluate(poses, current_tool=None):
    tip, point, residuals = solve_pivot(poses)
    quality = rotation_quality(poses)
    loo = leave_one_out(poses)
    rms = float(math.sqrt(np.mean(np.square(residuals))))
    checks = {
        f"at least {MIN_POSES} poses": len(poses) >= MIN_POSES,
        f"residual RMS <= {MAX_RMS_M*1000:g} mm": rms <= MAX_RMS_M,
        f"max residual <= {MAX_RESIDUAL_M*1000:g} mm": max(residuals) <= MAX_RESIDUAL_M,
        f"rotation span >= {MIN_SPAN_DEG:g} deg": quality["max_pairwise_rotation_deg"] >= MIN_SPAN_DEG,
        "rotations about several axes (not one hinge)": quality["rotation_excitation"] >= MIN_ROTATION_EXCITATION,
        f"leave-one-out tip spread <= {MAX_LOO_SPREAD_M*1000:g} mm": loo is not None and loo <= MAX_LOO_SPREAD_M,
    }
    worst = int(np.argmax(residuals))
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "pose_count": len(poses),
        "tip_in_current_tool_frame_m": tip.tolist(),
        "tip_offset_length_mm": float(np.linalg.norm(tip)*1000),
        "fixed_point_base_m": point.tolist(),
        "residuals_mm": [r*1000 for r in residuals],
        "residual_rms_mm": rms*1000,
        "worst_pose_index": worst,
        "leave_one_out_tip_spread_mm": None if loo is None else loo*1000,
        **quality,
        "current_kortex_tool_transform": current_tool,
        "suggested_kortex_tool_transform": kortex_tool_transform(current_tool, tip),
        "teach_cross_check": teach_cross_check(tip, poses),
        "motion_command_sent": False,
        "next": "Enter the suggested tool transform (and measured payload) in Kortex, then rotate the wrist "
                "+/-20 deg about the tip in Cartesian mode: the tip must stay on the point within 1-2 mm.",
    }


def print_result(result):
    print(f"\nPivot calibration {result['status'].upper()} ({result['pose_count']} poses)")
    for name, ok in result["checks"].items():
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    tip = np.asarray(result["tip_in_current_tool_frame_m"])*1000
    print(f"  tip in current tool frame: [{tip[0]:.2f}, {tip[1]:.2f}, {tip[2]:.2f}] mm "
          f"(|t| = {result['tip_offset_length_mm']:.1f} mm)")
    print(f"  residual RMS {result['residual_rms_mm']:.2f} mm, worst pose #{result['worst_pose_index']} "
          f"{result['residuals_mm'][result['worst_pose_index']]:.2f} mm")
    print(f"  rotation span {result['max_pairwise_rotation_deg']:.1f} deg, excitation {result['rotation_excitation']:.2f}")
    if result["leave_one_out_tip_spread_mm"] is not None:
        print(f"  leave-one-out tip spread {result['leave_one_out_tip_spread_mm']:.2f} mm")
    if result["suggested_kortex_tool_transform"]:
        s = result["suggested_kortex_tool_transform"]
        print("  suggested Kortex tool transform: "
              f"x={s['x_m']:.4f} y={s['y_m']:.4f} z={s['z_m']:.4f} m, "
              f"theta=({s['theta_x_deg']:.2f}, {s['theta_y_deg']:.2f}, {s['theta_z_deg']:.2f}) deg")
    else:
        print("  current Kortex tool transform unknown: add the tip offset to the existing tool transform yourself")
    if result["teach_cross_check"]:
        print(f"  vs. rim teach: {result['teach_cross_check']['difference_mm']:.1f} mm apart")
    if result["status"] != "passed":
        print("  Retake the worst pose(s) or add poses tilted about a different axis; do not loosen the checks.")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def connect(ip, username):
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Session_pb2
    password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass(f"Password for {username}@{ip}: ")
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda e: print(f"Kortex: {e}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    transport.connect(ip, 10000)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = username, password
    info.session_inactivity_timeout, info.connection_inactivity_timeout = 600_000, 2_000
    sessions.CreateSession(info)
    return transport, sessions, router, BaseClient(router), BaseCyclicClient(router)


def read_tool_configuration(router):
    """Current Kortex tool transform, if this firmware exposes it (read-only)."""
    try:
        from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
        config = ControlConfigClient(router).GetToolConfiguration()
        t = config.tool_transform
        return {"x_m": t.x, "y_m": t.y, "z_m": t.z, "theta_x_deg": t.theta_x,
                "theta_y_deg": t.theta_y, "theta_z_deg": t.theta_z,
                "payload_mass_kg": config.payload_mass,
                "payload_mass_center_m": [config.payload_mass_center.x, config.payload_mass_center.y,
                                          config.payload_mass_center.z]}
    except Exception as exc:
        print(f"Could not read the Kortex tool configuration ({exc}); record it from the Web App.", file=sys.stderr)
        return None


def capture(args):
    from scripts.check_finite_z_move import read_pair
    from scripts.kinova_feedback_z import settled_pose
    output = args.output_dir or ROOT/"outputs"/("pivot_tcp_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if output.exists():
        raise SystemExit("Choose a new output directory to preserve earlier sessions")
    output.mkdir(parents=True)
    transport, sessions, router, base, cyclic = connect(args.ip, args.username)
    session = {"schema_version": 1, "scope": "pivot_tcp_calibration_capture", "motion_command_sent": False,
               "created_utc": datetime.now(timezone.utc).isoformat(), "poses": []}
    try:
        session["kortex_tool_configuration"] = read_tool_configuration(router)
        print(__doc__.split("Capture")[0])
        print("Jog the tip onto the bench point, let go of the controls, then press Enter here.\n"
              "Commands: Enter = record, u = undo last, q = finish and solve.\n"
              "Touch lightly: pressing the tip into the point bends the holder and biases the result.")
        while True:
            command = input(f"[{len(session['poses'])} recorded] > ").strip().lower()
            if command == "q":
                break
            if command == "u":
                if session["poses"]:
                    session["poses"].pop()
                    write_json(output/"poses.json", session)
                    print("Removed the last pose.")
                continue
            if command:
                print("Press Enter, u or q.")
                continue
            try:
                pose = settled_pose(lambda: read_pair(cyclic)[1], lambda _: None, timeout_s=10.)
            except Exception as exc:
                print(f"Not recorded: {exc}. Let the arm settle and retry.")
                continue
            new = rotation(pose)
            closest = min((angle_between_deg(new, rotation(p)) for p in session["poses"]), default=None)
            if closest is not None and closest < 5.:
                print(f"Warning: only {closest:.1f} deg from an earlier pose; tilt the wrist more for useful data.")
            joints = [j.value for j in base.GetMeasuredJointAngles().joint_angles]
            session["poses"].append(dict(pose, joint_angles_deg=joints,
                                         recorded_utc=datetime.now(timezone.utc).isoformat()))
            write_json(output/"poses.json", session)
            print(f"Recorded pose {len(session['poses'])}: "
                  f"xyz=({pose['x_m']:.4f}, {pose['y_m']:.4f}, {pose['z_m']:.4f}) m")
            if len(session["poses"]) >= 3:
                tip, _, residuals = solve_pivot(session["poses"])
                print(f"  running fit: |t|={np.linalg.norm(tip)*1000:.1f} mm, worst residual {max(residuals)*1000:.2f} mm")
    finally:
        try: sessions.CloseSession()
        except Exception: pass
        try: transport.disconnect()
        except Exception: pass
    if len(session["poses"]) < 3:
        print("Fewer than three poses; nothing solved.")
        return 1
    result = evaluate(session["poses"], session.get("kortex_tool_configuration"))
    write_json(output/"result.json", result)
    print_result(result)
    print(f"\nSaved {output/'poses.json'} and {output/'result.json'}")
    return 0 if result["status"] == "passed" else 2


def solve(args):
    session = json.loads(args.poses.read_text(encoding="utf-8"))
    poses = session["poses"]
    for index in sorted(set(args.exclude), reverse=True):
        poses.pop(index)
    result = evaluate(poses, session.get("kortex_tool_configuration"))
    result["excluded_pose_indices"] = sorted(set(args.exclude))
    print_result(result)
    if args.output:
        if args.output.exists():
            raise SystemExit("Choose a new output file to preserve earlier results")
        write_json(args.output, result)
        print(f"Saved {args.output}")
    return 0 if result["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture", help="record settled touch poses from the robot (read-only)")
    cap.add_argument("--output-dir", type=Path)
    cap.add_argument("--ip", default="192.168.1.10")
    cap.add_argument("--username", default="admin")
    sol = commands.add_parser("solve", help="solve saved poses offline")
    sol.add_argument("poses", type=Path)
    sol.add_argument("--exclude", type=int, nargs="*", default=[], help="pose indices to drop (0-based)")
    sol.add_argument("--output", type=Path)
    args = parser.parse_args()
    return capture(args) if args.command == "capture" else solve(args)


if __name__ == "__main__":
    raise SystemExit(main())
