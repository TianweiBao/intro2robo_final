"""Pipette-tip calibration for the top-grasp (vertical) mount. Never moves the robot.

Records touch-off observations (tip gently on a point of KNOWN base height),
solves tip_in_tool_m (tip position in the Kortex tool frame), and verifies a
calibration on independent observations. The operator jogs the arm (Web App);
this script only reads poses (--live, read-only Kortex) or takes typed ones.

  record  append one observation to SESSION/observations.json
  solve   least-squares fit + gates -> SESSION/tip_calibration_<utc>.json
  verify  compare a calibration with a separate verification session
  predict print the tip position implied by a calibration for one pose

Reference heights: base Z of the plate top is config plate_top_base_z_m; the table
top is 12.70 mm below it (-12.70). The plate holes are within ~13 cm of the base,
where a vertical pipette is cramped/unreachable: touch on the TABLE ~0.23-0.30 m
out from the base (clear of the rack/fixtures) and on a measured gauge block there.
Use touches at Web App theta_z 0, 90 and 180 (its range is 0..180), >=90 degrees spread
(rotate only J6 / Web App theta_z between touches at the same point), so the
lateral tip offset is separable from the reference position.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.top_grasp import (POSE_KEYS, heading_yaw_deg, pose_rotation, solve_tip_calibration,
                                   tilt_from_vertical_deg, tip_position, verify_tip_calibration)

# Hover configuration (plate height, calibration gates), 1-inch plate hole grid, and plate pose.
CONFIG = ROOT/"config/top_grasp_hover.json"
GRID = ROOT/"config/plate_grid_points_1inch_candidate.json"
PLATE = ROOT/"config/physical_plate_frame.json"


def read_json(path):
    """Load a JSON file given as a repository-relative or absolute path."""
    return json.loads(repo_artifact_path(path).read_text())


def typed_pose(values):
    """Convert six Web App numbers (X Y Z in mm, theta X Y Z in deg) into a pose dict in metres/degrees."""
    value = np.asarray(values, float)
    # Exactly six finite numbers are required.
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("Enter six Web App values: X Y Z (mm) then theta X Y Z (deg)")
    return dict(zip(POSE_KEYS, np.r_[value[:3]/1000, value[3:]].tolist()))


def hole_reference_xy(label):
    """Robot-base XY (metres) of a numbered plate hole, from the plate grid and plate pose."""
    grid = read_json(GRID)
    hole = next((point for point in grid["points"] if point["label"] == label), None)
    # Unknown hole number.
    if hole is None:
        raise ValueError(f"Unknown plate hole {label}")
    base = np.asarray(read_json(PLATE)["base_mount"]["T_base_from_plate"]["matrix"], float)
    return (base @ np.r_[np.asarray(hole["grid_steps_xy"])*grid["grid_pitch_m"], 0, 1])[:2].tolist()


def read_live(ip, username):
    """Read-only: measured tool pose, joints and the active tool transform."""
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
    from kortex_api.autogen.messages import Session_pb2
    password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass(f"Password for {username}@{ip}: ")
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print("Kortex:", error, file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    opened = False
    try:
        transport.connect(ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = username, password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 60_000, 2_000
        sessions.CreateSession(info)
        opened = True
        base, config = BaseClient(router), ControlConfigClient(router)
        pose = base.GetMeasuredCartesianPose()
        # Wrap joint angles to [-180, 180).
        joints = [((joint_angle.value+180) % 360)-180 for joint_angle in base.GetMeasuredJointAngles().joint_angles]
        tool = config.GetToolConfiguration().tool_transform
        return (dict(zip(POSE_KEYS, (pose.x, pose.y, pose.z, pose.theta_x, pose.theta_y, pose.theta_z))), joints,
                dict(zip(POSE_KEYS, (tool.x, tool.y, tool.z, tool.theta_x, tool.theta_y, tool.theta_z))))
    finally:
        # Log out (if logged in) and disconnect, ignoring shutdown errors.
        if opened:
            try:
                sessions.CloseSession()
            except Exception:
                pass
        try:
            transport.disconnect()
        except Exception:
            pass


def inside_repo(path):
    """Resolve a session folder and refuse paths outside this repository."""
    resolved = Path(path).resolve()
    # Calibration data must stay inside the repository.
    if ROOT not in resolved.parents:
        raise ValueError("Keep calibration sessions inside this repository")
    return resolved


def load_observations(session):
    """Observations recorded so far in a session (empty list for a new session)."""
    path = session/"observations.json"
    return json.loads(path.read_text())["observations"] if path.exists() else []


def main():
    """Run one sub-command: record, solve, verify or predict. None of them moves the robot."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    sub = parser.add_subparsers(dest="operation", required=True)
    record = sub.add_parser("record")
    record.add_argument("--session", type=Path, required=True)
    record.add_argument("--group", required=True, help="name of the touched point; same name = same physical point")
    height = record.add_mutually_exclusive_group(required=True)
    height.add_argument("--height-above-plate-mm", type=float,
                        help="measured height of the touched surface above the plate top (0 = plate, -12.70 = table)")
    height.add_argument("--height-unknown", action="store_true",
                        help="tip seated in a self-centering hole (e.g. a glued nut): constrains lateral XY only; "
                             "tip length must come from other touches with a known height")
    where = record.add_mutually_exclusive_group()
    where.add_argument("--reference-hole", type=int, help="touched point is centred on this numbered plate hole")
    where.add_argument("--reference-xy-mm", type=float, nargs=2, help="known base XY of the touched point")
    source = record.add_mutually_exclusive_group(required=True)
    source.add_argument("--pose-mm", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"))
    source.add_argument("--live", action="store_true", help="read the measured pose from the robot (read-only)")
    record.add_argument("--confirm-touching", action="store_true", required=True,
                        help="tip is just touching the reference (paper drag test), pipette seated, gripper closed")
    record.add_argument("--note", default="")
    record.add_argument("--ip", default="192.168.1.10")
    record.add_argument("--username", default="admin")
    solve = sub.add_parser("solve")
    solve.add_argument("--session", type=Path, required=True)
    solve.add_argument("--gate-profile", choices=["standard", "hover_only", "hover_test"], default="standard",
                       help="hover_only: operator-approved relaxed lateral gates; result usable for hover, never insertion")
    solve.add_argument("--exclude", type=int, nargs="+", default=[], metavar="N",
                       help="1-based observation numbers to leave out (kept on record; reason via --exclude-reason)")
    solve.add_argument("--exclude-reason", default="")
    verify = sub.add_parser("verify")
    verify.add_argument("--calibration", type=Path, required=True)
    verify.add_argument("--session", type=Path, required=True, help="separate session NOT used to solve")
    verify.add_argument("--max-z-error-mm", type=float, default=1.0)
    verify.add_argument("--max-xy-error-mm", type=float, default=1.5)
    predict = sub.add_parser("predict")
    predict.add_argument("--calibration", type=Path, required=True)
    predict.add_argument("--pose-mm", type=float, nargs=6, required=True, metavar=("X", "Y", "Z", "RX", "RY", "RZ"))
    args = parser.parse_args()
    settings = read_json(args.config)

    # record: store one touch-off observation (tool pose + known reference height).
    if args.operation == "record":
        session = inside_repo(args.session)
        # Reject implausible reference heights.
        if not args.height_unknown and (not np.isfinite(args.height_above_plate_mm)
                                        or not -50 <= args.height_above_plate_mm <= 300):
            raise ValueError("Reference height above plate must be -50..300 mm (table top = -12.70)")
        # Pose read from the robot (read-only) or typed from the Web App.
        if args.live:
            pose, joints, tool = read_live(args.ip, args.username)
        else:
            pose, joints, tool = typed_pose(args.pose_mm), None, None
        tilt = tilt_from_vertical_deg(pose)
        # The pipette must be pointing straight down when touching.
        if tilt > settings["tip_calibration_gates"]["max_tilt_deg"]:
            raise ValueError(f"Tool is {tilt:.2f} deg from vertical; set theta_x=180, theta_y=0 before touching")
        reference_xy = (hole_reference_xy(args.reference_hole) if args.reference_hole is not None else
                        None if args.reference_xy_mm is None else (np.asarray(args.reference_xy_mm)/1000).tolist())
        observation = dict(group=args.group, tool_pose=pose, joints_deg=joints, kortex_tool_transform=tool,
                           pose_source="live_read_only" if args.live else "typed_web_app",
                           reference_z_m=None if args.height_unknown else
                           settings["plate_top_base_z_m"]+args.height_above_plate_mm/1000,
                           height_above_plate_mm=args.height_above_plate_mm, reference_hole=args.reference_hole,
                           reference_xy_m=reference_xy, tilt_from_vertical_deg=tilt,
                           yaw_deg=heading_yaw_deg(pose_rotation(pose)), note=args.note,
                           recorded_utc=datetime.now(timezone.utc).isoformat(), robot_motion_sent=False)
        observations = load_observations(session)+[observation]
        session.mkdir(parents=True, exist_ok=True)
        (session/"observations.json").write_text(json.dumps(dict(
            schema_version=1, scope="top_grasp_tip_touch_observations", observations=observations), indent=2)+"\n")
        print(f"Recorded observation {len(observations)} (group {args.group}, yaw {observation['yaw_deg']:.1f} deg, "
              f"tilt {tilt:.2f} deg) in {session/'observations.json'}. No robot motion.")
        return

    # solve: least-squares fit of the tip position in the tool frame, then acceptance gates.
    if args.operation == "solve":
        session = inside_repo(args.session)
        observations = load_observations(session)
        # Excluded numbers must refer to recorded observations.
        if any(not 1 <= observation_number <= len(observations) for observation_number in args.exclude):
            raise ValueError(f"--exclude numbers must be 1..{len(observations)}")
        # Exclusions must be justified in the record.
        if args.exclude and not args.exclude_reason:
            raise ValueError("Give --exclude-reason when excluding observations")
        used = [observation_number for observation_number in range(1, len(observations)+1)
                if observation_number not in set(args.exclude)]
        observations = [observations[observation_number-1] for observation_number in used]
        tools = {json.dumps(observation["kortex_tool_transform"], sort_keys=True) for observation in observations
                 if observation["kortex_tool_transform"]}
        # All observations must share one controller tool frame.
        if len(tools) > 1:
            raise ValueError("Observations were recorded with different Kortex tool transforms")
        gates = settings[{"standard": "tip_calibration_gates", "hover_only": "tip_calibration_gates_hover_only",
                          "hover_test": "tip_calibration_gates_hover_test"}[args.gate_profile]]
        result = solve_tip_calibration(observations, gates={k: v for k, v in gates.items() if "note" not in k})
        result.update(grade=args.gate_profile, insertion_qualified=args.gate_profile == "standard" and result["accepted"])
        result.update(session=str(session.relative_to(ROOT)), observations=len(observations), observations_used=used,
                      observations_excluded=sorted(set(args.exclude)), exclude_reason=args.exclude_reason or None,
                      kortex_tool_transform=json.loads(tools.pop()) if tools else settings["tool"]["expected_kortex_tool_transform"],
                      kortex_tool_transform_source="live_read" if observations and all(observation["kortex_tool_transform"] for observation in observations)
                      else "declared_config (typed poses)",
                      created_utc=datetime.now(timezone.utc).isoformat(), robot_motion_sent=False,
                      validity="Only for this pipette seating in the gripper; re-verify after any regrasp/bump. "
                               "Independent verification (verify) recommended before execution.")
        output = session/f"tip_calibration_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        output.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps({k: result[k] for k in ("tip_in_tool_m", "tip_length_along_tool_z_mm", "lateral_offset_mm",
                                                  "residual_rms_mm", "residual_max_mm", "checks", "accepted")}, indent=2))
        print("Saved", output)
        # Tell the operator when the fit failed its gates.
        if not result["accepted"]:
            print("NOT ACCEPTED: add observations (more yaws/groups) or re-touch; see failed checks above.")
        return

    calibration = read_json(args.calibration)
    # verify: compare the calibration against a separate set of touches.
    if args.operation == "verify":
        rows = verify_tip_calibration(calibration, load_observations(inside_repo(args.session)))
        passed = all((row["z_error_mm"] is None or abs(row["z_error_mm"]) <= args.max_z_error_mm)
                     and row.get("xy_error_mm", 0) <= args.max_xy_error_mm
                     for row in rows) and bool(rows)
        print(json.dumps(dict(rows=rows, passed=passed, max_z_error_mm=args.max_z_error_mm,
                              max_xy_error_mm=args.max_xy_error_mm), indent=2))
        return
    # predict: where the tip would be for one typed pose.
    print(json.dumps(dict(tip_base_mm=(tip_position(typed_pose(args.pose_mm), calibration["tip_in_tool_m"])*1000).tolist()),
                     indent=2))


if __name__ == "__main__":
    try:
        main()
    # Show input errors as a short message instead of a traceback.
    except (ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
