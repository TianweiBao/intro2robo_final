"""Read-only paired side-camera/robot capture of tip alignment at a tube rim.

Run in kinova, with the side camera free. Keys 1..4 select the occupied opening
using the displayed labels; S captures at the rim; Q exits. Position the robot
using the separate dry-insertion jog or Web App. This script has no motion RPC.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.hardware_work import checked_rack, teach_from_rim, targets_from_teach
from pipette_sim.labware_pose import estimate_labware, annotate_frames, load_calibration, project
from pipette_sim.physical_camera import PhysicalCamera, load_profile, validate_session_match, write_json, utc_now
from pipette_sim.physical_print import load_physical_object_frames
from scripts.kinova_pose_bridge import transform_from_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, default=3)
    parser.add_argument("--profile", type=Path, default=ROOT / "config/camera_side_innomaker_u20cam.json")
    parser.add_argument("--calibration", type=Path, default=ROOT / "config/camera_side_innomaker_physical_94pct_03.json")
    parser.add_argument("--physical-calibration", type=Path, default=ROOT / "config/physical_calibration.json")
    parser.add_argument("--backend", choices=("dshow", "msmf", "v4l2", "auto"), default="dshow")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    intrinsics = load_calibration(args.calibration)
    validate_session_match(intrinsics, profile)
    if not intrinsics.get("review", {}).get("passes_pixel_review"):
        parser.error("Side intrinsics must pass held-out pixel review")
    physical = json.loads(args.physical_calibration.read_text(encoding="utf-8"))
    mount = physical["transforms"]["T_base_from_side_camera"]
    if mount["status"] != "calibrated" or mount["matrix"] is None:
        parser.error("Side camera to base transform is unavailable")
    base_from_camera = np.asarray(mount["matrix"], float)
    openings = json.loads((ROOT / "config/rack_opening_frames.json").read_text(encoding="utf-8"))
    points = [np.asarray(openings["transforms"][f"T_rack_from_tube_{i}"]["matrix"], float)[:3, 3]
              for i in range(1, 5)]
    geometry = load_physical_object_frames()
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.messages import Session_pb2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    output = ROOT / "outputs" / ("rack_work_teach_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print(f"Kortex: {error}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    session_open = False
    camera = None
    try:
        camera = PhysicalCamera(args.source, profile, backend=args.backend)
        validate_session_match(intrinsics, profile, camera.metadata())
        transport.connect(args.ip, 10000)
        session = Session_pb2.CreateSessionInfo()
        session.username, session.password = args.username, password
        session.session_inactivity_timeout = 600_000
        session.connection_inactivity_timeout = 2_000
        sessions.CreateSession(session)
        session_open = True
        base = BaseClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected six-axis robot")
        window = "Rim teach (read only) | 1..4 opening | S save at rim | Q quit"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 1100, 650)
        selected = None
        last_robot_ping = time.monotonic()
        print("No robot motion in this script. Use the separate Z jog or Web App.")
        print("Select the occupied opening using labels 1..4. At tip-level-with-rim, press S.")
        print(f"Output: {output}", flush=True)
        while True:
            if time.monotonic() - last_robot_ping > 30.0:
                base.GetArmState()  # Read-only keepalive while the operator jogs.
                last_robot_ping = time.monotonic()
            frame, stamp = camera.read()
            prediction = estimate_labware(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), intrinsics, geometry)
            rack = prediction["objects"]["rack"]
            valid = (rack["valid"] and rack["status"] == "ok_multi_tag"
                     and len(rack["contributing_ids"]) >= 2)
            view = cv2.cvtColor(annotate_frames(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), prediction, intrinsics), cv2.COLOR_RGB2BGR)
            if rack["valid"]:
                pixels = project(points, rack["T_camera_from_object"],
                                 np.asarray(intrinsics["camera_matrix"], float),
                                 np.asarray(intrinsics["distortion_coefficients"], float))
                for number, (u, v) in enumerate(pixels, 1):
                    color = (0, 255, 0) if number == selected else (0, 255, 255)
                    cv2.circle(view, (round(u), round(v)), 10, color, 2)
                    cv2.putText(view, str(number), (round(u) + 12, round(v) - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, .9, color, 3)
            label = f"rack {rack['status']} | IDs {rack['contributing_ids']} | selected opening {selected or 'NONE'}"
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, 45), (0, 0, 0), -1)
            cv2.putText(view, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .7,
                        (0, 255, 0) if valid else (0, 180, 255), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("1") <= key <= ord("4"):
                selected = key - ord("0")
            if key not in (ord("s"), ord("S")):
                continue
            if not valid or selected is None:
                print("Capture needs at least two rack tags and a selected opening (1..4).", flush=True)
                continue
            before = base.GetMeasuredCartesianPose()
            capture_frame, capture_stamp = camera.read()
            capture_prediction = estimate_labware(cv2.cvtColor(capture_frame, cv2.COLOR_BGR2RGB), intrinsics, geometry)
            capture_rack = capture_prediction["objects"]["rack"]
            after = base.GetMeasuredCartesianPose()
            if (not capture_rack["valid"] or capture_rack["status"] != "ok_multi_tag"
                    or len(capture_rack["contributing_ids"]) < 2):
                print("Capture rejected: multi-tag rack pose lost. Remain at rim and retry S.", flush=True)
                continue
            first, last = np.asarray(transform_from_pose(before)), np.asarray(transform_from_pose(after))
            position_spread = float(np.linalg.norm(first[:3, 3] - last[:3, 3]))
            angle_spread = np.degrees(np.arccos(np.clip((np.trace(first[:3, :3].T @ last[:3, :3]) - 1) / 2, -1, 1)))
            if position_spread > .0005 or angle_spread > .2:
                print("Capture rejected: robot moved during camera capture. Wait and retry S.", flush=True)
                continue
            rack_base = checked_rack(base_from_camera @ np.asarray(capture_rack["T_camera_from_object"], float))
            pose = {"x_m": after.x, "y_m": after.y, "z_m": after.z,
                    "theta_x_deg": after.theta_x, "theta_y_deg": after.theta_y, "theta_z_deg": after.theta_z}
            teach = teach_from_rim(rack_base, points[selected - 1], pose)
            teach.update(created_utc=utc_now(), opening_index=selected, side_intrinsics=str(args.calibration),
                         side_extrinsics=str(args.physical_calibration), camera_profile=profile,
                         contributing_tag_ids=capture_rack["contributing_ids"],
                         reprojection_rmse_px=capture_rack["reprojection_rmse_px"],
                         timestamp=capture_stamp, robot_position_spread_mm=position_spread * 1000,
                         robot_angle_spread_deg=float(angle_spread))
            output.mkdir(parents=True, exist_ok=False)
            if not cv2.imwrite(str(output / "rim_side_raw.png"), capture_frame):
                raise ValueError("Could not save rim photo")
            write_json(output / "rack_work_candidate.json", teach)
            write_json(output / "proposed_targets.json", targets_from_teach(teach, rack_base, points[selected - 1]))
            print(f"SAVED: {output / 'rack_work_candidate.json'}", flush=True)
            print("Paired rim teach complete. Withdraw using the jog terminal; no motion was sent here.", flush=True)
            break
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()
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
