"""Supervised lift/transit/lower to rack-relative WORK, with fresh side vision.

Default previews the route. --execute and typed WORK send one finite action per
stage, at 5 mm/s, then wait for settling. No scan, insertion or pipette command.
Multi-tag poses are preferred. One unambiguous tag can track relative to its
paired appearance in the checked multi-tag preview; WORK stays at that anchor.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.hardware_work import (average_rack, checked_rack, check_rack_unchanged, orientation_error_deg,
                                       pose_xyz, targets_from_teach, translated_command, work_route)
from pipette_sim.labware_pose import estimate_labware, estimate_from_detections, load_calibration
from pipette_sim.physical_camera import PhysicalCamera, validate_session_match, write_json, utc_now
from pipette_sim.physical_print import load_physical_object_frames
from scripts.center_wrist_target import CameraFeed
from scripts.check_finite_z_move import execute_action_once, read_pair
from scripts.kinova_feedback_z import settled_pose


def single_tag_references(image_path, intrinsics, geometry, base_from_camera, reference):
    """Anchor each tag-only solution to the same checked multi-tag image.

    Individual tag mounts/planar fits can disagree with the joint rack fit.
    These references permit relative tracking; they are not new metric poses.
    """
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError("Saved preview image unavailable for anchored single-tag tracking")
    prediction = estimate_labware(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), intrinsics, geometry)
    rack = prediction["objects"]["rack"]
    if not rack["valid"] or rack["status"] != "ok_multi_tag" or len(rack["contributing_ids"]) < 2:
        raise ValueError("Saved preview must contain a valid multi-tag reference")
    check_rack_unchanged(reference, base_from_camera @ np.asarray(rack["T_camera_from_object"], float))
    detections = prediction["pixel_detection"]["detections"]
    anchors = {}
    for identifier in rack["contributing_ids"]:
        single = estimate_from_detections([d for d in detections if d["id"] == identifier],
                                          intrinsics, geometry)["objects"]["rack"]
        if usable_single_tag(single):
            anchors[identifier] = base_from_camera @ np.asarray(single["T_camera_from_object"], float)
    return anchors


def usable_single_tag(rack):
    return (rack["valid"] and rack["status"] == "ok_single_tag"
            and len(rack["contributing_ids"]) == 1
            and rack["reprojection_rmse_px"] <= 1.5
            and "below_4px_cell_validation_threshold" not in rack.get("flags", []))


class RackWatch:
    def __init__(self, feed, intrinsics, base_from_camera, reference, single_references=None, window=1, anchor=None):
        # window > 1: the monitored pose is the median of the last `window`
        # raw observations, so one noisy frame cannot trigger (or hide) a change.
        # reference=None: track without a change check until a reference is set.
        self.window = window
        self.recent = []
        self.history = []
        self.feed, self.intrinsics = feed, intrinsics
        self.base_from_camera, self.reference = base_from_camera, reference
        self.anchor_rack = np.asarray(reference if anchor is None else anchor, float).copy()
        self.single_references = single_references or {}
        self.geometry = load_physical_object_frames()
        self.last_frame = None
        self.last_valid = 0.
        self.pose = None
        self.frame = None
        self.started = time.monotonic()
        self.last_check = 0.
        self.last_reason = "waiting for camera frames"
        self.diagnostics = {}
        self.mode = None

    def check(self, force=False):
        now = time.monotonic()
        if not force and now-self.last_check < .2:
            return False
        self.last_check = now
        sample = self.feed.read()
        if sample is not None:
            frame, stamp = sample
            if stamp["frame_number"] != self.last_frame:
                self.last_frame = stamp["frame_number"]
                self.frame = frame
                if list(frame.shape[1::-1]) != self.intrinsics["image_size_px"]:
                    raise ValueError("Side-camera resolution changed")
                rack = estimate_labware(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self.intrinsics, self.geometry)["objects"]["rack"]
                pose, mode = None, None
                self.diagnostics = dict(status=rack["status"], contributing_ids=rack["contributing_ids"],
                                        reprojection_rmse_px=rack["reprojection_rmse_px"],
                                        rejected_tags=rack.get("rejected_tags", {}), flags=rack.get("flags", []))
                self.last_reason = f"status={rack['status']}, IDs={rack['contributing_ids']}"
                if (rack["valid"] and rack["status"] == "ok_multi_tag"
                        and len(rack["contributing_ids"]) >= 2 and rack["reprojection_rmse_px"] <= 3.):
                    pose = checked_rack(self.base_from_camera @ np.asarray(rack["T_camera_from_object"], float))
                    mode = "multi_tag"
                elif usable_single_tag(rack):
                    identifier = rack["contributing_ids"][0]
                    if identifier in self.single_references:
                        raw = self.base_from_camera @ np.asarray(rack["T_camera_from_object"], float)
                        # T_current_single = T_current_rack @ fixed_tag_error.
                        # The paired reference cancels that fixed error.
                        pose = checked_rack(raw @ np.linalg.inv(self.single_references[identifier]) @ self.anchor_rack)
                        mode = f"anchored_single_tag_{identifier}"
                    else:
                        self.last_reason += "; tag has no usable reference in the saved preview"
                if pose is not None:
                    self.history.append({"pose": pose, "mode": mode, "frame_number": stamp["frame_number"]})
                    del self.history[:-200]
                    if self.window > 1:
                        self.recent = (self.recent+[pose])[-self.window:]
                        pose = average_rack(self.recent, median=True)
                    if self.reference is not None and (self.window == 1 or len(self.recent) >= 3):
                        check_rack_unchanged(self.reference, pose)
                    self.diagnostics["tracking_mode"] = mode
                    if mode != self.mode:
                        print(f"Rack tracking: {mode}", flush=True)
                        self.mode = mode
                    self.pose, self.frame, self.last_valid = pose, frame, now
                    return True
        grace = 5. if self.pose is None else 1.
        if now-max(self.last_valid, self.started) > grace:
            raise ValueError(f"No usable fresh rack observation for over {grace:g} seconds; {self.last_reason}")
        return False

    def require_fresh(self):
        deadline = time.monotonic()+(5. if self.pose is None else 2.)
        while time.monotonic() < deadline:
            if self.check(force=True):
                return self.pose
            time.sleep(.03)
        raise ValueError(f"Could not obtain a new usable rack frame; {self.last_reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True, help="the WORK preview you visually checked")
    parser.add_argument("--source", type=int, default=3)
    parser.add_argument("--backend", choices=("dshow", "msmf", "v4l2", "auto"), default="dshow")
    parser.add_argument("--physical-calibration", type=Path, default=ROOT / "config/physical_calibration.json")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    preview = json.loads(args.preview.read_text(encoding="utf-8"))
    teach_path = Path(preview["teach"])
    if hashlib.sha256(teach_path.read_bytes()).hexdigest() != preview["teach_sha256"]:
        parser.error("Teach changed since preview; save a new preview")
    teach = json.loads(teach_path.read_text(encoding="utf-8"))
    mount = json.loads(args.physical_calibration.read_text(encoding="utf-8"))["transforms"]["T_base_from_side_camera"]
    if (mount["status"] != "calibrated" or mount["matrix"] is None
            or mount["provenance"] != preview["side_extrinsics_provenance"]
            or mount["provenance"] != teach["side_extrinsics_provenance"]):
        parser.error("Registration changed; recompute the teach and save a new preview")
    intrinsics = load_calibration(teach["side_intrinsics"])
    profile = teach["camera_profile"]
    validate_session_match(intrinsics, profile)
    reference_rack = checked_rack(preview["T_base_from_rack"])
    base_from_camera = np.asarray(mount["matrix"], float)
    anchors = single_tag_references(args.preview.parent / "side_raw.png", intrinsics,
                                    load_physical_object_frames(), base_from_camera, reference_rack)
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Base_pb2, Session_pb2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    output = ROOT / "outputs" / ("physical_work_move_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="opened", created_utc=utc_now(), preview=str(args.preview),
                  teach=str(teach_path), motion_command_sent=False, stages=[], samples=[],
                  backend="single_finite_action_per_stage", clearance_review="operator visual review; no collision model",
                  single_tag_reference_poses={str(k): v.tolist() for k, v in anchors.items()})
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print(f"Kortex: {error}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    session_open, camera, feed, base, watch = False, None, None, None, None

    def save():
        if watch is not None:
            report["last_rack_observation"] = watch.diagnostics
        write_json(output / "report.json", report)

    try:
        print(f"Log: {output / 'report.json'}", flush=True)
        camera = PhysicalCamera(args.source, profile, backend=args.backend)
        validate_session_match(intrinsics, profile, camera.metadata())
        feed = CameraFeed(camera)
        watch = RackWatch(feed, intrinsics, base_from_camera, reference_rack, anchors)
        print("Checking fresh rack observations against your preview...", flush=True)
        for _ in range(5):
            watch.require_fresh()
        # A single tag confirms the checked location. It does not replace the
        # checked joint pose as the source of the initial WORK coordinates.
        rack = watch.pose if watch.mode == "multi_tag" else reference_rack
        if watch.mode != "multi_tag":
            print("Using checked multi-tag preview for WORK; anchored single tag confirms rack stayed in place.", flush=True)
        targets = targets_from_teach(teach, rack, teach["taught_opening_rack_xyz_m"])
        work = targets["work_tool_base_xyz_m"]
        # Freeze this observed target for all stages. Do not chase tag noise.
        watch.reference = rack
        report.update(T_base_from_rack=rack.tolist(), targets=targets,
                      anchored_single_tag_ids=sorted(anchors), initial_tracking_mode=watch.mode)
        if not cv2.imwrite(str(output / "initial_side_raw.png"), watch.frame):
            raise ValueError("Could not save starting rack image")
        transport.connect(args.ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = args.username, password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 600_000, 2_000
        sessions.CreateSession(info)
        session_open = True
        base, cyclic = BaseClient(router), BaseCyclicClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected six-axis robot")
        if base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError("Expected existing SINGLE_LEVEL_SERVOING; no mode change made")

        def stable(phase, orientation_reference=None):
            def guard(pose):
                watch.check()
                if orientation_reference and orientation_error_deg(pose, orientation_reference) > 1.:
                    raise ValueError("Tool orientation drifted over 1 degree")
            return settled_pose(lambda: read_pair(cyclic)[1], guard, timeout_s=15.,
                                on_sample=lambda elapsed, pose: report["samples"].append(
                                    dict(phase=phase, elapsed_s=elapsed, pose=pose)))

        print("Waiting for stable robot pose...", flush=True)
        measured_anchor = stable("before")
        commanded_anchor, current = read_pair(cyclic)
        if np.linalg.norm(pose_xyz(current)-pose_xyz(measured_anchor)) > .0002:
            raise ValueError("Robot changed after settling")
        report.update(measured_start=measured_anchor, commanded_start=commanded_anchor,
                      orientation_error_from_teach_deg=orientation_error_deg(measured_anchor, teach["tool_orientation_kortex_deg"]))
        save()
        route = work_route(measured_anchor, work, teach["tool_orientation_kortex_deg"])
        for stage in route:
            stage["commanded_target"] = translated_command(commanded_anchor, measured_anchor, stage["expected_measured_xyz_m"])
        report.update(measured_start=measured_anchor, commanded_start=commanded_anchor, route=route)
        print(json.dumps({"measured_start": measured_anchor, "route": route}, indent=2), flush=True)
        print("The route lifts 20 mm above the higher of current height and WORK, crosses, then lowers to WORK.", flush=True)
        print("Keep the rack fixed. Review clearance for the whole tool/camera assembly. Ctrl+C stops motion.", flush=True)
        save()
        if not args.execute:
            report["status"] = "preview_only"
            print("Preview only: no motion sent.")
            return 0
        if input("Confirm lift, transit and lowering paths are clear; type WORK: ").strip().upper() != "WORK":
            report["status"] = "cancelled"
            return 0
        watch.require_fresh()
        current_commanded, current = read_pair(cyclic)
        for first, last in ((commanded_anchor, current_commanded), (measured_anchor, current)):
            if np.linalg.norm(pose_xyz(first)-pose_xyz(last)) > .0003 or orientation_error_deg(first, last) > .2:
                raise ValueError("Robot moved while awaiting confirmation; restart the command")

        expected_command = commanded_anchor
        for stage in route:
            watch.require_fresh()
            cmd, current = read_pair(cyclic)
            if (np.linalg.norm(pose_xyz(cmd)-pose_xyz(expected_command)) > .0005
                    or orientation_error_deg(cmd, expected_command) > .3):
                raise ValueError("Commanded pose changed outside this trial")
            desired = np.asarray(stage["expected_measured_xyz_m"], float)
            record = dict(stage, measured_before=current)
            report["stages"].append(record)
            if np.linalg.norm(pose_xyz(current)-desired) <= .00075:
                record["status"] = "already_within_tolerance"
                continue
            print(f"{stage['phase']}: one finite move, then settling...", flush=True)
            record["status"] = "moving"
            report["motion_command_sent"] = True
            save()
            def monitor():
                watch.check()
                if orientation_error_deg(read_pair(cyclic)[1], measured_anchor) > 1.:
                    raise ValueError("Tool orientation changed during motion")
            distance = np.linalg.norm(desired-pose_xyz(current))
            execute_action_once(base, stage["commanded_target"], timeout_s=max(30., distance/.005+15.), monitor=monitor)
            after = stable(stage["phase"], measured_anchor)
            error = pose_xyz(after)-desired
            record.update(measured_after=after, endpoint_error_xyz_mm=(error*1000).tolist(), status="settled")
            save()
            if np.linalg.norm(error[:2]) > .001 or abs(error[2]) > .00075:
                raise ValueError("Settled endpoint outside 1 mm XY / 0.75 mm Z tolerance; no corrective move sent")
            expected_command = stage["commanded_target"]
            print(f"Settled error XYZ (mm): {np.round(error*1000, 3).tolist()}", flush=True)
        watch.require_fresh()
        report.update(status="reached_work_supervised_trial", final_measured_pose=read_pair(cyclic)[1],
                      insertion_commanded=False, scan_commanded=False)
        print("Reached proposed WORK. Check actual tip clearance from the side; no scan or insertion was sent.", flush=True)
        return 0
    except (KeyboardInterrupt, EOFError):
        report["status"] = "operator_stopped"
        return 1
    except Exception as exc:
        report.update(status="failed", reason=str(exc))
        print(f"WORK move stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if report["motion_command_sent"] and report["status"] != "reached_work_supervised_trial" and base is not None:
            try:
                base.Stop()
            except Exception as exc:
                print(f"Stop RPC failed: {exc}; use physical stop.", file=sys.stderr)
        save()
        if watch is not None and watch.frame is not None:
            cv2.imwrite(str(output / "last_side_raw.png"), watch.frame)
        if feed is not None:
            feed.close()
        elif camera is not None:
            camera.close()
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
