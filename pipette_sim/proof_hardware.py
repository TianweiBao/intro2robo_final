"""Physical observations and native finite-action execution for one proof run.

Tool orientation is prepared automatically at a reviewed clearance pose. Wrist
feedback selects/centers the requested color; the final tip position uses the
side-camera rack geometry plus the paired fixed-orientation rim teach.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from .autonomy import associate_opening
from .hardware_work import (POSE_KEYS, average_rack, checked_rack, check_rack_unchanged, orientation_error_deg,
                            pose_xyz, opening_position, targets_from_teach, translated_command)
from .physical_camera import PhysicalCamera, load_profile, validate_session_match, write_json
from .physical_print import load_physical_object_frames
from .labware_pose import load_calibration, project
from .hsv_calibration import validate_hsv_profile
from .vision_config import load_vision_config
from .serial_pipette import DryPipette, LegacyCyclePipette, SerialPipette
from scripts.center_wrist_target import CameraFeed, target_candidates, correction_xy, check_feedback
from scripts.move_to_physical_work import RackWatch, single_tag_references
from scripts.check_finite_z_move import read_pair, execute_action_once
from scripts.kinova_feedback_z import settled_pose
from scripts.kinova_pose_bridge import rotation_xyz_extrinsic

ROOT = Path(__file__).resolve().parent.parent


def preparation_route(current, taught, rack, settings):
    angle = orientation_error_deg(current, taught)
    if angle > settings["max_preparation_rotation_deg"]:
        raise ValueError(f"Preparation rotation {angle:.1f} deg exceeds this local proof's configured bound")
    ready = np.asarray(settings["preparation_tool_xyz_m"], float).copy()
    ready[2] = max(ready[2], rack[2, 3]+.005+settings["preparation_envelope_radius_m"]+settings["preparation_clearance_m"])
    high = max(current["z_m"], ready[2])
    points = [[current["x_m"], current["y_m"], high], [ready[0], ready[1], high], ready.tolist()]
    lo, hi = np.asarray(settings["workspace_min_tool_xyz_m"]), np.asarray(settings["workspace_max_tool_xyz_m"])
    if any(np.any(np.asarray(p) < lo) or np.any(np.asarray(p) > hi) for p in points):
        raise ValueError("Preparation route is outside the configured tool workspace")
    return {"translation_vertices_m": points, "orientation_target": taught, "rotation_deg": angle,
            "clearance_basis": "declared tool envelope and operator review, not complete physical collision CAD"}


def nearest_euler(target, reference):
    """Same orientation, with each Euler angle expressed within 180 deg of the
    reference reading (e.g. -179.6 -> 180.4 when the robot reads 178.7), so a
    controller interpolating raw angles never takes the 358-degree way round."""
    return {k: reference[k]+((target[k]-reference[k]+180.) % 360.)-180.
            for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg")}


# Gen3 Lite joint limits (deg), as in models/scene.xml.
JOINT_LIMITS_DEG = (153.6, 149.5, 149.5, 149.0, 145.0, 149.0)


def check_start_joints(joints_deg, *, limit_margin_deg=5., min_wrist_bend_deg=20.):
    """Refuse a start pose the Kortex planner is likely to reject or crawl through."""
    problems = []
    for index, (value, limit) in enumerate(zip(joints_deg, JOINT_LIMITS_DEG), 1):
        if abs(value) > limit-limit_margin_deg:
            problems.append(f"J{index} = {value:.1f} deg is within {limit_margin_deg:g} deg of its +/-{limit} limit")
    if abs(joints_deg[4]) < min_wrist_bend_deg:
        problems.append(f"J5 = {joints_deg[4]:.1f} deg is near the wrist singularity (keep |J5| >= {min_wrist_bend_deg:g})")
    if problems:
        raise ValueError("Unsuitable start pose: " + "; ".join(problems) +
                         ". Move the arm (e.g. joints ~[14, 6, 135, -85, 50, -92]) and restart.")


class HardwareProofBackend:
    def __init__(self, settings, output, *, side_source=None, wrist_source=None, show=True):
        self.settings, self.output, self.show = settings, Path(output), show
        self.side_source = settings["side_source"] if side_source is None else side_source
        self.wrist_source = settings["wrist_source"] if wrist_source is None else wrist_source
        self.teach = self._json(settings["teach"])
        self.preview_path = ROOT / settings["checked_preview"]
        self.preview = self._json(settings["checked_preview"])
        if hashlib.sha256((ROOT/settings["teach"]).read_bytes()).hexdigest() != self.preview["teach_sha256"]:
            raise ValueError("Rim teach changed since checked preview")
        mount = self._json(settings["physical_calibration"])["transforms"]["T_base_from_side_camera"]
        if (mount["status"] != "calibrated" or mount["provenance"] != self.preview["side_extrinsics_provenance"]
                or mount["provenance"] != self.teach["side_extrinsics_provenance"]):
            raise ValueError("Camera/base registration differs from checked teach/preview")
        self.base_from_camera = np.asarray(mount["matrix"], float)
        self.intrinsics = load_calibration(self.teach["side_intrinsics"])
        self.side_profile = self.teach["camera_profile"]
        self.wrist_profile = load_profile(ROOT / settings["wrist_profile"])
        self.vision = load_vision_config(ROOT / settings["hsv"])
        self.local = self._json(settings["local_xy"])
        hint = self._json(settings["offset_hint"])
        if self.local["camera_profile"] != self.wrist_profile or hint["camera_profile"] != self.wrist_profile:
            raise ValueError("Wrist camera/profile differs from local map or offset hint")
        if self.local["hsv_config_id"] != self.vision.identifier or hint["hsv_config_id"] != self.vision.identifier:
            raise ValueError("Wrist HSV and map must use the same frozen settings")
        self.matrix = np.asarray(self.local["pixel_to_base_xy_m_per_px"], float)
        self.offset_hint = np.asarray(hint["centered_observation_to_tip_aligned_base_xy_m"], float)
        self.reference_px = np.asarray(self.wrist_profile["image_size_px"], float)/2
        self.reference_rack = checked_rack(self.preview["T_base_from_rack"])
        self.anchors = single_tag_references(self.preview_path.parent / "side_raw.png", self.intrinsics,
                                            load_physical_object_frames(), self.base_from_camera, self.reference_rack)
        openings = self._json("config/rack_opening_frames.json")["transforms"]
        self.openings = [np.asarray(openings[f"T_rack_from_tube_{i}"]["matrix"])[:3, 3] for i in range(1, 5)]
        self.orientation = self.teach["tool_orientation_kortex_deg"]
        self.actions, self.observations = [], []
        self.side_feed = self.wrist_feed = self.watch = self.base = None
        self.transport = self.sessions = self.cyclic = None
        self.session_open = self.motion_sent = False
        self.model_python = None
        self.motor = DryPipette(wait=self.wait)
        self.dwell_s = settings["liquid_dwell_s"]
        self.banner = "PROOF: read-only preflight"
        self.color = "red"
        self.selected = None
        self._last_display = 0.

    @staticmethod
    def _json(path):
        return json.loads((ROOT/path).read_text(encoding="utf-8"))

    def connect(self, ip="192.168.1.10", username="admin"):
        from kortex_api import RouterClient, SessionManager, TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.messages import Base_pb2, Session_pb2
        password = os.environ.get("KINOVA_PASSWORD")
        if password is None:
            password = getpass.getpass(f"Password for {username}@{ip}: ")
        self.transport = TCPTransport.TCPTransport()
        router = RouterClient.RouterClient(self.transport, lambda error: print(f"Kortex: {error}", file=sys.stderr))
        self.sessions = SessionManager.SessionManager(router)
        self.transport.connect(ip, 10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = username, password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 600_000, 2_000
        self.sessions.CreateSession(info)
        self.session_open = True
        self.base, self.cyclic = BaseClient(router), BaseCyclicClient(router)
        if self.base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected Gen3 Lite six-axis robot")
        if self.base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError("Robot must already be in SINGLE_LEVEL_SERVOING")
        side = PhysicalCamera(self.side_source, self.side_profile, backend="dshow")
        self.side_feed = CameraFeed(side)
        validate_session_match(self.intrinsics, self.side_profile, side.metadata())
        wrist = PhysicalCamera(self.wrist_source, self.wrist_profile, backend="dshow")
        self.wrist_feed = CameraFeed(wrist)
        validate_hsv_profile(self.vision, self.wrist_profile, wrist.metadata())
        # No change check until locate() sets the live, averaged rack as reference.
        self.watch = RackWatch(self.side_feed, self.intrinsics, self.base_from_camera, None, self.anchors,
                               window=self.settings.get("rack_monitor_window_frames", 7),
                               anchor=self.reference_rack)
        if self.show:
            for name in ("Proof - side", "Proof - wrist"):
                cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(name, 960, 540)

    def joints_deg(self):
        joints = self.base.GetMeasuredJointAngles().joint_angles
        values = {j.joint_identifier: ((j.value+180.) % 360.)-180. for j in joints}
        if sorted(values) != list(range(6)):
            raise ValueError("Unexpected native joint identifiers")
        return [values[i] for i in range(6)]

    def model_check(self, model_python):
        self.model_python = model_python
        telemetry = {"joint_angles_rad_signed": [math.radians(v) for v in self.joints_deg()], "tool_pose": self.pose()}
        path = self.output / "model_input_telemetry.json"
        write_json(path, telemetry)
        result = subprocess.run([str(model_python), str(ROOT / "scripts/check_physical_robot_model.py"), str(path)],
                                capture_output=True, text=True, timeout=30.)
        if result.returncode not in (0, 1) or not result.stdout.strip():
            raise RuntimeError(f"Model checker could not run: {result.stderr[-1000:]}")
        check = json.loads(result.stdout)
        write_json(self.output / "robot_model_check.json", check)
        if check["status"] != "passed":
            raise ValueError(f"Robot/model FK disagreement: {check}")
        return check

    def pose(self):
        return read_pair(self.cyclic)[1]

    def pump(self):
        if self.watch is not None:
            self.watch.check()
        if not self.show:
            return
        now = time.monotonic()
        if now-self._last_display >= .2:
            self._last_display = now
            for name, feed in (("Proof - side", self.side_feed), ("Proof - wrist", self.wrist_feed)):
                sample = feed.read() if feed else None
                if sample is None:
                    continue
                frame, _ = sample
                if name.endswith("wrist"):
                    cv2.drawMarker(frame, tuple(self.reference_px.astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 24, 2)
                    for observation in self.vision.observe(frame, camera="wrist", timestamp_s=now):
                        if observation.color == self.color:
                            x, y, w, h = observation.bbox_px
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 255), 2)
                cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, 45), (0, 0, 0), -1)
                cv2.putText(frame, self.banner+" | Q stops", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
                cv2.imshow(name, frame)
            if any(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1 for name in ("Proof - side", "Proof - wrist")):
                raise KeyboardInterrupt
        if (cv2.waitKey(1) & 0xff) in (ord("q"), ord("Q"), 27):
            raise KeyboardInterrupt

    def wait(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            self.pump()
            time.sleep(min(.05, max(0., end-time.monotonic())))

    def stable(self):
        return settled_pose(self.pose, lambda pose: self.pump(), timeout_s=15.)

    def locate(self):
        self.banner = "LOCATE rack (live)"
        needed = self.settings.get("rack_locate_frames", 15)
        self.watch.history.clear()
        deadline = time.monotonic()+15.
        while sum(h["mode"] == "multi_tag" for h in self.watch.history) < needed:
            if time.monotonic() > deadline:
                raise ValueError(f"Fewer than {needed} multi-tag rack frames in 15 s; {self.watch.last_reason}")
            self.watch.require_fresh()
            self.pump()
        samples = [h["pose"] for h in self.watch.history if h["mode"] == "multi_tag"]
        self.rack = average_rack(samples)
        spread = [float(np.linalg.norm(p[:3, 3]-self.rack[:3, 3])) for p in samples]
        # Optional gross check against the reviewed preview. Set preview_max_shift_m
        # to null to allow arbitrary rack placements inside the reachable workspace.
        limit = self.settings.get("preview_max_shift_m", .015)
        if limit is None:
            shift, angle = check_rack_unchanged(self.reference_rack, self.rack, max_shift_m=np.inf,
                                                max_angle_deg=np.inf)
        else:
            shift, angle = check_rack_unchanged(self.reference_rack, self.rack, max_shift_m=limit,
                max_angle_deg=self.settings.get("preview_max_angle_deg", 5.),
                advice="take a fresh preview with scripts/preview_physical_work.py")
        self.located = {"frames": len(samples), "T_base_from_rack": self.rack.tolist(),
                        "frame_spread_mm_median": float(np.median(spread))*1000,
                        "frame_spread_mm_max": float(np.max(spread))*1000,
                        "difference_from_preview_mm": shift*1000, "difference_from_preview_deg": angle}
        print(f"Rack located from {len(samples)} live frames: {shift*1000:.1f} mm / {angle:.2f} deg from preview, "
              f"frame spread median {np.median(spread)*1000:.1f} mm", flush=True)
        write_json(self.output / "located_rack.json", self.located)
        self.watch.recent.clear()
        self.watch.reference = self.rack
        self.set_rack_geometry()
        cv2.imwrite(str(self.output / "located_side.png"), self.watch.frame)

    def set_rack_geometry(self):
        """Work point and per-slot rim targets from self.rack; reject unreachable placements."""
        self.targets = targets_from_teach(self.teach, self.rack, self.teach["taught_opening_rack_xyz_m"])
        self.work = np.asarray(self.targets["work_tool_base_xyz_m"])
        offset = np.asarray(self.teach["tool_minus_opening_at_rim_base_xyz_m"])
        self.slot_rims = [opening_position(self.rack, p)+offset for p in self.openings]
        # Every slot's hover and insertion target must be reachable before any motion.
        clearance, depth = self.teach["work_clearance_above_rim_m"], self.settings["insertion_depth_m"]
        for index, rim in enumerate(self.slot_rims, 1):
            for label, point in (("hover", rim+[0, 0, clearance]), ("insertion", rim-[0, 0, depth])):
                try:
                    self._check_xyz(point)
                except ValueError:
                    raise ValueError(f"Rack placement not reachable: slot {index} {label} target "
                                     f"{np.round(point, 3).tolist()} is outside the proof workspace") from None
        self._check_xyz(self.work)

    def _check_xyz(self, xyz):
        xyz = np.asarray(xyz, float)
        if (xyz.shape != (3,) or not np.isfinite(xyz).all()
                or np.any(xyz < self.settings["workspace_min_tool_xyz_m"])
                or np.any(xyz > self.settings["workspace_max_tool_xyz_m"])):
            raise ValueError(f"Tool target outside configured proof workspace: {xyz}")
        return xyz

    def move_xyz(self, xyz, name, *, hold_orientation=True, precise=False, fast=False):
        """Segmented finite moves. Transit moves accept a loose settled error
        (the next move starts from the measured pose). Precise moves require the
        tight tolerance and may send a few small corrections to the same target."""
        cfg = self.settings
        tight = (cfg["endpoint_xy_tolerance_m"], cfg["endpoint_z_tolerance_m"])
        loose = (cfg.get("transit_xy_tolerance_m", .010), cfg.get("transit_z_tolerance_m", .006))
        corrections = cfg.get("max_endpoint_corrections", 2) if precise else 0
        correctable = cfg.get("max_correctable_error_m", .010)
        # fast: only for transit well above the rack; near the rack stay at 5 mm/s.
        speed = cfg.get("transit_speed_m_s", .005) if fast and not precise else .005
        desired = self._check_xyz(xyz)
        initial = self.stable()
        if hold_orientation and orientation_error_deg(initial, self.orientation) > cfg["orientation_tolerance_deg"]:
            raise ValueError("Tool left the prepared orientation")
        start = pose_xyz(initial)
        count = max(1, math.ceil(np.linalg.norm(desired-start)/cfg["max_translation_segment_m"]))
        for i in range(1, count+1):
            endpoint = start+(desired-start)*i/count
            final = i == count
            xy_tol, z_tol = tight if precise and final else loose
            for attempt in range(corrections+1 if final else 1):
                actual = self.stable()
                error = pose_xyz(actual)-endpoint
                if attempt and np.linalg.norm(error[:2]) <= xy_tol and abs(error[2]) <= z_tol:
                    break
                if np.linalg.norm(error) < .0005:
                    break
                commanded, fresh = read_pair(self.cyclic)
                if np.linalg.norm(pose_xyz(fresh)-pose_xyz(actual)) > .0003:
                    raise ValueError("Robot changed after settling")
                target = translated_command(commanded, actual, endpoint)
                action = {"name": name, "segment": i, "attempt": attempt, "precise": precise and final,
                          "expected_xyz_m": endpoint.tolist(), "commanded_target": target,
                          "speed_m_s": speed, "status": "moving"}
                self.actions.append(action)
                write_json(self.output / "actions.json", self.actions)
                self.banner = f"{name} {i}/{count}" + (f" correction {attempt}" if attempt else "")
                self.motion_sent = True
                distance = float(np.linalg.norm(endpoint-pose_xyz(actual)))
                execute_action_once(self.base, target, timeout_s=max(30., 2.*distance/speed+15.),
                                    monitor=self.pump, translation_speed_m_s=speed)
                after = self.stable()
                error = pose_xyz(after)-endpoint
                action.update(status="settled", measured_after=after, endpoint_error_xyz_mm=(error*1000).tolist())
                write_json(self.output / "actions.json", self.actions)
                if hold_orientation and orientation_error_deg(after, self.orientation) > cfg["orientation_tolerance_deg"]:
                    raise ValueError("Settled tool orientation differs from the prepared orientation")
                if np.linalg.norm(error[:2]) <= xy_tol and abs(error[2]) <= z_tol:
                    break
                if attempt == corrections or np.linalg.norm(error) > correctable:
                    raise ValueError(f"{name}: settled endpoint error {np.round(error*1000, 2).tolist()} mm "
                                     f"exceeds {xy_tol*1000:.1f}/{z_tol*1000:.1f} mm after {attempt} correction(s)")

    def task_route(self):
        """Tool waypoints of the whole task (same geometry search_align/insert use)."""
        work = np.asarray(self.work, float)
        above = work.copy()
        above[2] = self.settings.get("start_height_m", .43)
        route = [above, work]
        for offset in self._json("config/color_alignment.json")["scan_offsets_rack_xy_m"]:
            xyz = work.copy()
            xyz[:2] -= self.offset_hint
            xyz += self.rack[:3, :2] @ np.asarray(offset)
            xyz[2] = work[2]
            route.append(xyz)
        clearance, depth = self.teach["work_clearance_above_rim_m"], self.settings["insertion_depth_m"]
        for rim in self.slot_rims:
            centered = rim.copy()
            centered[:2] -= self.offset_hint
            centered[2] = work[2]
            route += [centered, [rim[0], rim[1], work[2]], rim+[0, 0, clearance], rim-[0, 0, depth],
                      rim+[0, 0, clearance], work]
        return [np.asarray(p, float).tolist() for p in route]

    def plan_start_move(self):
        """Model-planned start: the configuration above the rack at the task
        orientation from which every Cartesian move of the task stays inside joint
        limits, reached by a clearance-checked joint-space move."""
        current = self.joints_deg()
        rotation = np.asarray(rotation_xyz_extrinsic(*(self.orientation[k] for k in
                                                       ("theta_x_deg", "theta_y_deg", "theta_z_deg"))))
        tip = rotation.T @ -np.asarray(self.teach["tool_minus_opening_at_rim_base_xyz_m"], float)
        request = {"start_deg": current, "T_base_from_rack": self.rack.tolist(), "tip_in_tool_m": tip.tolist(),
                   "route_tool_xyz_m": self.task_route(),
                   "orientation_deg": [self.orientation[k] for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg")],
                   "seeds_deg": [current]+[list(q) for q in self.settings["arm_configuration_seeds_deg"]],
                   "min_joint_margin_deg": self.settings.get("route_min_joint_margin_deg", 3.),
                   "rack_top_margin_m": self.settings.get("start_move_rack_margin_m", .04),
                   "footprint_radius_m": self.settings.get("start_move_footprint_radius_m", .09)}
        path = self.output / "start_move_request.json"
        write_json(path, request)
        result = subprocess.run([str(self.model_python), str(ROOT / "scripts/check_start_move.py"), str(path)],
                                capture_output=True, text=True, timeout=180.)
        if result.returncode not in (0, 1) or not result.stdout.strip():
            raise RuntimeError(f"Start-move checker could not run: {result.stderr[-1000:]}")
        plan = json.loads(result.stdout)
        plan["start_deg"] = current
        write_json(self.output / "start_move_plan.json", plan)
        if plan["status"] == "unreachable":
            margin = plan.get("route_margin_deg")
            raise ValueError("Rack placement leaves the task route outside the arm's joint limits "
                             f"(worst {'n/a' if margin is None else f'{margin:.0f} deg'}, {plan.get('route_limit')}). "
                             f"Rack center is at ({self.rack[0, 3]:.3f}, {self.rack[1, 3]:.3f}) m; with the taught "
                             "tool angle place it near x 0.44-0.48 m, y -0.08 to -0.12 m and restart")
        if plan["status"] != "clear":
            raise ValueError("No joint move to the start pose keeps the pipette clear of the rack "
                             f"(worst {plan['worst']['clearance_m']*1000:.0f} mm); move the arm up/away and restart")
        if max(abs(((c-g+180.) % 360.)-180.) for c, g in zip(current, plan["goal_deg"])) <= 2.:
            plan["stages_deg"] = []
        return plan

    def move_to_start(self):
        from kortex_api.autogen.messages import Base_pb2
        plan = self.plan_start_move()
        if not plan["stages_deg"]:
            return
        speed = self.settings.get("start_move_joint_speed_deg_s", 10.)
        # A web-app pause or interrupted action leaves Kortex "in progress" and it
        # refuses new actions (ROBOT_MOVEMENT_IN_PROGRESS). Clear it first.
        self.base.Stop()
        self.wait(1.)
        for index, stage in enumerate(plan["stages_deg"], 1):
            current = self.joints_deg()
            delta = max(abs(((g-c+180.) % 360.)-180.) for c, g in zip(current, stage))
            duration = max(3., delta/speed)
            def joint_action(kind, value):
                action = Base_pb2.Action()
                action.name = f"Proof start pose stage {index}"
                reach = action.reach_joint_angles
                for joint, angle_deg in enumerate(stage):
                    angle = reach.joint_angles.joint_angles.add()
                    angle.joint_identifier, angle.value = joint, angle_deg % 360.
                reach.constraint.type = kind
                reach.constraint.value = value
                return action
            record = {"name": f"START joint move {index}/{len(plan['stages_deg'])}", "joints_goal_deg": stage,
                      "joints_before_deg": current, "duration_s": duration, "status": "moving"}
            self.actions.append(record)
            write_json(self.output / "actions.json", self.actions)
            self.banner = record["name"]
            self.motion_sent = True
            kind, value = Base_pb2.JOINT_CONSTRAINT_DURATION, duration
            for attempt in range(3):
                try:
                    execute_action_once(self.base, None, timeout_s=2*duration+15., monitor=self.pump,
                                        action=joint_action(kind, value))
                    break
                except RuntimeError as error:
                    moved = max(abs(((a-c+180.) % 360.)-180.) for a, c in zip(self.joints_deg(), current))
                    record.setdefault("rejections", []).append(str(error))
                    if moved > .5 or attempt == 2:
                        raise
                    if "INVALID_PARAM" in str(error) and kind == Base_pb2.JOINT_CONSTRAINT_DURATION:
                        # Duration constraint rejected before any motion: use a joint speed limit.
                        kind, value = Base_pb2.JOINT_CONSTRAINT_SPEED, speed
                        record["constraint"] = f"speed {speed} deg/s (duration rejected)"
                    elif "ROBOT_MOVEMENT_IN_PROGRESS" in str(error):
                        self.base.Stop()  # clear the leftover action, then resend once
                        self.wait(2.)
                    else:
                        raise
            after = self.joints_deg()
            error = max(abs(((a-g+180.) % 360.)-180.) for a, g in zip(after, stage))
            record.update(status="settled", joints_after_deg=after, max_joint_error_deg=error)
            write_json(self.output / "actions.json", self.actions)
            if error > 1.5:
                raise ValueError(f"Start joint move ended {error:.1f} deg from its goal")
        self.stable()

    def prepare(self):
        self.move_to_start()
        settled = self.stable()
        if orientation_error_deg(settled, self.orientation) > self.settings["orientation_tolerance_deg"]:
            raise ValueError("Start pose did not reach the task tool orientation")
        if np.linalg.norm(pose_xyz(settled)[:2]-np.asarray(self.work)[:2]) > .010:
            raise ValueError("Start pose is not above the located work point")

    def prepare_via_clearance_point(self):
        """Former fixed-clearance-point preparation (kept for reference; J6 limits
        make its fixed point unreachable for the taught tool angle)."""
        plan = preparation_route(self.stable(), self.orientation, self.rack, self.settings)
        previous = None
        for xyz in plan["translation_vertices_m"]:
            if previous is not None and np.allclose(xyz, previous):
                continue  # repeated vertex; do not re-command the same point
            self.move_xyz(xyz, "PREPARE clearance", hold_orientation=False, fast=True)
            previous = xyz
        angle = orientation_error_deg(self.pose(), self.orientation)
        if angle > .3:
            self.banner = "PREPARE tool orientation"
            commanded, before = read_pair(self.cyclic)
            target = dict(commanded, **nearest_euler(self.orientation, before))
            # 5 deg/s orientation limit; allow 2x plus settling margin.
            timeout = 15.+2.*angle/5.
            action = {"name": "restore_taught_orientation", "commanded_target": target,
                      "rotation_deg": angle, "timeout_s": timeout}
            self.actions.append(action)
            write_json(self.output / "actions.json", self.actions)
            self.motion_sent = True
            try:
                execute_action_once(self.base, target, timeout_s=timeout, monitor=self.pump)
            except BaseException:
                # Record where the stopped robot actually is, for diagnosis.
                try:
                    action.update(status="failed", measured_after_stop=self.pose(),
                                  orientation_error_after_stop_deg=orientation_error_deg(self.pose(), self.orientation))
                    write_json(self.output / "actions.json", self.actions)
                except Exception:
                    pass
                raise
            after = self.stable()
            action["measured_after"] = after
            if (np.linalg.norm(pose_xyz(after)-pose_xyz(before)) > .005
                    or orientation_error_deg(after, self.orientation) > self.settings["orientation_tolerance_deg"]):
                raise ValueError("Orientation preparation did not settle at the reviewed clearance pose")

    def approach(self):
        self.move_xyz([self.work[0], self.work[1], self.pose()["z_m"]], "APPROACH above rack", fast=True)
        self.move_xyz(self.work, "APPROACH work")

    def stable_target(self, color, *, expected_slot=None, timeout_s=4.):
        samples, last_number = [], None
        started = time.monotonic()
        while time.monotonic()-started < timeout_s:
            self.pump()
            sample = self.wrist_feed.read()
            if sample is None:
                time.sleep(.02)
                continue
            frame, stamp = sample
            if stamp["frame_number"] == last_number or stamp["received_monotonic_s"] < started+.25:
                time.sleep(.01)
                continue
            last_number = stamp["frame_number"]
            current = self.pose()
            candidates = target_candidates(self.vision.observe(frame, camera="wrist", timestamp_s=time.monotonic()),
                                            color, self.wrist_profile["image_size_px"], self.settings["min_color_area_px"])
            matched = []
            for candidate in candidates:
                try:
                    slot, distance = associate_opening(pose_xyz(current)[:2], candidate.image_center_px,
                        self.reference_px, self.matrix, self.offset_hint,
                        [p[:2] for p in self.slot_rims], self.settings["association_gate_m"])
                    if expected_slot is None or slot == expected_slot:
                        matched.append((candidate, slot, distance))
                except ValueError:
                    pass
            if len(matched) != 1:
                samples.clear()
                continue
            candidate, slot, distance = matched[0]
            samples.append((np.asarray(candidate.image_center_px, float), slot))
            n = self.settings["stable_frames"]
            if len(samples) >= n:
                tail = samples[-n:]
                pixels = np.asarray([p for p, _ in tail])
                middle = np.median(pixels, axis=0)
                if (len({s for _, s in tail}) == 1 and
                        np.max(np.linalg.norm(pixels-middle, axis=1)) <= self.settings["centroid_spread_px"]):
                    result = {"centroid_px": middle.tolist(), "slot": slot, "pose": current,
                              "timestamp": stamp, "association_distance_m": distance}
                    self.observations.append(result)
                    cv2.imwrite(str(self.output / "last_selected_wrist.png"), frame)
                    write_json(self.output / "observations.json", self.observations)
                    return result
        return None

    def search_align(self, color):
        self.color = color
        # Reuse the simulation's bounded rack-relative search pattern.
        offsets = self._json("config/color_alignment.json")["scan_offsets_rack_xy_m"]
        observation = None
        for index, offset in enumerate(offsets):
            xyz = self.work.copy()
            xyz[:2] -= self.offset_hint
            xyz += self.rack[:3, :2] @ np.asarray(offset)
            xyz[2] = self.work[2]
            self.move_xyz(xyz, f"SEARCH {color} {index+1}/{len(offsets)}")
            observation = self.stable_target(color)
            if observation is not None:
                break
        if observation is None:
            raise ValueError("Requested color was not uniquely associated with a rack opening during search")
        slot, total, previous = observation["slot"], 0., None
        for index in range(self.settings["max_centering_steps"]):
            if previous is not None:
                observation = self.stable_target(color, expected_slot=slot)
                if observation is None:
                    raise ValueError("Color target lost during alignment")
                actual_delta = pose_xyz(observation["pose"])[:2]-pose_xyz(previous["pose"])[:2]
                check_feedback(self.matrix, self.reference_px, np.asarray(previous["centroid_px"]),
                               np.asarray(observation["centroid_px"]), actual_delta)
            if np.linalg.norm(self.reference_px-observation["centroid_px"]) <= self.settings["centering_tolerance_px"]:
                break
            step = correction_xy(self.matrix, observation["centroid_px"], self.reference_px,
                                  max_step_m=.001 if previous is None else .003)
            total += float(np.linalg.norm(step))
            if total > self.settings["max_centering_travel_m"]:
                raise ValueError("Visual centering travel budget exhausted")
            xyz = pose_xyz(observation["pose"])
            xyz[:2] += step
            xyz[2] = self.work[2]  # hold search height; never accumulate settling sag
            self.move_xyz(xyz, f"ALIGN wrist {index+1}")
            previous = observation
        else:
            raise ValueError("Visual centering did not converge")
        self.selected = observation
        self.selected["physical_opening"] = slot+1
        # The old wrist offset is only a search/association hint. Use the new
        # side/rim geometry for final tool placement, never the old 05/06 offsets.
        self.rim = np.asarray(self.slot_rims[slot])
        self.hover = self.rim+[0, 0, self.teach["work_clearance_above_rim_m"]]
        self.move_xyz([self.hover[0], self.hover[1], self.work[2]], "ALIGN tip XY from paired rim teach", precise=True)
        self.move_xyz(self.hover, "ALIGN tip hover", precise=True)

    def verify_source(self):
        self.watch.require_fresh()
        check_rack_unchanged(self.rack, self.watch.pose)
        current = self.stable()
        if np.linalg.norm(pose_xyz(current)-self.hover) > .003:
            raise ValueError("Final tool hover did not match the selected opening target")
        write_json(self.output / "alignment.json", {"selected": self.selected, "rim_tool_xyz_m": self.rim.tolist(),
            "hover_tool_xyz_m": self.hover.tolist(), "measured_hover": current,
            "verification": "wrist color before offset; fresh side rack and robot endpoint after offset",
            "actual_tip_detected": False, "physical_insertion_accuracy_verified": False})

    def insert(self):
        self.verify_source()
        self.move_xyz(self.rim-[0, 0, self.settings["insertion_depth_m"]], "INSERT vertical", precise=True)

    def withdraw(self):
        self.move_xyz(self.hover, "WITHDRAW vertical", precise=True)

    def attach_motor(self, port, firmware="legacy"):
        import serial
        if firmware not in ("legacy", "poc"):
            raise ValueError("Unknown pipette firmware")
        connection = serial.Serial(port, 9600, timeout=.1, write_timeout=1.)
        try:
            # Opening the port resets the Nano; wait out bootloader and setup().
            self.wait(2.5)
            connection.reset_input_buffer()
            adapter = LegacyCyclePipette if firmware == "legacy" else SerialPipette
            motor = adapter(connection, monitor=self.pump)
        except BaseException:
            connection.close()
            raise
        self.motor = motor

    def stop(self):
        if self.motion_sent and self.base is not None:
            self.base.Stop()

    def close(self):
        if isinstance(self.motor, (SerialPipette, LegacyCyclePipette)):
            self.motor.close()
        for feed in (self.side_feed, self.wrist_feed):
            if feed is not None:
                feed.close()
        if self.show:
            cv2.destroyAllWindows()
        if self.session_open:
            try: self.sessions.CloseSession()
            except Exception: pass
        if self.transport is not None:
            try: self.transport.disconnect()
            except Exception: pass
