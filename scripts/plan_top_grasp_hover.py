"""Top-grasp (vertical pipette) hover planner: overhead C920 + side camera -> hover above a tube.

Default is read-only: select the tube opening in the calibrated overhead image
(click, --pixel, or --color with an overhead HSV file), optionally estimate the
rack frame from the side camera ArUco tags, then plan:
  [optional vertical lift] -> joint move to a vertical pre-hover above the
  opening -> straight vertical descent to hover (tip clearance above rim).
Planning uses the MuJoCo Gen3 lite model (gripper_tool_frame == Kortex tool),
chooses the tool yaw/IK branch with the least joint travel, and rejects joint
limits, singular postures, wrist singularity (J5~0) and pipette keep-out hits.

--execute (with --live-robot, --confirm-route-clear, an ACCEPTED tip calibration
and typed HOVER) sends: lift (if planned), one joint action, one vertical
Cartesian action. No descent below hover, insertion, gripper or pipette motor.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.top_grasp import (ArmModel, POSE_KEYS, PlanningError, check_tip_calibration, fuse_opening_target,
                                   level_rack, plan_top_grasp_hover, project_base_points, rack_openings_base,
                                   select_color_pixel, wrap_deg)
from pipette_sim.top_grasp_execution import execute_plan

# Active hover configuration: overhead calibration bundle, rack geometry, clearances, speeds.
CONFIG = ROOT/"config/top_grasp_hover.json"


def read_json(path):
    """Load a JSON file given as a repository-relative or absolute path."""
    return json.loads(repo_artifact_path(path).read_text())


def sha256(path):
    """SHA-256 of a file, used to bind reports to the exact calibration files they used."""
    return hashlib.sha256(repo_artifact_path(path).read_bytes()).hexdigest()


def verify_overhead_bundle(settings):
    """Refuse to plan if any file of the overhead calibration bundle differs from its manifest."""
    bundle = repo_artifact_path(settings["overhead"]["bundle"])
    # Check every file listed in the manifest against its recorded hash.
    for name, expected in read_json(bundle/"manifest.json")["files"].items():
        if hashlib.sha256((bundle/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Overhead calibration bundle changed: "+name)


def capture(source, calibration, backend):
    """Grab one frame from a camera and check it matches the camera settings used in calibration."""
    from pipette_sim.physical_camera import validate_session_match
    from pipette_sim.realsense_camera import open_calibration_camera
    camera = open_calibration_camera(source, calibration["device_profile"], backend=backend)
    try:
        frame, _ = camera.read()
        for _ in range(5):  # discard transition frames after optics are applied
            frame, _ = camera.read()
        metadata = camera.metadata()
        validate_session_match(calibration, calibration["device_profile"], metadata)
        return frame.copy(), metadata
    finally:
        camera.close()


def click_pixel(frame):
    """Show the overhead image and let the operator click the tube opening; returns [u, v] pixels."""
    selected = []
    window = "Click TUBE OPENING CENTER | S accept | U undo | Q cancel"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 1100, 650)
    cv2.setMouseCallback(window, lambda event, x, y, *_: selected.__setitem__(slice(None), [[x, y]])
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    try:
        # Redraw the window until the operator accepts (S) or cancels (Q / Esc / close).
        while True:
            view = frame.copy()
            # Mark the current click, if any.
            if selected:
                cv2.drawMarker(view, tuple(selected[0]), (0, 0, 255), cv2.MARKER_CROSS, 25, 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 255
            # Esc/Q or closing the window cancels without planning.
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Cancelled; nothing planned")
            # U clears the click.
            if key in (ord("u"), ord("U")):
                selected.clear()
            # S accepts the click (only once something is selected).
            if key in (ord("s"), ord("S")) and selected:
                return [float(v) for v in selected[0]]
    finally:
        cv2.destroyAllWindows()


def side_rack(frame, settings):
    """Side-camera ArUco rack pose -> (leveled T_base_from_rack, report)."""
    from pipette_sim.labware_pose import estimate_labware, load_calibration
    from pipette_sim.physical_print import load_physical_object_frames
    side = settings["side"]
    calibration = load_calibration(repo_artifact_path(side["intrinsics"]))
    # The side image must have the resolution the side intrinsics were calibrated at.
    if list(frame.shape[1::-1]) != calibration["image_size_px"]:
        raise ValueError("Side image resolution differs from side intrinsics")
    prediction = estimate_labware(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), calibration, load_physical_object_frames())
    rack = prediction["objects"]["rack"]
    report = dict(valid=rack["valid"], status=rack["status"], contributing_ids=rack["contributing_ids"],
                  flags=rack["flags"], reprojection_rmse_px=rack["reprojection_rmse_px"],
                  accepted_for_targeting=bool(side["accepted_for_targeting"]), registration_status=side["status"])
    # No usable rack tag pose: report why, but give no rack frame.
    if not rack["valid"]:
        return None, report
    extrinsic = read_json(side["extrinsics"])["transforms"][side["extrinsic_key"]]
    # Without a camera-to-robot registration the rack pose cannot be put in the robot base frame.
    if extrinsic.get("matrix") is None:
        report["status"] = "no side camera base registration"
        return None, report
    base_from_rack = np.asarray(extrinsic["matrix"], float) @ np.asarray(rack["T_camera_from_object"], float)
    level, tilt = level_rack(base_from_rack, side["max_rack_tilt_deg"])
    report.update(T_base_from_rack_raw=base_from_rack.tolist(), T_base_from_rack_level=level.tolist(),
                  rack_tilt_deg=tilt, extrinsic_provenance=extrinsic.get("provenance"),
                  extrinsic_sha256=sha256(side["extrinsics"]))
    return level, report


def robot_state_from_args(args):
    """Starting joint angles from a telemetry file or typed values (None when read live later)."""
    # Saved telemetry stores joint angles in radians.
    if args.telemetry:
        telemetry = read_json(args.telemetry)
        return np.degrees(telemetry["joint_angles_rad_signed"]).tolist(), "telemetry_file:"+str(args.telemetry)
    # Typed joint angles in degrees.
    if args.joints_deg:
        return list(wrap_deg(args.joints_deg)), "typed_joints"
    return None, None


class KortexTopGrasp:
    """Kortex session for the executor interface in pipette_sim/top_grasp_execution.py."""

    def __init__(self, ip, username):
        """Connect and log in, then check the arm is a 6-axis Gen3 lite in single-level servoing."""
        from kortex_api import RouterClient, SessionManager, TCPTransport
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
        from kortex_api.autogen.messages import Base_pb2, Session_pb2
        self.pb = Base_pb2
        self.transport = TCPTransport.TCPTransport()
        router = RouterClient.RouterClient(self.transport, lambda error: print("Kortex:", error, file=sys.stderr, flush=True))
        self.sessions = SessionManager.SessionManager(router)
        self.session_open = False
        try:
            password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass(f"Password for {username}@{ip}: ")
            self.transport.connect(ip, 10000)
            info = Session_pb2.CreateSessionInfo()
            info.username, info.password = username, password
            info.session_inactivity_timeout, info.connection_inactivity_timeout = 600_000, 2_000
            self.sessions.CreateSession(info)
            self.session_open = True
            self.base, self.cyclic, self.config = BaseClient(router), BaseCyclicClient(router), ControlConfigClient(router)
            # Planning uses a 6-joint model; refuse any other arm.
            if self.base.GetProductConfiguration().degree_of_freedom != 6:
                raise ValueError("Expected a six-axis Gen3 lite")
            # Only high-level actions are sent, so the existing servoing mode must allow them.
            if self.base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
                raise ValueError("Expected existing SINGLE_LEVEL_SERVOING; no mode change is made")
        except BaseException:
            # Always release the connection if setup fails part-way.
            self.close()
            raise

    def read_pair(self):
        """Measured (joint angles, tool pose) from cyclic feedback."""
        from scripts.check_finite_z_move import read_pair
        return read_pair(self.cyclic)

    def joints_deg(self):
        """Measured joint angles J1..J6 in degrees, wrapped to [-180, 180)."""
        angles = {joint_angle.joint_identifier: joint_angle.value for joint_angle in self.base.GetMeasuredJointAngles().joint_angles}
        return [float(wrap_deg(angles[i])) for i in range(6)]

    def check_faults(self):
        """Stop if the base or any actuator reports a fault or warning."""
        feedback = self.cyclic.RefreshFeedback()
        # Any set bit in the base or actuator fault/warning registers blocks motion.
        if (any(getattr(feedback.base, k) for k in ("fault_bank_a", "fault_bank_b", "warning_bank_a", "warning_bank_b"))
                or any(actuator.fault_bank_a or actuator.fault_bank_b for actuator in feedback.actuators)):
            raise ValueError("Robot fault/warning register set; no clearing attempted")

    def tool_configuration(self):
        """Tool frame offset configured on the controller (recorded in the report)."""
        tool_transform = self.config.GetToolConfiguration().tool_transform
        return dict(zip(POSE_KEYS, (tool_transform.x, tool_transform.y, tool_transform.z, tool_transform.theta_x, tool_transform.theta_y,
                                    tool_transform.theta_z)))

    def native_ik(self, pose, guess_deg):
        """Ask the controller's own IK for joint angles reaching pose, starting near guess_deg."""
        request = self.pb.IKData()
        # Copy the target pose into the request.
        for field, key in zip(("x", "y", "z", "theta_x", "theta_y", "theta_z"), POSE_KEYS):
            setattr(request.cartesian_pose, field, pose[key])
        # Seed the solver with the guess joint angles (controller expects 0..360 deg).
        for index, value in enumerate(guess_deg):
            angle = request.guess.joint_angles.add()
            angle.joint_identifier, angle.value = index, float(value) % 360.
        solution = self.base.ComputeInverseKinematics(request)
        values = list(solution.joint_angles)
        ids = [joint_angle.joint_identifier for joint_angle in values]
        # A valid answer has exactly one angle per joint.
        if len(values) != 6:
            raise ValueError(f"Controller IK returned {len(values)} joints")
        # Kortex returns all joint_identifier=0 here (proto default); order is J1..J6.
        if sorted(ids) == list(range(6)):
            values = sorted(values, key=lambda joint_angle: joint_angle.joint_identifier)
        # Partly filled identifiers would make the joint order ambiguous.
        elif any(ids):
            raise ValueError(f"Unexpected controller IK joint identifiers {ids}")
        return [float(wrap_deg(joint_angle.value)) for joint_angle in values]

    def reach_joints(self, goal_deg, speed_deg_s, monitor):
        """One joint-space move to goal_deg, timed so the largest joint moves at about speed_deg_s."""
        from scripts.check_finite_z_move import execute_action_once
        start = self.joints_deg()
        delta = float(np.max(np.abs(wrap_deg(np.subtract(goal_deg, start)))))
        duration = max(3., delta/speed_deg_s)

        def action(kind, value):
            """Build the reach-joint-angles action with a duration or speed constraint."""
            message = self.pb.Action()
            message.name = "Top-grasp vertical pre-hover joint move"
            reach = message.reach_joint_angles
            # One target angle per joint.
            for joint, angle_deg in enumerate(goal_deg):
                angle = reach.joint_angles.joint_angles.add()
                angle.joint_identifier, angle.value = joint, float(angle_deg) % 360.
            reach.constraint.type, reach.constraint.value = kind, value
            return message
        try:
            execute_action_once(self.base, None, timeout_s=2*duration+15., monitor=monitor,
                                action=action(self.pb.JOINT_CONSTRAINT_DURATION, duration))
        except RuntimeError as error:
            moved = float(np.max(np.abs(wrap_deg(np.subtract(self.joints_deg(), start)))))
            # Only retry when the controller rejected the duration before the arm moved.
            if "INVALID_PARAM" not in str(error) or moved > .5:
                raise
            # Duration constraint rejected before any motion: use a joint speed limit instead.
            execute_action_once(self.base, None, timeout_s=2*duration+15., monitor=monitor,
                                action=action(self.pb.JOINT_CONSTRAINT_SPEED, speed_deg_s))

    def move_cartesian(self, target, speed_m_s, monitor):
        """One straight-line tool move to target at speed_m_s, with a timeout scaled to the distance."""
        from scripts.check_finite_z_move import execute_action_once
        distance = math.dist([target[k] for k in POSE_KEYS[:3]], [self.read_pair()[1][k] for k in POSE_KEYS[:3]])
        execute_action_once(self.base, target, timeout_s=distance/speed_m_s+20., monitor=monitor,
                            translation_speed_m_s=speed_m_s)

    def stop(self):
        """Stop the current action immediately."""
        self.base.Stop()

    def close(self):
        """Close the session and connection, ignoring errors during shutdown."""
        # Only log out if login succeeded.
        if self.session_open:
            try:
                self.sessions.CloseSession()
            except Exception:
                pass
        try:
            self.transport.disconnect()
        except Exception:
            pass


def overlay(frame, intrinsics, registration, pixel, fusion, plan, side_openings):
    """Draw the selected opening, side-camera openings and planned tool/tip on the overhead image,
    with a text panel underneath."""
    view = frame.copy()
    transform = registration["T_base_from_overhead_camera"]
    cv2.drawMarker(view, tuple(np.round(pixel).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    labels = ["TOP-GRASP HOVER PLAN | red=selected opening"]
    # Side-camera rack openings (blue), when a side image was used.
    if side_openings is not None:
        # Label each projected opening S1, S2, ...
        for index, point in enumerate(project_base_points(side_openings, intrinsics, transform), 1):
            cv2.circle(view, tuple(np.round(point).astype(int)), 10, (255, 160, 0), 2)
            cv2.putText(view, f"S{index}", tuple(np.round(point+[12, -8]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .5,
                        (255, 160, 0), 1)
        labels.append("blue=side-camera rack openings" + ("" if fusion["side_accepted"] else " (PROVISIONAL, not used)"))
    # Planned tool origin (green) and tip (yellow) at hover.
    if plan is not None:
        tool = project_base_points([plan["hover_tool_m"]], intrinsics, transform)[0]
        tip = project_base_points([plan["tip_hover_m"]], intrinsics, transform)[0]
        cv2.circle(view, tuple(np.round(tool).astype(int)), 6, (0, 255, 0), 2)
        cv2.drawMarker(view, tuple(np.round(tip).astype(int)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        labels.append(f"green=planned tool origin at hover, yellow=planned tip, yaw {plan['yaw_deg']:.0f} deg")
    rim = fusion["rim_base_m"]
    labels.append(f"rim base mm ({rim[0]*1000:.1f}, {rim[1]*1000:.1f}, {rim[2]*1000:.1f}) z from {fusion['z_source']}")
    # Note the rim XY correction when one was applied.
    if fusion.get("xy_correction_mm"):
        labels.append("overhead XY correction applied mm (%+.1f, %+.1f); red=raw pixel" % tuple(fusion["xy_correction_mm"]))
    panel = np.full((len(labels)*24+12, view.shape[1], 3), 25, np.uint8)
    # One text line per label.
    for index, label in enumerate(labels):
        cv2.putText(panel, label, (8, (index+1)*24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 225, 255), 1)
    return np.vstack((view, panel))


def main():
    """Select the tube, fuse the target, plan the hover and (with --execute) run it, optionally
    followed by the aspiration cycle. Returns 0 on success, 1 when stopped."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    image = parser.add_argument_group("overhead tube selection")
    image.add_argument("--overhead-image", type=Path, help="saved raw overhead frame of the unchanged scene")
    image.add_argument("--overhead-source", type=int, help="live C920 index (default from config)")
    image.add_argument("--overhead-backend", choices=["dshow", "msmf", "auto"])
    image.add_argument("--pixel", type=float, nargs=2, metavar=("U", "V"))
    image.add_argument("--color", choices=["red", "green", "blue"], help="select the tube ring by colour")
    image.add_argument("--hsv", type=Path, help="overhead HSV configuration (default: built-in baseline ranges)")
    side = parser.add_argument_group("side camera rack frame (optional)")
    side.add_argument("--side-image", type=Path)
    side.add_argument("--side-source", type=int)
    side.add_argument("--side-backend", choices=["dshow", "msmf", "auto"], default="auto")
    target = parser.add_argument_group("target height")
    target.add_argument("--rim-height-mm", type=float, help="override measured rim height above plate")
    tip = parser.add_argument_group("pipette tip")
    tip.add_argument("--tip-calibration", type=Path, help="output of scripts/calibrate_top_grasp_tip.py solve")
    tip.add_argument("--nominal-tip-mm", type=float,
                     help="UNCALIBRATED tip length along tool Z for offline planning only; execution refused")
    robot = parser.add_argument_group("robot state")
    robot.add_argument("--telemetry", type=Path, help="saved read-only telemetry JSON (joint_angles_rad_signed)")
    robot.add_argument("--joints-deg", type=float, nargs=6)
    robot.add_argument("--live-robot", action="store_true", help="read joints from the robot (read-only unless --execute)")
    robot.add_argument("--ip", default="192.168.1.10")
    robot.add_argument("--username", default="admin")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-route-clear", action="store_true")
    parser.add_argument("--aspirate-after-hover", action="store_true",
                        help="after reaching hover, require a separate ASPIRATE approval for insert/aspirate/withdraw")
    parser.add_argument("--insertion-depth-mm", type=float, default=20., help="aspiration depth BELOW THE RIM")
    parser.add_argument("--aspiration-config", type=Path, default=ROOT/"config/top_grasp_aspiration_candidate.json")
    parser.add_argument("--motor-port", help="Nano serial port; opened only after ASPIRATE approval")
    parser.add_argument("--operator-verified-alignment", action="store_true",
                        help="ASPIRATE gate verifies actual XY centering; retains depth/payload/clearance checks")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-after-hover-capture", action="store_true",
                        help="skip the second overhead photo after the hover (it hangs with dshow on Windows)")
    args = parser.parse_args()
    # Safety interlocks between options.
    if args.execute and not (args.live_robot and args.confirm_route_clear and args.tip_calibration):
        parser.error("--execute requires --live-robot, --confirm-route-clear and --tip-calibration")
    if args.execute and args.overhead_image:
        parser.error("--execute requires a live overhead capture, not a saved image")
    if args.execute and args.aspirate_after_hover and not args.motor_port:
        parser.error("--aspirate-after-hover --execute requires --motor-port")
    if args.operator_verified_alignment and not args.aspirate_after_hover:
        parser.error("--operator-verified-alignment applies only with --aspirate-after-hover")
    if sum(bool(v) for v in (args.telemetry, args.joints_deg, args.live_robot)) != 1:
        parser.error("Give exactly one robot state source: --telemetry, --joints-deg or --live-robot")
    if bool(args.tip_calibration) == (args.nominal_tip_mm is not None):
        parser.error("Give exactly one of --tip-calibration or --nominal-tip-mm")

    settings = read_json(args.config)
    verify_overhead_bundle(settings)
    overhead = settings["overhead"]
    intrinsics, registration = read_json(overhead["intrinsics"]), read_json(overhead["registration"])
    output = (args.output_dir or ROOT/"outputs"/("top_grasp_hover_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))).resolve()
    # Never overwrite an earlier run or write outside the repository.
    if ROOT not in output.parents or output.exists():
        parser.error("Choose a new output directory inside this repository")

    # --- tip model
    # Calibrated tip (required for motion) or a nominal tip length for offline planning only.
    if args.tip_calibration:
        tip_calibration = read_json(args.tip_calibration)
        tip_in_tool = check_tip_calibration(tip_calibration, require_accepted=args.execute)
        tip_source = dict(kind="calibration", path=str(args.tip_calibration), sha256=sha256(args.tip_calibration),
                          accepted=bool(tip_calibration.get("accepted")))
    else:
        # Reject implausible nominal tip lengths.
        if not 20 <= args.nominal_tip_mm <= 400:
            parser.error("--nominal-tip-mm must be 20..400")
        tip_calibration, tip_in_tool = None, np.array([0, 0, args.nominal_tip_mm/1000])
        tip_source = dict(kind="nominal_uncalibrated", tip_length_mm=args.nominal_tip_mm, accepted=False)

    # --- overhead frame and opening pixel
    # Saved image (planning only) or a live capture.
    if args.overhead_image:
        frame = cv2.imread(str(args.overhead_image))
        # The saved image must be readable and at the calibrated resolution.
        if frame is None or list(frame.shape[1::-1]) != intrinsics["image_size_px"]:
            raise ValueError("Overhead image must match the calibrated raw resolution")
        overhead_meta = dict(source="saved_image", path=str(args.overhead_image))
    else:
        frame, metadata = capture(overhead["source"] if args.overhead_source is None else args.overhead_source, intrinsics,
                                  args.overhead_backend or overhead["backend"])
        overhead_meta = dict(source="live_camera", metadata=metadata, captured_utc=datetime.now(timezone.utc).isoformat())
    selection = None
    # Opening pixel: typed (--pixel), found by colour (--color), or clicked.
    if args.pixel:
        pixel = list(args.pixel)
    elif args.color:
        from pipette_sim.vision_config import load_vision_config
        from pipette_sim.hsv_calibration import validate_hsv_profile
        vision = load_vision_config(args.hsv)  # None -> built-in baseline ranges
        # An HSV file calibrated on another camera cannot be used here.
        if vision.camera_binding and vision.camera_binding["device_profile"].get("camera") != "overhead":
            raise ValueError("HSV file is bound to a different camera")
        # A bound HSV file must match this camera's exposure/white-balance profile.
        if vision.camera_binding:
            validate_hsv_profile(vision, intrinsics["device_profile"])
        pixel, selection = select_color_pixel(vision.observe(frame, camera="overhead"), args.color)
        selection.update(hsv_config_id=vision.identifier, hsv_source=str(args.hsv) if args.hsv else "builtin_baseline_uncalibrated",
                         pixel_rule="bounding-box centre of the coloured ring = opening centre")
    else:
        pixel = click_pixel(frame)
    # The selected pixel must lie inside the image.
    if not (0 <= pixel[0] < frame.shape[1] and 0 <= pixel[1] < frame.shape[0]):
        raise ValueError("Opening pixel outside the image")

    # --- side camera rack frame (optional)
    rack_level, side_report, side_frame = None, None, None
    # Side camera only when an image or a camera index was given.
    if args.side_image is not None or args.side_source is not None:
        # Saved side image or live capture.
        if args.side_image is not None:
            side_frame = cv2.imread(str(args.side_image))
            # Unreadable file.
            if side_frame is None:
                raise ValueError("Cannot read side image")
        else:
            side_frame, _ = capture(args.side_source, read_json(settings["side"]["intrinsics"]), args.side_backend)
        rack_level, side_report = side_rack(side_frame, settings)
    side_accepted = bool(rack_level is not None and settings["side"]["accepted_for_targeting"])

    # --- fused opening target
    # Opening centres in the rack frame (from the rack model).
    openings = [np.asarray(opening_frame["matrix"])[:3, 3] for opening_frame in read_json(settings["rack"]["opening_frames"])["transforms"].values()]
    rim_height = args.rim_height_mm if args.rim_height_mm is not None else settings["rack"]["fallback_rim_height_above_plate_mm"]
    xy_correction = None
    correction_cfg = settings["overhead"].get("rim_xy_correction")
    # Optional measured XY correction at rim height (constant offset or affine fit).
    if correction_cfg and correction_cfg.get("enabled", True):
        # The correction is only valid for the overhead registration it was measured with.
        if correction_cfg["registration_sha256"] != sha256(overhead["registration"]):
            raise ValueError("overhead.rim_xy_correction was measured with a different overhead registration; "
                             "re-measure it or disable it")
        # ... and only near the rim height it was measured at.
        if abs(rim_height-correction_cfg["valid_rim_height_mm"]) > correction_cfg.get("max_rim_height_deviation_mm", 5.):
            raise ValueError(f"overhead.rim_xy_correction is only valid near rim height "
                             f"{correction_cfg['valid_rim_height_mm']} mm (got {rim_height} mm)")
        # Affine model: position-dependent correction from a fitted file.
        if correction_cfg.get("model", "constant") == "affine":
            from pipette_sim.top_grasp import affine_xy_correction
            # The fit file must be unchanged since it was configured.
            if sha256(correction_cfg["fit"]) != correction_cfg["fit_sha256"]:
                raise ValueError("overhead.rim_xy_correction fit file changed since it was configured")
            fit = read_json(correction_cfg["fit"])
            # The fit must come from the same overhead registration.
            if fit["overhead_registration_sha256"] != correction_cfg["registration_sha256"]:
                raise ValueError("Affine fit was made with a different overhead registration")
            xy_correction = affine_xy_correction(fit["A"], fit["b_mm"], fit["fitted_bbox_mm"],
                                                 correction_cfg.get("extrapolation_margin_mm", 40.))
        else:
            # Constant model: one fixed XY offset everywhere.
            xy_correction = (correction_cfg["dx_mm"]/1000, correction_cfg["dy_mm"]/1000)
    fusion = fuse_opening_target(overhead_pixel=pixel, overhead_intrinsics=intrinsics,
                                 T_base_from_overhead=registration["T_base_from_overhead_camera"],
                                 fallback_rim_z_m=settings["plate_top_base_z_m"]+rim_height/1000,
                                 side_rack_level=rack_level, side_accepted=side_accepted, openings_rack_xyz=openings,
                                 rim_above_rack_top_m=settings["rack"]["rim_above_rack_top_m"],
                                 max_disagreement_m=settings["side"]["max_overhead_side_disagreement_mm"]/1000,
                                 xy_correction_m=xy_correction)

    # --- robot state and plan
    session = None
    report = dict(schema_version=1, scope="top_grasp_vertical_pipette_hover_plan", created_utc=datetime.now(timezone.utc).isoformat(),
                  config=str(args.config), config_sha256=sha256(args.config), overhead=overhead_meta,
                  overhead_intrinsics_sha256=sha256(overhead["intrinsics"]),
                  overhead_registration_sha256=sha256(overhead["registration"]),
                  overhead_registration_accepted_for_hardware=registration.get("accepted_for_hardware", False),
                  selected_pixel_xy=pixel, color_selection=selection, side=side_report, target=fusion,
                  rim_height_above_plate_mm_fallback=rim_height, tip=tip_source, tip_in_tool_m=np.asarray(tip_in_tool).tolist(),
                  motion_command_sent=False, insertion_commanded=False, hardware_execution_validated=False)
    output.mkdir(parents=True)

    def save():
        """Write the current report to plan.json (called after every milestone)."""
        (output/"plan.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    cv2.imwrite(str(output/"overhead_raw.png"), frame)
    # Keep the raw side frame too, when one was used.
    if side_frame is not None:
        cv2.imwrite(str(output/"side_raw.png"), side_frame)
    try:
        joints, state_source = robot_state_from_args(args)
        # Live robot: connect, check faults and read the current joints.
        if args.live_robot:
            session = KortexTopGrasp(args.ip, args.username)
            session.check_faults()
            joints, state_source = session.joints_deg(), "live_read"
            report["live_tool_pose"] = session.read_pair()[1]
            report["kortex_tool_transform"] = session.tool_configuration()
        report["robot_state_source"] = state_source
        model = ArmModel()
        try:
            plan, summary = plan_top_grasp_hover(model, joints, fusion["rim_base_m"], tip_in_tool, settings,
                                                 side_rack_level=rack_level if side_accepted else None)
        except PlanningError as error:
            # Record why every candidate was rejected before stopping.
            report.update(status="no_valid_plan", reason=str(error), planner=error.summary)
            raise
        report.update(status="plan_ready_no_motion", plan=plan, planner=dict(candidates_considered=summary["candidates_considered"],
                      evaluated=[{k: entry[k] for k in ("yaw_deg", "max_joint_travel_deg", "rejections", "passes")}
                                 for entry in summary["evaluated"]]))
        side_openings = (rack_openings_base(rack_level, openings, settings["rack"]["rim_above_rack_top_m"])
                         if rack_level is not None else None)
        cv2.imwrite(str(output/"overhead_plan.png"), overlay(frame, intrinsics, registration, pixel, fusion, plan, side_openings))
        save()
        print(json.dumps(dict(target_rim_base_mm=(np.asarray(fusion["rim_base_m"])*1000).round(2).tolist(),
                              z_source=fusion["z_source"], side_disagreement_mm=fusion.get("overhead_side_disagreement_mm"),
                              yaw_deg=plan["yaw_deg"], transit_clearance_mm=plan["transit_clearance_above_rim_mm"],
                              transit_tool_pose=plan["transit_tool_pose"], hover_tool_pose=plan["hover_tool_pose"],
                              transit_joints_deg=np.round(plan["transit_joints_deg"], 2).tolist(),
                              max_joint_travel_deg=round(plan["max_joint_travel_deg"], 1),
                              min_joint_margin_deg=round(plan["min_joint_margin_deg"], 1),
                              min_sigma=round(plan["min_sigma"], 4), stages=[stage["name"] for stage in plan["stages"]],
                              tip=tip_source), indent=2), flush=True)
        print("Saved", output/"plan.json", "and overhead_plan.png", flush=True)
        aspiration_options = None
        # Preview (and pre-check) the insertion/aspiration cycle before any hover motion.
        if args.aspirate_after_hover:
            from pipette_sim.top_grasp_aspiration import cycle_plan, qualification_blockers
            aspiration_options = read_json(args.aspiration_config)
            aspiration_options["insertion_depth_below_rim_mm"] = args.insertion_depth_mm
            aspiration_options["_tip_calibration_sha256"] = tip_source.get("sha256")
            # The operator confirms XY centring at hover instead of the camera check.
            if args.operator_verified_alignment:
                aspiration_options["alignment_verification"] = "operator_at_hover"
            blockers = qualification_blockers(tip_calibration or {}, aspiration_options)
            report["aspiration_preview"] = dict(
                plan=cycle_plan(plan["hover_tool_pose"], fusion["rim_base_m"], tip_in_tool, aspiration_options),
                qualification_blockers=blockers, config=str(args.aspiration_config),
                config_sha256=sha256(args.aspiration_config), approval_required="ASPIRATE after initial hover")
            save()
            print("Post-hover aspiration preview:", json.dumps(report["aspiration_preview"], indent=2), flush=True)
            # Refuse to move at all if aspiration would be refused later.
            if args.execute and blockers:
                report["status"] = "aspiration_qualification_refused"
                raise ValueError("Insertion qualification failed before any hover motion: " + "; ".join(blockers))
        # Planning only: stop here without motion.
        if not args.execute:
            print("PLAN ONLY. No robot motion sent.", flush=True)
            return 0
        from scripts.kinova_feedback_z import settled_pose
        execution = report.setdefault("execution", {})

        def settle(check):
            """Wait until the measured tool pose is still, running check() while waiting."""
            limits = settings["execution"]
            return settled_pose(lambda: session.read_pair()[1], lambda _pose: check(), timeout_s=15,
                                position_range_m=limits.get("settle_position_range_mm", .15)/1000,
                                angle_range_deg=limits.get("settle_angle_range_deg", .10),
                                require_stillness=limits.get("settle_require_stillness", True))
        execute_plan(session, plan, settings, tip_calibration, execution, save, settle=settle)
        report["motion_command_sent"] = execution.get("motion_command_sent", False)
        report["status"] = execution["status"]
        print("Result:", execution["status"], execution.get("final_tip_error_mm"), flush=True)
        save()  # record the final hover status before the optional after-hover photo
        try:
            # Optional second overhead photo to inspect the hover alignment.
            if args.skip_after_hover_capture:
                raise RuntimeError("skipped (--skip-after-hover-capture)")
            after, _ = capture(overhead["source"] if args.overhead_source is None else args.overhead_source, intrinsics,
                               args.overhead_backend or overhead["backend"])
            cv2.imwrite(str(output/"overhead_after_hover.png"),
                        overlay(after, intrinsics, registration, pixel, fusion, plan, None))
            print("Inspect", output/"overhead_after_hover.png", "for end-effector alignment.", flush=True)
        except Exception as exc:
            execution["after_hover_capture_error"] = str(exc)
        # Continue into the aspiration cycle only if the hover was reached.
        if args.aspirate_after_hover and execution["status"] == "hover_reached_inspect_alignment":
            from pipette_sim.top_grasp_aspiration import execute_aspiration_cycle, open_motor, claim_hover_cycle
            from scripts.run_top_grasp_aspiration import cycle_settler
            cycle = report.setdefault("aspiration_cycle", {})
            def save_cycle():
                """Mirror the cycle status and motion flags into the report, then save it."""
                report.update(status=cycle.get("status", "cycle_preflight"),
                    motion_command_sent=execution.get("motion_command_sent", False) or cycle.get("motion_command_sent", False),
                    insertion_commanded=cycle.get("insertion_commanded", False),
                    pipette_actuated=cycle.get("pipette_actuated", False))
                save()
            execute_aspiration_cycle(session, fusion["rim_base_m"], tip_calibration, settings,
                aspiration_options, cycle, save_cycle, settle=cycle_settler(session, aspiration_options),
                motor_factory=lambda monitor: open_motor(args.motor_port, aspiration_options["motor_firmware"], monitor),
                claim=lambda: claim_hover_cycle(ROOT, output/"plan.json", output/"plan.json"))
            print("Aspiration result:", cycle["status"], "(actual liquid volume not measured)", flush=True)
        return 0
    except Exception as exc:
        report.setdefault("status", "failed")
        # A plan existed, so the stop happened during execution.
        if report["status"] == "plan_ready_no_motion":
            report["status"] = "execution_stopped"
        report.setdefault("reason", f"{type(exc).__name__}: {exc}")
        print("STOPPED:", exc, file=sys.stderr, flush=True)
        return 1
    finally:
        # Always record whether any motion command was sent, then save and disconnect.
        if "execution" in report:
            report["motion_command_sent"] = (report["execution"].get("motion_command_sent", False)
                                             or report.get("aspiration_cycle", {}).get("motion_command_sent", False))
        save()
        # Close the robot session if one was opened.
        if session is not None:
            session.close()


if __name__ == "__main__":
    raise SystemExit(main())
