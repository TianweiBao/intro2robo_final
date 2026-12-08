"""Center a wrist-camera color target using bounded robot XY feedback.

Run in the kinova environment. A records an already tip-aligned hover. After
coarse manual positioning brings the same tube fully into view, C performs fine
centering and saves the directly measured offset. Q/Esc stops. --execute is
required for motion. The rack must stay fixed between A and convergence.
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

import cv2
import numpy as np

from pipette_sim.physical_camera import PhysicalCamera, load_profile, write_json
from pipette_sim.hsv_calibration import validate_hsv_profile
from pipette_sim.vision_config import load_vision_config
from scripts.webcam_basin_demo import annotate_centering


def correction_xy(matrix, centroid, reference, *, gain=0.5, max_step_m=0.003):
    matrix = np.asarray(matrix, dtype=float)
    error = np.asarray(reference, float) - np.asarray(centroid, float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or not np.isfinite(error).all():
        raise ValueError("Invalid local XY map or centroid")
    step = gain * (matrix @ error)
    length = float(np.linalg.norm(step))
    if length > max_step_m:
        step *= max_step_m / length
    return step


def target_candidates(observations, color, size, min_area=500.0):
    width, height = size
    candidates = []
    for item in observations:
        x, y, w, h = item.bbox_px
        if (item.color == color and item.area_px >= min_area and item.confidence >= .75
                and x > 0 and y > 0 and x + w < width and y + h < height):
            candidates.append(item)
    return candidates


def select_target(observations, color, size, *, min_area=500.0,
                  click=None, expected=None, expected_area=None):
    candidates = target_candidates(observations, color, size, min_area)
    if click is not None:
        candidates = [o for o in candidates
                      if o.bbox_px[0] <= click[0] < o.bbox_px[0] + o.bbox_px[2]
                      and o.bbox_px[1] <= click[1] < o.bbox_px[1] + o.bbox_px[3]]
    elif expected is not None:
        candidates = [o for o in candidates
                      if np.linalg.norm(np.asarray(o.image_center_px) - expected) <= 40.0
                      and (expected_area is None or .5 <= o.area_px / expected_area <= 2.0)]
    if len(candidates) != 1:
        raise ValueError(f"Found {len(candidates)} eligible {color} targets; "
                         "show the full tube and click its colored region before C")
    return candidates[0]


def check_feedback(matrix, reference, previous_centroid, centroid, actual_delta):
    previous_error = float(np.linalg.norm(np.asarray(reference) - previous_centroid))
    error = float(np.linalg.norm(np.asarray(reference) - centroid))
    predicted_delta = np.linalg.solve(matrix, actual_delta)
    mismatch = np.linalg.norm((np.asarray(centroid) - previous_centroid) - predicted_delta)
    predicted_error = np.linalg.norm(np.asarray(reference) - previous_centroid - predicted_delta)
    # Compare with the error predicted from the MEASURED arm motion: an arm that
    # missed its commanded step may legitimately increase the image error.
    if mismatch > 15.0 or error > predicted_error + 8.0:
        raise ValueError("Image motion disagrees with measured robot motion; check camera/target")
    if previous_error - predicted_error > 4.0 and previous_error - error < 1.0:
        raise ValueError("Target did not respond to XY correction; check for stale frames or wrong target")


def pose_dict(pose):
    return {"x_m": pose.x, "y_m": pose.y, "z_m": pose.z,
            "theta_x_deg": pose.theta_x, "theta_y_deg": pose.theta_y,
            "theta_z_deg": pose.theta_z}


def check_pose(pose, reference):
    dz = abs(pose["z_m"] - reference["z_m"]) * 1000.0
    angles = [abs((pose[k] - reference[k] + 180.0) % 360.0 - 180.0)
              for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg")]
    if dz > 3.0 or max(angles) > 1.0:
        raise ValueError(f"Z/orientation changed: dz={dz:.2f} mm, angle={max(angles):.3f} deg")


class CameraFeed:
    """Continuously drain frames, including while robot RPCs are pending."""
    def __init__(self, camera):
        self.camera = camera
        self.latest = None
        self.failure = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.done.is_set():
                frame, stamp = self.camera.read()
                self.latest = (frame, stamp)
        except Exception as exc:
            self.failure = exc

    def read(self):
        if self.failure is not None:
            raise ValueError(f"Camera failed: {self.failure}")
        if self.latest is None:
            return None
        frame, stamp = self.latest
        if time.monotonic() - stamp["received_monotonic_s"] > 0.75:
            raise ValueError("Camera frames stopped arriving")
        return frame.copy(), stamp

    def close(self):
        self.done.set()
        self.thread.join(timeout=2)
        if not self.thread.is_alive():
            self.camera.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, default=2)
    parser.add_argument("--profile", type=Path, default=ROOT / "config/camera_wrist_c920.json")
    parser.add_argument("--hsv-config", type=Path,
                        default=ROOT / "config/hsv_wrist_c920_current_profile_candidate.json")
    parser.add_argument("--local-xy", type=Path,
                        default=ROOT / "config/wrist_local_xy_red_02_candidate.json")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red")
    parser.add_argument("--backend", default="dshow", choices=("dshow", "msmf", "v4l2", "auto"))
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--anchor-report", type=Path,
                        help="reuse aligned_anchor from a prior report ONLY if rack/tube stayed fixed")
    parser.add_argument("--min-target-area-px", type=float, default=500.0,
                        help="tracking-only size filter; saved HSV thresholds are preserved")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    local = json.loads(args.local_xy.read_text(encoding="utf-8"))
    profile = load_profile(args.profile)
    vision = load_vision_config(args.hsv_config)
    if local.get("status") != "validated_candidate" or local["hsv_config_id"] != vision.identifier:
        parser.error("Local XY map and HSV configuration must match and pass validation")
    if local["camera_profile"] != profile:
        parser.error("Camera profile differs from the local XY capture")
    if local["requested_color"] != args.color:
        parser.error("Use the color recorded in the local XY map")
    if not np.isfinite(args.min_target_area_px) or args.min_target_area_px <= 0:
        parser.error("Minimum target area must be positive and finite")
    reused_anchor = None
    if args.anchor_report:
        previous_report = json.loads(args.anchor_report.read_text(encoding="utf-8"))
        if previous_report.get("camera_profile") != profile or not previous_report.get("aligned_anchor"):
            parser.error("Anchor report must contain an aligned pose from this camera profile")
        reused_anchor = previous_report["aligned_anchor"]
        if not all(np.isfinite(reused_anchor[k]) for k in
                   ("x_m", "y_m", "z_m", "theta_x_deg", "theta_y_deg", "theta_z_deg")):
            parser.error("Anchor pose contains invalid values")
    matrix = np.asarray(local["pixel_to_base_xy_m_per_px"], float)
    reference_px = np.asarray(profile["image_size_px"], float) / 2.0
    output = args.output_dir or ROOT / "outputs" / (
        "wrist_autocenter_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if output.exists():
        parser.error("Output directory exists; choose a new path")

    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.messages import Base_pb2, Session_pb2

    password = os.environ.get("KINOVA_PASSWORD")
    if password is None:
        password = getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    camera = None
    feed = None
    base = None
    session_open = False
    motion_active = False
    handle = None
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda e: print(f"Kortex: {e}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    report = {"status": "opened", "steps": [], "descent_commanded": False,
              "camera_profile": profile, "local_xy": str(args.local_xy),
              "hsv_config": str(args.hsv_config), "hsv_config_id": vision.identifier,
              "min_target_area_px": args.min_target_area_px,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    window = "Wrist automatic centering | A aligned anchor | C center | Q stop"
    try:
        camera = PhysicalCamera(args.source, profile, backend=args.backend)
        validate_hsv_profile(vision, profile, camera.metadata())
        feed = CameraFeed(camera)
        transport.connect(args.ip, 10000)
        session = Session_pb2.CreateSessionInfo()
        session.username, session.password = args.username, password
        session.session_inactivity_timeout = 60_000
        session.connection_inactivity_timeout = 2_000
        sessions.CreateSession(session)
        session_open = True
        base = BaseClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError("Expected a six-axis robot")
        output.mkdir(parents=True)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 960, 540)
        print(f"Output: {output}", flush=True)
        print(f"HSV: {args.hsv_config} (id {vision.identifier})", flush=True)
        print("A: record current tip-over-tube hover. Keep rack fixed; move robot roughly until target is fully visible.")
        print("C: automatic fine centering (requires --execute). Q/Esc: stop and quit.")
        anchor = reused_anchor
        if anchor is not None:
            report["aligned_anchor"] = anchor
            report["anchor_source_report"] = str(args.anchor_report)
            print("Reused aligned anchor; rack and tube must have stayed fixed since that capture.", flush=True)
            write_json(output / "report.json", report)
        selection = {"click": None, "expected": None, "area": None, "busy": False}

        def mouse(event_type, x, y, flags, userdata):
            if event_type == cv2.EVENT_LBUTTONDOWN and not selection["busy"]:
                selection.update(click=(x, y), expected=None, area=None)

        cv2.setMouseCallback(window, mouse)
        print("Click the colored tube region to select it when other red objects are present.")
        banner = "A records aligned hover; C centers visible target"
        finished = threading.Event()
        event = {}

        def notification(message):
            if message.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                event["value"] = message.action_event
                finished.set()

        handle = base.OnNotificationActionTopic(notification, Base_pb2.NotificationOptions())

        def choose(observations):
            return select_target(observations, args.color, profile["image_size_px"],
                                 min_area=args.min_target_area_px, click=selection["click"],
                                 expected=selection["expected"], expected_area=selection["area"])

        def display():
            item = feed.read()
            if item is None:
                cv2.waitKey(10)
                return None
            frame, stamp = item
            observations = vision.observe(frame, camera="wrist", timestamp_s=time.monotonic())
            view = frame.copy()
            eligible = target_candidates(observations, args.color, profile["image_size_px"], args.min_target_area_px)
            for item in eligible:
                x, y, w, h = item.bbox_px
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 180, 255), 2)
            try:
                selected = choose(observations)
                readout = annotate_centering(view, [selected], args.color)
                x, y, w, h = selected.bbox_px
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 255), 3)
            except ValueError:
                readout = annotate_centering(view, [], args.color)
            cv2.putText(view, f"{len(eligible)} eligible targets | click tube to select | HSV {vision.identifier}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 220, 255), 2)
            cv2.putText(view, banner, (10, view.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 220, 255), 2)
            cv2.imshow(window, view)
            key = cv2.waitKey(10) & 0xff
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
            if key in (ord("A"), ord("C")):
                key += ord("a") - ord("A")
            return key, frame, stamp, observations, readout

        def settled_sample(after_time):
            samples, last_number = [], -1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                shown = display()
                if shown is None:
                    continue
                _, frame, stamp, observations, _ = shown
                if (stamp["received_monotonic_s"] < after_time
                        or stamp["frame_number"] == last_number):
                    continue
                last_number = stamp["frame_number"]
                selected = choose(observations)
                selection.update(click=None, expected=np.asarray(selected.image_center_px, float),
                                 area=selected.area_px)
                samples.append(np.asarray(selected.image_center_px, float))
                if len(samples) >= 5:
                    points = np.asarray(samples[-5:])
                    middle = np.median(points, axis=0)
                    if np.max(np.linalg.norm(points - middle, axis=1)) <= 3.0:
                        return middle, frame, stamp
            raise ValueError("No stable target across five fresh frames")

        def move_xy(target):
            nonlocal motion_active
            command = Base_pb2.ConstrainedPose()
            for field, key in (("x", "x_m"), ("y", "y_m"), ("z", "z_m"),
                               ("theta_x", "theta_x_deg"), ("theta_y", "theta_y_deg"),
                               ("theta_z", "theta_z_deg")):
                setattr(command.target_pose, field, target[key])
            command.constraint.speed.translation = 0.01
            command.constraint.speed.orientation = 5.0
            finished.clear()
            event.clear()
            motion_active = True
            base.PlayCartesianTrajectory(command)
            deadline = time.monotonic() + 10.0
            while not finished.is_set():
                display()
                if time.monotonic() > deadline:
                    raise TimeoutError("XY correction timed out")
            if event.get("value") != Base_pb2.ACTION_END:
                raise ValueError("Robot aborted the XY correction")
            motion_active = False

        while True:
            shown = display()
            if shown is None:
                continue
            key, frame, stamp, observations, _ = shown
            if key == ord("a"):
                selection.update(click=None, expected=None, area=None)
                anchor = pose_dict(base.GetMeasuredCartesianPose())
                report["aligned_anchor"] = anchor
                report["aligned_frame_timestamp"] = stamp
                if not cv2.imwrite(str(output / "aligned_wrist.png"), frame):
                    raise ValueError("Could not save anchor image")
                write_json(output / "report.json", report)
                print("Aligned anchor saved:", json.dumps(anchor), flush=True)
                banner = "Anchor saved. Keep rack fixed; get target roughly visible, then C"
            if key != ord("c"):
                continue
            if not args.execute:
                print("Preview mode: restart with --execute to enable C.", flush=True)
                continue
            try:
                selected = choose(observations)
            except ValueError as exc:
                banner = str(exc)
                print(banner, flush=True)
                continue
            selection.update(click=None, expected=np.asarray(selected.image_center_px, float),
                             area=selected.area_px, busy=True)
            start = pose_dict(base.GetMeasuredCartesianPose())
            if anchor is not None:
                check_pose(start, anchor)
            hold = start
            report.update(status="centering", centering_start=start)
            total_travel = 0.0
            previous = None
            completed = False
            for iteration in range(60):
                banner = f"AUTO CENTER {iteration + 1}/60 | Q stops | max step 3 mm"
                centroid, sample_frame, sample_stamp = settled_sample(time.monotonic() + 0.8)
                current = pose_dict(base.GetMeasuredCartesianPose())
                check_pose(current, hold)
                error_px = float(np.linalg.norm(reference_px - centroid))
                row = {"centroid_px": centroid.tolist(), "error_px": error_px,
                       "pose": current, "timestamp": sample_stamp}
                report["steps"].append(row)
                write_json(output / "report.json", report)
                print(f"Step {iteration}: centroid={centroid.tolist()}, error={error_px:.1f}px", flush=True)
                if previous is not None:
                    actual_delta = np.array([current[k] - previous["pose"][k] for k in ("x_m", "y_m")])
                    check_feedback(matrix, reference_px, previous["centroid"], centroid, actual_delta)
                if error_px <= 5.0:
                    report.update(status="centered", centered_pose=current,
                                  centered_centroid_px=centroid.tolist())
                    if not cv2.imwrite(str(output / "centered_wrist.png"), sample_frame):
                        raise ValueError("Could not save centered frame")
                    if anchor is not None:
                        candidate = {
                            "schema_version": 1,
                            "scope": "hybrid_centered_wrist_observation_to_tip_xy_candidate",
                            "status": "supervised_trial_candidate",
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "source_report": str(output / "report.json"),
                            "method": "Measured aligned hover minus automatically image-centered hover",
                            "reference_tool_pose_kortex": current,
                            "manually_aligned_tool_pose_kortex": anchor,
                            "reference_pixel_xy": reference_px.tolist(),
                            "measured_centered_centroid_px": centroid.tolist(),
                            "centered_observation_to_tip_aligned_base_xy_m": [
                                anchor[k] - current[k] for k in ("x_m", "y_m")],
                            "requested_color": args.color,
                            "camera_profile": profile,
                            "hsv_config_id": vision.identifier,
                            "local_xy_calibration": str(args.local_xy),
                            "max_allowed_offset_residual_mm": 4.0,
                            "offset_residual_max_mm": None,
                            "robot_motion_authorized": False,
                            "limitations": ["One pair; insertion accuracy unverified.",
                                            "Rack must remain fixed during the paired capture."]}
                        write_json(output / "offset_candidate.json", candidate)
                        print(f"Offset candidate saved: {output / 'offset_candidate.json'}", flush=True)
                        print("Measured offset (mm):", [round(v * 1000, 3) for v in
                              candidate["centered_observation_to_tip_aligned_base_xy_m"]], flush=True)
                        print('Next hover test command (from this centered pose):\n'
                              f'python scripts/move_hybrid_offset.py --calibration "{output / "offset_candidate.json"}" --execute',
                              flush=True)
                    banner = "CENTERED. Offset saved if A was recorded. Q quits; robot stays here."
                    completed = True
                    break
                step = correction_xy(matrix, centroid, reference_px,
                                     max_step_m=0.001 if previous is None else 0.003)
                target = dict(hold)
                target["x_m"] = current["x_m"] + float(step[0])
                target["y_m"] = current["y_m"] + float(step[1])
                total_travel += float(np.linalg.norm(step))
                distance = math.hypot(target["x_m"] - start["x_m"], target["y_m"] - start["y_m"])
                if total_travel > 0.15 or distance > 0.06:
                    raise ValueError("Automatic centering travel limit reached")
                row["commanded_xy_step_m"] = step.tolist()
                write_json(output / "report.json", report)
                previous = {"pose": current, "centroid": centroid, "error": error_px}
                selection["expected"] = centroid + np.linalg.solve(matrix, step)
                move_xy(target)
            if not completed:
                raise ValueError("Centering did not converge within 60 steps")
            write_json(output / "report.json", report)
            selection["busy"] = False
    except KeyboardInterrupt:
        if report["status"] != "centered":
            report["status"] = "stopped_by_operator"
        print("Stopped.", flush=True)
    except Exception as exc:
        report.update(status="failed", reason=str(exc))
        if feed is not None and feed.latest is not None and output.exists():
            frame, stamp = feed.latest
            cv2.imwrite(str(output / "failure_wrist.png"), frame)
            detections = vision.observe(frame, camera="wrist", timestamp_s=time.monotonic())
            report["failure_detections"] = [{"color": o.color, "area_px": o.area_px,
                "centroid_px": list(o.image_center_px), "bbox_px": list(o.bbox_px),
                "confidence": o.confidence} for o in detections]
        print(f"Automatic centering stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        if motion_active and base is not None:
            try:
                base.Stop()
            except Exception as exc:
                print(f"Stop RPC failed: {exc}; use physical stop.", file=sys.stderr)
        if handle is not None:
            try:
                base.Unsubscribe(handle)
            except Exception:
                pass
        if output.exists():
            write_json(output / "report.json", report)
        if feed is not None:
            feed.close()
        elif camera is not None:
            camera.close()
        cv2.destroyAllWindows()
        if session_open:
            try:
                sessions.CloseSession()
            except Exception:
                pass
        transport.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
