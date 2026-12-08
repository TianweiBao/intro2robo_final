"""Seed a simulation, localize from RGB and move to WORK.

Optional --align-color searches wrist RGB for the requested ring and aligns at a
30 mm hover. --transfer continues with insertion, provisional simulated motor
commands, fresh RGB dish localization and blowout. No hardware is connected.
Targets use RGB estimates, fixed geometry/calibration and robot joints only;
source fill is assumed adequate and oracle scoring occurs after all motion.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.coordinate_frames import rack_opening_transforms
from pipette_sim.color_alignment import align_over_color
from pipette_sim.color_targeting import load_alignment_settings
from pipette_sim.sensor_transfer import load_transfer_settings, run_sensor_transfer
from pipette_sim.labware_pose import annotate_frames, estimate_labware, load_pose_policy, project
from pipette_sim.object_frames import load_object_frames
from pipette_sim.randomization import RandomizationConfig, randomize
from pipette_sim.sim import COLORS, PipetteSim
from pipette_sim.transforms import invert_transform_matrix, transform_points_matrix
from pipette_sim.vision_config import load_vision_config, SIM_CONFIG_PATH
from pipette_sim.work_observation import (WorkMotionError, execute_work_trajectory, fixture_estimates,
                                           load_work_settings, plan_work_trajectory)
from scripts.build_vision_geometry import export_calibration
from scripts.estimate_labware_frames import evaluate_prediction, write_image


class WorkCameraViews:
    """Two display-only RGB windows; live estimates never feed motion control."""

    windows = ("Side camera - ArUco identifiers", "Wrist camera")

    def __init__(self, sim, fps=5.):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Camera display FPS must be finite and positive")
        self.sim, self.period = sim, 1. / fps
        self.calibration = export_calibration()
        self.geometry, self.policy = load_object_frames(), load_pose_policy()
        self.last_update = -float("inf")
        self.closed = False
        self._displayed = False
        self._opened = []
        self.color_target = None
        self.last_event_poll = -float("inf")
        self.update_wall_time_s = 0.
        self.refresh_count = 0

    def __enter__(self):
        try:
            for window in self.windows:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                self._opened.append(window)
                cv2.resizeWindow(window, 800, 450)
        except cv2.error:
            self.close()
            raise
        return self

    def _windows_visible(self):
        try:
            return all(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1 for name in self.windows)
        except cv2.error:
            return False

    def update(self, force=False):
        started = time.perf_counter()
        try:
            return self._update(force)
        finally:
            self.update_wall_time_s += time.perf_counter()-started

    def _update(self, force=False):
        """Refresh at bounded wall-clock FPS and pump events on every call.

        False means Q/Esc or a closed camera window; the caller stops playback.
        Only RGB pixels, fixed geometry and declared calibration enter detection.
        """
        if self.closed:
            return False
        # Check before imshow(), which can recreate a window the user closed.
        if self._displayed and not self._windows_visible():
            self.closed = True
            return False
        now = time.monotonic()
        refreshed = force or now - self.last_update >= self.period
        if refreshed:
            width, height = self.calibration["image_size_px"]
            rgb = self.sim.render("side", width, height)
            prediction = estimate_labware(rgb, self.calibration, self.geometry, self.policy)
            # Reuse estimated axes/openings, without the saved-image footer.
            side = cv2.cvtColor(annotate_frames(rgb, prediction, self.calibration)[:height], cv2.COLOR_RGB2BGR)
            detections = prediction["pixel_detection"]["detections"]
            if detections:
                corners = [np.asarray(d["corners_px"], np.float32).reshape(1, 4, 2) for d in detections]
                ids = np.asarray([d["id"] for d in detections], np.int32).reshape(-1, 1)
                cv2.aruco.drawDetectedMarkers(side, corners, ids)
            panel = np.full((90, width, 3), 25, np.uint8)
            lines = [f"{name}: {obj['status']} | pose IDs {obj['contributing_ids']}" for name, obj in prediction["objects"].items()]
            lines.append("Live RGB display only | Q / Esc: close views and stop playback")
            for index, line in enumerate(lines):
                cv2.putText(panel, line, (10, 24*(index+1)), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv2.LINE_AA)
            wrist_rgb = self.sim.render("wrist", width, height)
            if self.color_target is not None:
                # Project the last stable RGB target using current robot FK.
                # This display overlay never supplies a control observation.
                graph = self.sim.coordinate_frames()
                mount = graph.resolve(to_frame="base", from_frame="wrist_camera").matrix
                point = transform_points_matrix(invert_transform_matrix(mount), self.color_target["position_base_m"])
                focal = height/(2*np.tan(np.radians(self.sim.model.cam_fovy[self.sim.model.camera("wrist").id])/2))
                matrix = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1.]])
                if point[2] > 0:
                    pixel = project([point], np.eye(4), matrix, np.zeros(5))[0]
                    if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
                        center = tuple(np.rint(pixel).astype(int))
                        cv2.drawMarker(wrist_rgb, center, (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
                        cv2.putText(wrist_rgb, self.color_target["color"]+" target (last stable RGB)",
                                    (max(4, center[0]-120), max(24, center[1]-16)), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 2)
            wrist = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR)
            cv2.imshow(self.windows[0], np.vstack((side, panel)))
            cv2.imshow(self.windows[1], wrist)
            self._displayed = True
            self.refresh_count += 1
            self.last_update = time.monotonic()
        # Pump desktop events at up to 30 Hz, including between camera frames.
        # Calling waitKey for every 20 ms physics tick adds substantial OS/GUI
        # overhead when simulation playback is unpaced.
        if refreshed or now-self.last_event_poll >= 1/30:
            # pollKey avoids Windows' minimum waitKey timer delay; older
            # backends keep the compatible event-pump fallback.
            key = (cv2.pollKey() if hasattr(cv2, "pollKey") else cv2.waitKey(1)) & 0xFF
            self.last_event_poll = time.monotonic()
            self.closed = key in (ord("q"), ord("Q"), 27) or not self._windows_visible()
        return not self.closed

    def close(self):
        self.closed = True
        for window in self._opened:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass  # The user may already have closed this window.
        self._opened.clear()

    def __exit__(self, *_):
        self.close()


def scene_settings(settings):
    """Reuse the scene generator; keep cameras, appearance and lighting fixed."""
    return RandomizationConfig(labware_xy=settings["scene_translation_xy_m"], labware_yaw_deg=settings["scene_yaw_deg"],
                               color_jitter=0., liquid_color_jitter=0., light_scale=(1., 1.), light_pos_jitter=0.,
                               side_cam_pos=0., side_cam_rot_deg=0., wrist_cam_pos=0., wrist_cam_rot_deg=0., fovy_jitter_deg=0.)


def capture_wrist(sim, output_dir, stem, T_base_from_rack_level, settings):
    """Capture pixels and exposure-matched robot FK; overlay EXPECTED openings.

    Image bounds do not prove visibility: no ring detection or occlusion inference
    is performed. These model projections use the RGB rack estimate, not truth.
    """
    width, height = 1280, 720
    rgb = sim.render("wrist", width, height)
    graph = sim.coordinate_frames()
    base_from_wrist = graph.resolve(to_frame="base", from_frame="wrist_camera").matrix
    wrist_from_rack = invert_transform_matrix(base_from_wrist) @ T_base_from_rack_level
    fovy = sim.model.cam_fovy[sim.model.camera("wrist").id]
    focal = height / (2*np.tan(np.radians(fovy)/2))
    matrix = np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])
    fixed = rack_opening_transforms()
    points = np.array([entry.matrix[:3, 3] + [0., 0., settings["modeled_rim_above_rack_m"]] for entry in fixed.values()])
    pixels = project(points, wrist_from_rack, matrix, np.zeros(5))
    depths = transform_points_matrix(wrist_from_rack, points)[:, 2]
    annotated, projections = rgb.copy(), {}
    margin = settings["view_margin_px"]
    for name, pixel, depth in zip(fixed, pixels, depths):
        opening = name.replace("T_rack_from_", "")
        inside = bool(depth > 0 and margin <= pixel[0] < width-margin and margin <= pixel[1] < height-margin)
        projections[opening] = dict(pixel_xy=pixel.tolist(), depth_m=float(depth), center_inside_image_margin=inside)
        if depth > 0 and 0 <= pixel[0] < width and 0 <= pixel[1] < height:
            xy = tuple(np.rint(pixel).astype(int))
            cv2.drawMarker(annotated, xy, (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(annotated, opening + " expected", (xy[0]+10, xy[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
    write_image(output_dir / f"{stem}_rgb.png", rgb)
    write_image(output_dir / f"{stem}_expected_openings.png", annotated)
    snapshot = dict(simulation_time_s=float(sim.data.time), image_size_px=[width, height], camera_matrix=matrix.tolist(),
                    distortion_coefficients=[0.]*5, scope="simulation_only", frame_graph=graph.to_dict(),
                    T_base_from_wrist_camera=base_from_wrist.tolist(),
                    T_base_from_tcp=graph.resolve(to_frame="base", from_frame="tcp").matrix.tolist(),
                    expected_openings=projections, note="Expected opening centers only; not detected rings, occupancy or visibility.")
    (output_dir / f"{stem}_frames.json").write_text(json.dumps(snapshot, indent=2)+"\n", encoding="utf-8")
    return snapshot


def run(sim, *, seed, color, settings, output_dir, plan_only=False, on_step=None, on_scene_ready=None,
        align_color=False, alignment_settings=None, vision=None, on_color_target=None,
        transfer=False, transfer_settings=None, on_phase=None):
    started = time.perf_counter()
    align_color = align_color or transfer
    if align_color and plan_only:
        raise ValueError("Color alignment requires wrist images at WORK; it cannot run with plan-only")
    if align_color:
        alignment_settings = alignment_settings or load_alignment_settings()
        if alignment_settings["hover_clearance_m"] <= settings["obstacle_padding_m"] + settings["arrival_tolerance_m"]:
            raise ValueError("Color hover must exceed obstacle padding plus arrival tolerance")
    if transfer:
        transfer_settings = transfer_settings or load_transfer_settings()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Scene setup is separate from observation/control. Do not pass generator
    # metadata (colors/slots/fixture poses) to the motion or perception pipeline.
    scene_cfg = scene_settings(settings)
    randomize(sim, np.random.default_rng(seed), scene_cfg, target_color=color)
    geometry, calibration, policy = load_object_frames(), export_calibration(), load_pose_policy()
    report = dict(seed=seed, requested_color=color, scope="simulation_only", status="initializing", settings=settings,
                  scene_randomization=asdict(scene_cfg), calibration=calibration,
                  align_color=align_color,
                  transfer=transfer,
                  note=("RGB-targeted transfer with adequate fill assumed and provisional simulation motor commands" if transfer else
                        "RGB color-centroid alignment; stop at hover without insertion/aspiration" if align_color else
                        "Color is recorded only. This milestone stops at WORK; no scanning, ring selection or aspiration."))
    prediction, trajectory, executed = None, None, False
    try:
        if on_scene_ready:
            on_scene_ready()
        rgb = sim.render("side", *calibration["image_size_px"])
        write_image(output_dir / "side_input_rgb.png", rgb)
        prediction = estimate_labware(rgb, calibration, geometry, policy)
        write_image(output_dir / "side_estimated_frames.png", annotate_frames(rgb, prediction, calibration))
        (output_dir / "rgb_estimates.json").write_text(json.dumps(prediction, indent=2)+"\n", encoding="utf-8")
        rack, dish = fixture_estimates(prediction)
        trajectory = plan_work_trajectory(geometry, rack, dish, sim.data.qpos.copy(), settings, dt=sim.control_dt)
        (output_dir / "joint_trajectory.json").write_text(json.dumps(trajectory, indent=2)+"\n", encoding="utf-8")
        report["plan"] = {key: value for key, value in trajectory.items() if key != "points"}
        level = np.asarray(trajectory["goal"]["T_base_from_rack_level"])
        capture_wrist(sim, output_dir, "wrist_before", level, settings)
        write_image(output_dir / "overview_before.png", sim.render("overview", 1280, 720))
        if plan_only:
            report["status"] = "planned_only"
        else:
            executed = True
            report["execution"] = execute_work_trajectory(sim, trajectory, settings, on_step=on_step)
            report["status"] = "reached_work"
            if align_color:
                capture_wrist(sim, output_dir, "wrist_work", level, settings)
                write_image(output_dir / "overview_work.png", sim.render("overview", 1280, 720))
                report["color_alignment"] = align_over_color(sim, color=color, geometry=geometry, rack_pose=rack,
                    dish_pose=dish, work_settings=settings, settings=alignment_settings,
                    vision=vision or load_vision_config(SIM_CONFIG_PATH), output_dir=output_dir / "alignment",
                    on_step=on_step, on_target=on_color_target)
                report["status"] = report["color_alignment"]["status"]
                if report["color_alignment"].get("reason"):
                    report["reason"] = report["color_alignment"]["reason"]
                if transfer and report["status"] == "aligned_over_color":
                    report["sensor_transfer"] = run_sensor_transfer(sim, color=color, alignment=report["color_alignment"],
                        geometry=geometry, rack_pose=rack, dish_pose=dish, side_calibration=calibration,
                        work_settings=settings, alignment_settings=alignment_settings, settings=transfer_settings,
                        vision=vision or load_vision_config(SIM_CONFIG_PATH), output_dir=output_dir / "transfer",
                        on_step=on_step, on_target=on_color_target, on_phase=on_phase)
                    report["status"] = report["sensor_transfer"]["status"]
                    if report["sensor_transfer"].get("reason"):
                        report["reason"] = report["sensor_transfer"]["reason"]
    except WorkMotionError as exc:
        report["status"] = "stopped_during_execution" if executed else "rejected_before_motion"
        report["reason"] = str(exc)
    finally:
        if trajectory is not None and not plan_only:
            stem = "wrist_transfer_complete" if report["status"] == "transfer_commands_completed" else "wrist_aligned" if report["status"] == "aligned_over_color" else "wrist_work" if report["status"] == "reached_work" else "wrist_at_stop"
            report["wrist_capture"] = capture_wrist(sim, output_dir, stem, np.asarray(trajectory["goal"]["T_base_from_rack_level"]), settings)
            write_image(output_dir / "overview_after.png", sim.render("overview", 1280, 720))
        # Evaluation boundary: first access to runtime fixture truth follows all
        # planning/execution. None of these scores change target/trajectory.
        if prediction is not None:
            report["evaluation_only"] = dict(pose=evaluate_prediction(sim, prediction, geometry), events=asdict(sim.events),
                                             final_contacts=sim.contacts(), computed_after_control_decision=True, motion_attempted=executed)
            if executed and trajectory is not None:
                definition = geometry["objects"]["rack"]
                body = sim.data.body(definition["model_body"])
                top_world = body.xpos + body.xmat.reshape(3, 3) @ np.array(definition["T_body_from_object"])[:3, 3]
                report["evaluation_only"]["tip_height_above_actual_rim_m"] = float(sim.tcp()[2]-top_world[2]-settings["modeled_rim_above_rack_m"])
            if align_color and report.get("color_alignment"):
                # Privileged oracle ONLY AFTER the RGB targeting routine returns.
                tube = next(name for name, value in sim.tube_colors.items() if value == color)
                floor, _ = sim.container_frame(tube)
                expected_world = np.array([*floor[:2], sim.rim_z(tube)])
                base = sim.data.body("base_link")
                base_from_world = invert_transform_matrix(np.vstack((np.column_stack((base.xmat.reshape(3, 3), base.xpos)), [0, 0, 0, 1])))
                truth = transform_points_matrix(base_from_world, expected_world)
                if transfer and report["color_alignment"]["status"] == "aligned_over_color":
                    # Evaluate the FK snapshot at alignment, not the final tip
                    # now over the dish. This snapshot is robot telemetry only.
                    actual = np.array(report["color_alignment"]["observations"][-1]["T_base_from_tcp"]["matrix"])[:3, 3]
                else:
                    actual = sim.coordinate_frames().resolve(to_frame="base", from_frame="tcp").matrix[:3, 3]
                lateral = float(np.linalg.norm(actual[:2]-truth[:2]))
                tolerance = report["color_alignment"]["settings"]["lateral_tolerance_m"]
                report["evaluation_only"]["color_target"] = dict(tube_identity_truth=tube,
                    opening_center_base_truth_m=truth.tolist(), tcp_position_base_m=actual.tolist(),
                    lateral_error_to_actual_color_m=lateral, tip_clearance_above_actual_color_rim_m=float(actual[2]-truth[2]),
                    lateral_tolerance_m=tolerance, passed_lateral_tolerance=lateral <= tolerance,
                    outcome=("correct_valid" if lateral <= tolerance else "wrong_valid") if report["color_alignment"]["status"] == "aligned_over_color" else "rejected")
            if transfer and report.get("sensor_transfer"):
                events = report["evaluation_only"]["events"]
                dose = transfer_settings["volume_ul"]
                delivered = float(sim.containers["dish"].volume)
                residual = float(sim.tip_volume)
                passed = (abs(events["aspirated_ul"]-dose) <= 1. and abs(delivered-dose) <= 1. and residual <= 1.
                          and events["wrong_source_ul"] <= 1e-6 and events["spilled_ul"] <= 1e-6
                          and all(events[key] == 0 for key in ("robot_collision_steps", "self_collision_steps", "tip_contact_steps")))
                report["evaluation_only"]["transfer"] = dict(commanded_volume_ul=dose, aspirated_ul=events["aspirated_ul"],
                    dish_final_volume_ul=delivered, tip_residual_ul=residual, passed=passed,
                    outcome=("correct_valid" if passed else "wrong_valid") if report["status"] == "transfer_commands_completed" else "rejected")
        report["timing"] = dict(wall_time_to_result_s=time.perf_counter()-started,
                               simulation_time_s=float(sim.data.time),
                               excludes="final viewer inspection after completion")
        (output_dir / "result.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        lines = ["# Simulation RGB-targeted pipette transfer" if transfer else "# Simulation WORK observation" if not align_color else "# Simulation color-centroid alignment", "", f"Status: **{report['status']}**. Seed: {seed}. Requested color: {color}" + (" (not selected yet)." if not align_color else "."), "",
                 ("Pipeline: side RGB -> WORK -> wrist RGB color alignment -> insertion/aspiration command -> fresh side/wrist RGB dish pose -> transfer/blowout -> withdraw/reset -> STOP." if transfer else
                  "Pipeline: side RGB -> independent rack/dish estimates -> level rack prior -> base-frame WORK -> full preflight -> MuJoCo joints -> wrist RGB -> STOP."),
                 "", "WORK tip clearance is measured above the estimated rim. Actual fixture scores are separate evaluation-only results.",
                 "Estimated opening crosses in wrist images are projections, not color/ring detections. They do not establish occupancy or lack of occlusion.", ""]
        lines += [f"Wall time to result: {report['timing']['wall_time_to_result_s']:.2f} s; simulation time: {report['timing']['simulation_time_s']:.2f} s. Final viewer inspection is excluded.", ""]
        if report.get("reason"):
            lines.append("Reason: " + report["reason"])
        if "execution" in report:
            execution = report["execution"]
            lines += [f"Arrival error to commanded WORK: {execution['arrival_error_to_command_m']*1000:.3f} mm.",
                      f"Peak TCP position tracking error: {execution['peak_tcp_tracking_error_m']*1000:.3f} mm.", "", "![Wrist at WORK](wrist_work_rgb.png)",
                      "", "![Estimated openings](wrist_work_expected_openings.png)", "", "![Robot after motion](overview_after.png)"]
        if report.get("color_alignment"):
            alignment = report["color_alignment"]
            lines += ["", "## Wrist color alignment", "", "WORK -> settled wrist RGB -> qualified ring centroid -> estimated rim plane -> base-frame hover -> fresh wrist verification -> STOP.",
                      "", f"Result: **{alignment['status']}**. " + ("The transfer stage continues below." if transfer else "No insertion or aspiration."), "", "[Complete observations, transforms and motions](alignment/color_alignment.json)"]
            if alignment.get("lateral_error_to_observed_centroid_m") is not None:
                lines += [f"Lateral error to the final RGB-estimated centroid: {alignment['lateral_error_to_observed_centroid_m']*1000:.3f} mm."]
            score = report.get("evaluation_only", {}).get("color_target")
            if score:
                lines += [f"Separate simulator oracle: **{score['outcome']}**, lateral error to actual {color} opening {score['lateral_error_to_actual_color_m']*1000:.3f} mm."]
            if alignment["observations"]:
                image = alignment["observations"][-1]["image_stem"]
                lines += ["", f"![Last wrist centroid observation](alignment/{image}_centroid.png)"]
        if report.get("sensor_transfer"):
            tr = report["sensor_transfer"]
            lines += ["", "## RGB-targeted aspiration and transfer", "", f"Command result: **{tr['status']}**.",
                      f"Commanded dose: {tr['commanded_volume_ul']:.1f} uL. Source fill is assumed adequate; liquid height is not perceived.",
                      "Fresh wrist RGB confirms the source ring; fresh side and wrist ArUco RGB refine the dish before descent.",
                      "The plunger adapter is provisional simulation motor control, separate from the future hardware motor.",
                      "[Phases, observations, trajectories and motor commands](transfer/sensor_transfer.json)"]
            score = report.get("evaluation_only", {}).get("transfer")
            if score:
                lines += [f"Separate simulator oracle: **{score['outcome']}**; aspirated {score['aspirated_ul']:.1f} uL, dish {score['dish_final_volume_ul']:.1f} uL, tip residual {score['tip_residual_ul']:.1f} uL."]
        (output_dir / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--color", choices=COLORS, default="red", help="requested ring color with --align-color/--transfer; otherwise records future intent only")
    parser.add_argument("--align-color", action="store_true", help="after WORK, scan wrist RGB if needed and align above the requested ring; stop at hover")
    parser.add_argument("--transfer", action="store_true", help="align color, insert usable tip, command aspiration, transfer and blowout using fresh RGB targets")
    parser.add_argument("--transfer-config", type=Path, default=ROOT / "config/sensor_transfer.json")
    parser.add_argument("--alignment-config", type=Path, default=ROOT / "config/color_alignment.json")
    parser.add_argument("--hsv-config", type=Path, default=SIM_CONFIG_PATH)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "work_observation.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "work_observation")
    parser.add_argument("--plan-only", action="store_true", help="save preflighted joint trajectory without moving")
    parser.add_argument("--viewer", action="store_true", help="open scene + live side/wrist RGB windows; keep views open at the final pose")
    parser.add_argument("--camera-fps", type=float, default=5., help="camera-window refresh rate with --viewer (default: 5; detection input resolution unchanged)")
    parser.add_argument("--playback-speed", type=float, default=1., help="simulation wall-clock playback: 1 paced, 2 twice real time, 0 unpaced; physics/control timestep unchanged")
    args = parser.parse_args()
    if not np.isfinite(args.camera_fps) or args.camera_fps <= 0:
        parser.error("--camera-fps must be finite and positive")
    if not np.isfinite(args.playback_speed) or args.playback_speed < 0 or 0 < args.playback_speed < .1:
        parser.error("--playback-speed must be 0 (unpaced) or at least 0.1")
    if (args.align_color or args.transfer) and args.plan_only:
        parser.error("Color/transfer modes need wrist images after reaching WORK and cannot be combined with --plan-only")
    args.align_color = args.align_color or args.transfer
    settings = load_work_settings(args.config)
    sim = PipetteSim()
    try:
        if args.viewer:
            import mujoco.viewer
            context = mujoco.viewer.launch_passive(sim.model, sim.data)
        else:
            context = nullcontext(None)
        with context as viewer:
            camera_context = WorkCameraViews(sim, args.camera_fps) if viewer else nullcontext(None)
            with camera_context as cameras:
                tick = time.monotonic()
                last_sync = -float("inf")
                def callback():
                    nonlocal tick, last_sync
                    if not viewer.is_running():
                        raise WorkMotionError("Viewer closed; stopped execution")
                    if time.monotonic()-last_sync >= 1/30:
                        viewer.sync()
                        last_sync = time.monotonic()
                    if not cameras.update():
                        raise WorkMotionError("Camera view closed; stopped execution")
                    if args.playback_speed:
                        time.sleep(max(0., sim.control_dt/args.playback_speed - (time.monotonic()-tick)))
                    tick = time.monotonic()
                report = run(sim, seed=args.seed, color=args.color, settings=settings, output_dir=args.output_dir,
                             plan_only=args.plan_only, on_step=callback if viewer else None,
                             on_scene_ready=callback if viewer else None, align_color=args.align_color,
                             alignment_settings=load_alignment_settings(args.alignment_config) if args.align_color else None,
                             vision=load_vision_config(args.hsv_config) if args.align_color else None,
                             on_color_target=(lambda target: setattr(cameras, "color_target", target)) if viewer else None,
                             transfer=args.transfer, transfer_settings=load_transfer_settings(args.transfer_config) if args.transfer else None,
                             on_phase=(lambda phase: print(f"Transfer: {phase}", flush=True)) if args.transfer else None)
                print(f"Completed result in {report['timing']['wall_time_to_result_s']:.1f} s wall time; {report['timing']['simulation_time_s']:.1f} s simulation time. Report: {args.output_dir / 'summary.md'}", flush=True)
                if cameras:
                    report["viewer_timing"] = dict(camera_update_wall_time_s=cameras.update_wall_time_s,
                        camera_refresh_count=cameras.refresh_count, requested_camera_fps=args.camera_fps,
                        playback_speed=args.playback_speed, physics_control_dt_s=sim.control_dt)
                    (args.output_dir / "result.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
                if viewer and not cameras.closed and viewer.is_running():
                    print(f"{report['status']}: views remain open; Q/Esc in either camera window or close a window to exit.", flush=True)
                    # Inspect the final state without stepping physics or issuing
                    # any further motion (also applies to plan-only/rejections).
                    while viewer.is_running() and cameras.update():
                        viewer.sync()
                        time.sleep(.02)
        print(report["status"] + (": " + report["reason"] if report.get("reason") else ""))
        if report.get("evaluation_only", {}).get("color_target"):
            score = report["evaluation_only"]["color_target"]
            print(f"Simulation evaluation: {score['outcome']}; lateral error {score['lateral_error_to_actual_color_m']*1000:.3f} mm")
        if report.get("evaluation_only", {}).get("transfer"):
            score = report["evaluation_only"]["transfer"]
            print(f"Transfer evaluation: {score['outcome']}; dish {score['dish_final_volume_ul']:.1f} uL; tip residual {score['tip_residual_ul']:.1f} uL")
        print(f"Report: {args.output_dir / 'summary.md'}")
        passed = report["status"] in ("reached_work", "planned_only", "aligned_over_color", "transfer_commands_completed")
        if report.get("evaluation_only", {}).get("color_target", {}).get("outcome") == "wrong_valid":
            passed = False  # Evaluation exit code only; never used to select/correct targets.
        if report.get("evaluation_only", {}).get("transfer", {}).get("outcome") == "wrong_valid":
            passed = False
        return 0 if passed else 2
    finally:
        sim.close()


if __name__ == "__main__":
    raise SystemExit(main())
