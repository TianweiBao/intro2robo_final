"""Simulation adapter for stop-and-look RGB ring targeting; stops at hover.

This module may read robot joints/FK and render RGB. It never reads fixture poses,
tube identities/colors/slots, segmentation, depth or collision truth. Evaluation
belongs to the calling script after this routine returns.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .color_targeting import annotate_ring, find_color_ring
from .ik import default_heading
from .transforms import RigidTransform, make_transform_matrix
from .work_observation import WorkMotionError, execute_work_trajectory, plan_work_trajectory, work_goal


def _save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def _save_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path}")


def _vertical_target(position):
    """Keep the pipette down, using the existing Kinova tangential heading rule."""
    heading = default_heading(position)
    c, s = np.cos(heading), np.sin(heading)
    return make_transform_matrix([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]], position)


def settle_robot(sim, settings, on_step=None):
    """Require sustained low observed arm velocity before image acquisition."""
    dwell, elapsed = 0., 0.
    while elapsed < settings["settle_timeout_s"]:
        sim.step()
        if on_step:
            try:
                on_step()
            except WorkMotionError:
                sim.set_arm_targets(sim.arm_q)
                raise
        elapsed += sim.control_dt
        slow = np.max(np.abs(sim.data.qvel[sim.arm_dadr])) <= settings["settle_joint_speed_rad_s"]
        dwell = dwell + sim.control_dt if slow else 0.
        if dwell >= settings["settle_dwell_s"]:
            return
    sim.set_arm_targets(sim.arm_q)
    raise WorkMotionError("Robot did not settle before wrist capture")


def observe_ring(sim, color, rack_level, rim_offset, vision, settings):
    """Exposure-matched wrist RGB + calibrated camera mount + robot FK only."""
    width, height = 1280, 720
    rgb = sim.render("wrist", width, height)
    graph = sim.coordinate_frames()
    camera = graph.resolve(to_frame="base", from_frame="wrist_camera")
    tcp = graph.resolve(to_frame="base", from_frame="tcp")
    fovy = sim.model.cam_fovy[sim.model.camera("wrist").id]
    focal = height/(2*np.tan(np.radians(fovy)/2))
    matrix = [[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]]
    result = find_color_ring(rgb, color, matrix, np.zeros(5), camera.matrix, rack_level, rim_offset, vision, settings)
    result.update(simulation_time_s=float(sim.data.time), camera_matrix=matrix, distortion_coefficients=[0.]*5,
                  T_base_from_wrist_camera=camera.to_dict(), T_base_from_tcp=tcp.to_dict())
    if result["valid"]:
        centroid = RigidTransform("base", "centroid", result["selected"]["T_base_from_centroid"]["matrix"])
        result["selected"]["T_tcp_from_centroid"] = (tcp.inverse() @ centroid).to_dict()
    return rgb, result


def align_over_color(sim, *, color, geometry, rack_pose, dish_pose, work_settings, settings,
                     vision, output_dir, on_step=None, on_target=None):
    """Search known observation offsets, align above a measured ring, re-observe.

    Every move is preflighted by the existing estimated-scene motion helper.
    Final success requires fresh, stable RGB ring evidence and robot FK showing
    <= configured lateral error. All distances are relative to estimates, not truth.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    goal = work_goal(rack_pose, work_settings)
    rack = np.asarray(goal["T_base_from_rack_level"])
    tcp_work = np.asarray(goal["T_base_from_tcp_work"])
    rim_offset = work_settings["modeled_rim_above_rack_m"]
    if settings["hover_clearance_m"] <= work_settings["obstacle_padding_m"] + work_settings["arrival_tolerance_m"]:
        raise ValueError("Hover must exceed padded obstacle top plus arrival tolerance")
    report = dict(status="searching", color=color, settings=settings, vision_config_id=vision.identifier,
                  observations=[], motions=[], scan_skipped=[],
                  note="RGB ring center with estimated horizontal rim-plane depth; assigned rack axes; no insertion or aspiration")

    def move(pose, name):
        trajectory = plan_work_trajectory(geometry, rack, dish_pose, sim.data.qpos.copy(), work_settings,
                                          sim.control_dt, T_base_from_tcp_target=pose, goal_name=name, path_mode="above_rack")
        _save_json(output_dir / f"trajectory_{name}.json", trajectory)
        execution = execute_work_trajectory(sim, trajectory, work_settings, on_step=on_step)
        report["motions"].append(dict(name=name, execution=execution))

    def observe_stable(name):
        settle_robot(sim, settings, on_step)
        frames = []
        for index in range(settings["stable_frames"]):
            if index:
                for _ in range(max(1, int(np.ceil(settings["frame_interval_s"]/sim.control_dt)))):
                    sim.step()
                    if on_step:
                        try:
                            on_step()
                        except WorkMotionError:
                            sim.set_arm_targets(sim.arm_q)
                            raise
            rgb, result = observe_ring(sim, color, rack, rim_offset, vision, settings)
            stem = f"{name}_{index:02}"
            _save_rgb(output_dir / f"{stem}_rgb.png", rgb)
            _save_rgb(output_dir / f"{stem}_centroid.png", annotate_ring(rgb, result))
            result["image_stem"] = stem
            report["observations"].append(result)
            frames.append(result)
        if any(frame["reason"] == "ambiguous_same_color_rings" for frame in frames):
            raise WorkMotionError("Multiple same-color rings: refusing to choose one")
        if not all(frame["valid"] for frame in frames):
            return None
        positions = np.array([frame["selected"]["position_base_m"] for frame in frames])
        if (np.max(np.linalg.norm(positions-positions[-1], axis=1)) > settings["max_centroid_spread_m"]
                or len({f["selected"]["nearest_opening"] for f in frames}) != 1):
            return None
        return frames[-1]

    try:
        observed = None
        for index, offset in enumerate(settings["scan_offsets_rack_xy_m"]):
            pose = _vertical_target(tcp_work[:3, 3] + rack[:3, :2] @ np.asarray(offset))
            if np.linalg.norm(pose[:3, 3]-np.asarray(sim.coordinate_frames().resolve(to_frame="base", from_frame="tcp").matrix)[:3, 3]) > .002:
                # Reject unreachable/colliding scan candidates before execution;
                # execution failures stop the entire task rather than continuing.
                try:
                    trajectory = plan_work_trajectory(geometry, rack, dish_pose, sim.data.qpos.copy(), work_settings,
                        sim.control_dt, T_base_from_tcp_target=pose, goal_name=f"scan_{index:02}", path_mode="above_rack")
                except WorkMotionError as exc:
                    report["scan_skipped"].append(dict(index=index, reason=str(exc)))
                    continue
                _save_json(output_dir / f"trajectory_scan_{index:02}.json", trajectory)
                execution = execute_work_trajectory(sim, trajectory, work_settings, on_step=on_step)
                report["motions"].append(dict(name=f"scan_{index:02}", execution=execution))
            observed = observe_stable(f"scan_{index:02}")
            if observed:
                break
        if observed is None:
            raise WorkMotionError("Requested ring not stably identified after all observation poses")
        initial = observed["selected"]
        report["initial_target"] = initial
        if on_target:
            on_target(dict(initial, color=color))
        for index in range(settings["max_refinements"]):
            target = np.asarray(observed["selected"]["position_base_m"])
            pose = _vertical_target(target + [0., 0., settings["hover_clearance_m"]])
            move(pose, f"color_hover_{index:02}")
            observed = observe_stable(f"verify_{index:02}")
            if observed is None:
                raise WorkMotionError("Ring could not be stably re-observed at hover; alignment unverified")
            selected = observed["selected"]
            if (selected["nearest_opening"] != initial["nearest_opening"]
                    or np.linalg.norm(np.asarray(selected["position_base_m"])-initial["position_base_m"]) > settings["max_target_displacement_m"]):
                raise WorkMotionError("Target changed opening or jumped after moving; refusing to retarget")
            if on_target:
                on_target(dict(selected, color=color))
            actual_tcp = np.asarray(observed["T_base_from_tcp"]["matrix"])[:3, 3]
            lateral = float(np.linalg.norm(actual_tcp[:2]-np.asarray(selected["position_base_m"])[:2]))
            clearance = float(actual_tcp[2]-selected["position_base_m"][2])
            report.update(final_target=selected, lateral_error_to_observed_centroid_m=lateral,
                          clearance_above_estimated_rim_m=clearance)
            if (lateral <= settings["lateral_tolerance_m"]
                    and abs(clearance-settings["hover_clearance_m"]) <= work_settings["arrival_tolerance_m"]):
                report["status"] = "aligned_over_color"
                break
        else:
            raise WorkMotionError("Lateral alignment did not converge within the refinement limit")
    except WorkMotionError as exc:
        report.update(status="alignment_rejected", reason=str(exc))
        sim.set_arm_targets(sim.arm_q)
    finally:
        _save_json(output_dir / "color_alignment.json", report)
    return report
