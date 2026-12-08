"""RGB-targeted aspiration/transfer/blowout, assuming adequately full tubes.

Allowed online inputs: RGB camera images, fixed geometry/calibration, robot FK,
joint state and motor encoder. Liquid height/volume, object truth and depth are
never read. Actual delivered amounts belong only to the caller's later oracle.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import specs as S
from .color_alignment import _vertical_target, observe_ring, settle_robot
from .labware_pose import annotate_frames, estimate_labware, load_pose_policy
from .pipette_actuator import SimulatedPipetteActuator
from .autonomy import source_cycle
from .transfer_motion import insertion_collision_model
from .work_observation import ROOT, WorkMotionError, execute_work_trajectory, plan_work_trajectory, work_goal


def load_transfer_settings(path=None):
    settings = json.loads(Path(path or ROOT / "config/sensor_transfer.json").read_text(encoding="utf-8"))
    positive = ("volume_ul", "insertion_depth_m", "collar_clearance_m", "insertion_speed_m_s", "withdrawal_speed_m_s",
                "travel_clearance_m", "dish_observation_clearance_m", "dispense_height_above_floor_m", "collision_margin_m",
                "max_dish_tilt_deg", "max_fresh_pose_shift_m", "pose_spread_m", "press_speed_m_s", "aspirate_speed_m_s",
                "blowout_speed_m_s", "motor_settle_tolerance_m", "motor_settle_timeout_s", "liquid_dwell_s")
    if settings.get("schema_version") != 1 or any(not np.isfinite(settings[k]) or settings[k] <= 0 for k in positive):
        raise ValueError("Transfer settings require finite positive values and schema 1")
    if type(settings["stable_frames"]) is not int or settings["stable_frames"] < 2:
        raise ValueError("Require at least two stable dish observations")
    if settings["insertion_depth_m"] > S.TIP_LENGTH-S.TIP_COLLAR_HEIGHT-settings["collar_clearance_m"]+1e-9:
        raise ValueError("Insertion exceeds the modeled usable tip length/collar clearance")
    if settings["volume_ul"] > S.PIPETTE_VOLUME_UL or settings["dispense_height_above_floor_m"] >= S.DISH.depth:
        raise ValueError("Dose or dispense height exceeds model limits")
    return settings


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def _image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path}")


def run_sensor_transfer(sim, *, color, alignment, geometry, rack_pose, dish_pose, side_calibration,
                        work_settings, alignment_settings, settings, vision, output_dir,
                        on_step=None, on_target=None, on_phase=None, actuator=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status="starting_transfer", color=color, assumptions=["source adequately full", "labware stationary", "fixed model geometry and provisional motor calibration"],
                  settings=settings, motions=[], observations=[], phases=[], commanded_volume_ul=settings["volume_ul"],
                  note="No liquid height/volume/depth is used online. Dose is a motor command; actual transfer is evaluated afterward.")
    motor = actuator or SimulatedPipetteActuator(sim, settings, on_step)
    rack = np.asarray(work_goal(rack_pose, work_settings)["T_base_from_rack_level"])
    dish = np.asarray(dish_pose)
    if alignment.get("status") != "aligned_over_color":
        raise WorkMotionError("Transfer requires a verified color alignment")
    source = alignment["final_target"]

    def phase(name):
        report["phases"].append(dict(name=name, simulation_time_s=float(sim.data.time)))
        if on_phase:
            on_phase(name)

    def collision_factory(geometry, rack_pose, dish_pose, padding, robot_qpos):
        return insertion_collision_model(geometry, rack_pose, dish_pose, padding, robot_qpos,
            source_center_base_m=source["position_base_m"], source_opening=source["nearest_opening"], margin_m=settings["collision_margin_m"])

    def move(position, name, *, path_mode="checked_clearance", speed=None, keep_heading=False):
        pose = _vertical_target(position)
        if keep_heading:
            current = sim.coordinate_frames().resolve(to_frame="base", from_frame="tcp").matrix
            heading = float(np.arctan2(current[1, 0], current[0, 0]))
            c, s = np.cos(heading), np.sin(heading)
            pose[:3, :3] = [[c, s, 0.], [s, -c, 0.], [0., 0., -1.]]
        profile = dict(work_settings)
        if speed:
            profile["cartesian_speed_m_s"] = speed
        if path_mode == "vertical":
            profile["max_tracking_error_m"] = min(profile["max_tracking_error_m"], .006)
            profile["max_lateral_tracking_error_m"] = .002
            profile["max_tracking_orientation_error_deg"] = min(profile["max_tracking_orientation_error_deg"], .5)
        trajectory = plan_work_trajectory(geometry, rack, dish, sim.data.qpos.copy(), profile, sim.control_dt,
            T_base_from_tcp_target=pose, goal_name=name, path_mode=path_mode, collision_model_factory=collision_factory)
        _save(output_dir / f"trajectory_{name}.json", trajectory)
        result = execute_work_trajectory(sim, trajectory, profile, on_step=on_step)
        report["motions"].append(dict(name=name, execution=result))

    def step_frames():
        for _ in range(max(1, int(np.ceil(alignment_settings["frame_interval_s"]/sim.control_dt)))):
            sim.step()
            if on_step:
                on_step()

    def fresh_dish(camera, label):
        settle_robot(sim, alignment_settings, on_step)
        poses = []
        for index in range(settings["stable_frames"]):
            if index:
                step_frames()
            calibration = dict(side_calibration)
            if camera == "wrist":
                mount = sim.coordinate_frames().resolve(to_frame="base", from_frame="wrist_camera")
                height = side_calibration["image_size_px"][1]
                width = side_calibration["image_size_px"][0]
                focal = height/(2*np.tan(np.radians(sim.model.cam_fovy[sim.model.camera("wrist").id])/2))
                calibration.update(camera="wrist", camera_frame="wrist_camera", camera_matrix=[[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]],
                                   T_base_from_camera=mount.matrix.tolist(), provenance="Exposure-matched robot FK and fixed simulation wrist mount")
            rgb = sim.render(camera, *calibration["image_size_px"])
            result = estimate_labware(rgb, calibration, geometry, load_pose_policy())
            obj = result["objects"]["dish"]
            _image(output_dir / f"{label}_{index}_rgb.png", rgb)
            _image(output_dir / f"{label}_{index}_axes.png", annotate_frames(rgb, result, calibration))
            report["observations"].append(dict(name=f"{label}_{index}", camera=camera, simulation_time_s=float(sim.data.time), calibration=calibration, prediction=result))
            if not obj["valid"] or obj["T_base_from_object"] is None:
                raise WorkMotionError(f"Fresh {camera} dish tag rejected: {obj['status']}")
            pose = np.asarray(obj["T_base_from_object"])
            if np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1))) > settings["max_dish_tilt_deg"]:
                raise WorkMotionError("Dish observation violates the bench-level consistency limit")
            poses.append(pose)
        positions = np.array([p[:3, 3] for p in poses])
        if np.max(np.linalg.norm(positions-positions[-1], axis=1)) > settings["pose_spread_m"]:
            raise WorkMotionError("Dish observations are not stable")
        if np.linalg.norm(positions[-1]-dish[:3, 3]) > settings["max_fresh_pose_shift_m"]:
            raise WorkMotionError("Dish observation jumped beyond the configured consistency limit")
        return poses[-1]

    try:
        phase("verify_source_rgb")
        settle_robot(sim, alignment_settings, on_step)
        rgb, observed = observe_ring(sim, color, rack, work_settings["modeled_rim_above_rack_m"], vision, alignment_settings)
        _image(output_dir / "source_before_insertion_rgb.png", rgb)
        _save(output_dir / "source_before_insertion.json", observed)
        if (not observed["valid"] or observed["selected"]["nearest_opening"] != source["nearest_opening"]
                or np.linalg.norm(np.asarray(observed["selected"]["position_base_m"])-source["position_base_m"]) > alignment_settings["max_centroid_spread_m"]):
            raise WorkMotionError("Requested source ring could not be freshly confirmed")
        source = observed["selected"]
        point = np.asarray(source["position_base_m"])
        class SourceMotor:
            def prepare(self):
                motor.prepare(settings["volume_ul"])
            def aspirate(self):
                motor.aspirate()
            def wait(self, seconds):
                motor.wait(seconds)
        source_cycle(SourceMotor(),
            insert=lambda: move(point-[0., 0., settings["insertion_depth_m"]], "source_insert", path_mode="vertical", speed=settings["insertion_speed_m_s"], keep_heading=True),
            withdraw=lambda: move(point+[0., 0., settings["travel_clearance_m"]], "source_withdraw", path_mode="vertical", speed=settings["withdrawal_speed_m_s"], keep_heading=True),
            phase=phase, dwell_s=settings["liquid_dwell_s"])
        phase("refresh_side_dish_rgb")
        dish = fresh_dish("side", "side_dish")
        phase("transfer_to_dish_observation")
        view = dish[:3, 3] + [0., 0., S.DISH.depth+settings["dish_observation_clearance_m"]]
        move(view, "dish_observation")
        phase("refine_dish_from_wrist_rgb")
        dish = fresh_dish("wrist", "wrist_dish")
        report["T_base_from_dish_refined_rgb"] = dish.tolist()
        if on_target:
            on_target(dict(color="dish", position_base_m=dish[:3, 3].tolist()))
        # Center over the refined dish at the present observation height first;
        # no unnecessary lift, then a strictly vertical descent into the dish.
        current = sim.coordinate_frames().resolve(to_frame="base", from_frame="tcp").matrix[:3, 3]
        center = np.array([*dish[:2, 3], current[2]])
        move(center, "dish_center")
        phase("lower_for_blowout")
        dispense = dish[:3, 3] + [0., 0., settings["dispense_height_above_floor_m"]]
        move(dispense, "dish_lower", path_mode="vertical", speed=settings["insertion_speed_m_s"], keep_heading=True)
        phase("dispense_and_blowout_motor_command")
        motor.blowout()
        motor.wait(settings["liquid_dwell_s"])
        phase("withdraw_with_plunger_held")
        move(dish[:3, 3]+[0., 0., S.DISH.depth+settings["travel_clearance_m"]], "dish_withdraw",
             path_mode="vertical", speed=settings["withdrawal_speed_m_s"], keep_heading=True)
        phase("reset_pipette_in_air")
        motor.reset_in_air()
        report["status"] = "transfer_commands_completed"
    except WorkMotionError as exc:
        report.update(status="transfer_rejected", reason=str(exc))
        sim.set_arm_targets(sim.arm_q)
    finally:
        report["motor_commands"] = motor.commands
        _save(output_dir / "sensor_transfer.json", report)
    return report
