"""Plan and execute a simulation WORK observation trajectory, then stop.

Planning inputs: RGB-estimated fixture transforms, known robot/static geometry,
and observed robot joints. A PRIVATE collision scene replaces all movable fixture
collision geometry by inflated estimate-based boxes. Runtime fixture truth is not
an input. Execution uses existing MuJoCo joint position actuators, not ROS/MoveIt.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .ik import ARM_JOINTS, VerticalIK, default_heading
from .transforms import RigidTransform, make_transform_matrix, invert_transform_matrix
from . import specs as S
from .labware_pose import rotation_error_deg

ROOT = Path(__file__).resolve().parent.parent


class WorkMotionError(RuntimeError):
    pass


def fixture_estimates(prediction):
    """Require independent RGB rack AND dish poses; never substitute defaults."""
    poses = []
    for name in ("rack", "dish"):
        obj = prediction["objects"].get(name)
        if not obj or not obj["valid"] or obj.get("T_base_from_object") is None:
            raise WorkMotionError(f"No usable RGB {name} pose; motion rejected")
        poses.append(RigidTransform("base", name, obj["T_base_from_object"]).matrix)
    return tuple(poses)


def load_work_settings(path=None):
    data = json.loads(Path(path or ROOT / "config" / "work_observation.json").read_text(encoding="utf-8"))
    keys = ("work_tip_clearance_m", "modeled_rim_above_rack_m", "transit_lift_m", "cartesian_speed_m_s",
            "heading_speed_rad_s", "max_joint_velocity_rad_s", "max_joint_acceleration_rad_s2", "max_ik_joint_step_rad",
            "obstacle_padding_m", "max_estimated_rack_tilt_deg", "max_tracking_error_m", "arrival_tolerance_m", "settle_timeout_s",
            "max_tracking_orientation_error_deg", "arrival_orientation_tolerance_deg")
    if data.get("schema_version") != 1 or any(not np.isfinite(data[key]) or data[key] <= 0 for key in keys):
        raise ValueError("WORK settings must use schema 1 and finite positive motion parameters")
    if not np.isfinite(data.get("speed_multiplier", 1.)) or data.get("speed_multiplier", 1.) <= 0:
        raise ValueError("Speed multiplier must be finite and positive")
    for key, default in (("ik_position_tolerance_m", 2e-4), ("ik_rotation_tolerance_rad", 2e-3)):
        if not np.isfinite(data.get(key, default)) or data.get(key, default) <= 0:
            raise ValueError(f"Invalid {key}")
    if data["arrival_tolerance_m"] >= data["work_tip_clearance_m"] or data["obstacle_padding_m"] >= data["work_tip_clearance_m"]:
        raise ValueError("Arrival tolerance and obstacle padding must be smaller than WORK clearance")
    if (not np.isfinite(data["scene_translation_xy_m"]) or data["scene_translation_xy_m"] < 0
            or not np.isfinite(data["scene_yaw_deg"]) or data["scene_yaw_deg"] < 0
            or type(data["view_margin_px"]) is not int or data["view_margin_px"] < 0):
        raise ValueError("Scene ranges and image margin must be finite and nonnegative")
    return data


def work_goal(T_base_from_rack, settings):
    """Use the explicit level-rack prior, preserving image-estimated XYZ and yaw."""
    rack = RigidTransform("base", "rack", T_base_from_rack).matrix
    tilt = float(np.degrees(np.arccos(np.clip(rack[2, 2], -1, 1))))
    if tilt > settings["max_estimated_rack_tilt_deg"]:
        raise WorkMotionError(f"Rack estimate tilt {tilt:.2f} deg violates level-rack consistency limit")
    yaw = float(np.arctan2(rack[1, 0], rack[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    level = make_transform_matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]], rack[:3, 3])
    target = level[:3, 3] + [0., 0., settings["modeled_rim_above_rack_m"] + settings["work_tip_clearance_m"]]
    heading = default_heading(target)
    tcp_rotation = np.array([[np.cos(heading), np.sin(heading), 0.],
                             [np.sin(heading), -np.cos(heading), 0.], [0., 0., -1.]])
    return dict(T_base_from_rack_raw=rack.tolist(), T_base_from_rack_level=level.tolist(),
                T_base_from_tcp_work=make_transform_matrix(tcp_rotation, target).tolist(),
                heading_rad=heading, estimated_tilt_deg=tilt,
                prior="level rack and vertical pipette; retain estimated XYZ/yaw, do not replace height by scene truth")


def estimated_collision_model(geometry, T_base_from_rack_level, T_base_from_dish, padding, robot_qpos, model_path=None):
    """Fresh model with known robot/bench and estimated fixture proxies only."""
    model = mujoco.MjModel.from_xml_path(str(model_path or ROOT / "models" / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = data.body("base_link")
    world_from_base = make_transform_matrix(base.xmat.reshape(3, 3), base.xpos)
    if not np.allclose(world_from_base[:3, :3], np.eye(3), atol=1e-6):
        raise WorkMotionError("This vertical-IK adapter expects the current upright, world-aligned base model")
    # Use only model-local bounds; actual movable fixture poses are never copied.
    rack_height = float(geometry["objects"]["rack"]["T_body_from_object"][2][3]) + S.TUBE_LIP_HEIGHT
    rack_half = list(S.TUBE_RACK_HALF) + [rack_height / 2]
    dish_radius = S.DISH.radius + S.DISH_WALL
    dish_height = S.DISH.depth + float(geometry["objects"]["dish"]["T_body_from_object"][2][3])
    bounds = {"rack": (rack_half, [0, 0, rack_height / 2], "rack_base"),
              "dish": ([dish_radius, dish_radius, dish_height / 2], [0, 0, dish_height / 2], "dish_bottom")}
    for name, pose in (("rack", T_base_from_rack_level), ("dish", T_base_from_dish)):
        definition = geometry["objects"][name]
        root = model.body(definition["model_body"]).id
        for gid, body in enumerate(model.geom_bodyid):
            current = int(body)
            while current and current != root:
                current = int(model.body_parentid[current])
            if current == root:
                model.geom_contype[gid] = 0
                model.geom_conaffinity[gid] = 0
        estimate = RigidTransform("base", name, pose).matrix
        world_from_body = world_from_base @ estimate @ invert_transform_matrix(definition["T_body_from_object"])
        model.body_pos[root] = world_from_body[:3, 3]
        mujoco.mju_mat2Quat(model.body_quat[root], world_from_body[:3, :3].ravel())
        half, center, geom_name = bounds[name]
        gid = model.geom(geom_name).id
        model.geom_type[gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[gid] = np.array(half) + padding
        model.geom_pos[gid] = center
        model.geom_quat[gid] = [1., 0., 0., 0.]
        model.geom_contype[gid], model.geom_conaffinity[gid] = 1, 30
    mujoco.mj_setConst(model, data)
    if np.asarray(robot_qpos).shape != (model.nq,):
        raise ValueError("Robot joint observation does not match model")
    data.qpos[:] = robot_qpos
    mujoco.mj_forward(model, data)
    return model, data, world_from_base


def model_contacts(model, data):
    """Match this project's unintended-contact policy and model collision masks."""
    bad = []
    for contact in data.contact[:data.ncon]:
        first, second = int(contact.geom1), int(contact.geom2)
        types = {int(model.geom_contype[first]), int(model.geom_contype[second])}
        if ((1 in types and bool(types & {2, 4, 8, 16})) or (2 in types and bool(types & {4, 8, 16}))
                or (16 in types and bool(types & {4, 8}))):
            bad.append(f"{model.geom(first).name}<->{model.geom(second).name}")
    return bad


def _retime(q, dt, settings):
    source_t = np.arange(len(q)) * dt
    factor = 1.
    for _ in range(10):
        times = np.arange(int(np.ceil(source_t[-1] * factor / dt)) + 1) * dt
        query = np.minimum(times / factor, source_t[-1])
        resampled = np.column_stack([np.interp(query, source_t, q[:, joint]) for joint in range(6)])
        velocities = np.diff(resampled, axis=0) / dt
        accelerations = np.diff(np.vstack((np.zeros((1, 6)), velocities, np.zeros((1, 6)))), axis=0) / dt
        ratio_v = float(np.max(np.abs(velocities)) / settings["max_joint_velocity_rad_s"])
        ratio_a = float(np.max(np.abs(accelerations)) / settings["max_joint_acceleration_rad_s2"])
        if max(ratio_v, ratio_a) <= 1.000001:
            return times, resampled, float(np.max(np.abs(velocities))), float(np.max(np.abs(accelerations)))
        factor *= max(1.05, ratio_v, np.sqrt(ratio_a)) * 1.02
    raise WorkMotionError("Unable to retime trajectory within sampled joint velocity/acceleration limits")


def _start_blend(start, first, dt, settings):
    """Smooth the small FK/IK start correction instead of stretching the whole path.

    The actual starting joints include servo deflection. Correcting their small
    orientation error in one sample creates an artificial acceleration impulse.
    A minimum-jerk joint blend removes it; all blend samples still undergo the
    normal joint/velocity/acceleration and collision checks below.
    """
    distance = float(np.max(np.abs(first-start)))
    duration = max(.12, 1.875*distance/settings["max_joint_velocity_rad_s"],
                   np.sqrt(5.78*distance/settings["max_joint_acceleration_rad_s2"]))
    count = max(2, int(np.ceil(duration/dt)))
    u = np.arange(1, count+1)/count
    blend = u**3*(10-15*u+6*u*u)
    return start[None, :] + blend[:, None]*(first-start)[None, :]


def plan_work_trajectory(geometry, T_base_from_rack, T_base_from_dish, robot_qpos, settings, dt=.02,
                         *, T_base_from_tcp_target=None, goal_name="work", path_mode="lift_travel",
                         collision_model_factory=None):
    """Preflight a vertical-tool path; optional explicit target supports scans/hover.

    Existing callers retain the central WORK goal. Alternate targets still use
    the same RGB-estimated padded collision scene and complete-path checks.
    """
    started = time.perf_counter()
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Control period must be finite and positive")
    if path_mode not in ("lift_travel", "above_rack", "vertical", "checked_clearance"):
        raise ValueError("Unknown preflight path mode")
    if path_mode == "checked_clearance" and collision_model_factory is None:
        raise ValueError("Workspace clearance paths require detailed open-labware collision geometry")
    goal = work_goal(T_base_from_rack, settings)
    target_pose = (RigidTransform("base", "tcp", T_base_from_tcp_target).matrix if T_base_from_tcp_target is not None
                   else np.asarray(goal["T_base_from_tcp_work"]))
    if not np.allclose(target_pose[:3, 2], [0., 0., -1.], atol=1e-6):
        raise WorkMotionError("Observation/hover targets must keep the pipette vertical")
    goal["T_base_from_tcp_goal"] = target_pose.tolist()
    goal["goal_name"] = goal_name
    goal["heading_rad"] = float(np.arctan2(target_pose[1, 0], target_pose[0, 0]))
    factory = collision_model_factory or estimated_collision_model
    model, data, world_from_base = factory(geometry, goal["T_base_from_rack_level"], T_base_from_dish,
                                                            settings["obstacle_padding_m"], robot_qpos)
    ik = VerticalIK(model)
    indices = np.array([model.joint(name).qposadr[0] for name in ARM_JOINTS])
    start_q = np.asarray(robot_qpos)[indices].copy()
    start_world, start_rotation = ik.fk(start_q)
    start = (invert_transform_matrix(world_from_base) @ np.r_[start_world, 1])[:3]
    target = target_pose[:3, 3]
    if path_mode == "above_rack":
        # Local observation/hover moves already clear the obstacle. Travel at
        # the higher endpoint height, rather than adding another arbitrary lift.
        rack = np.asarray(goal["T_base_from_rack_level"])
        minimum_z = rack[2, 3] + settings["modeled_rim_above_rack_m"] + settings["obstacle_padding_m"] + settings["arrival_tolerance_m"]
        for point in (start, target):
            local = (invert_transform_matrix(rack) @ np.r_[point, 1.])[:3]
            if point[2] < minimum_z or np.any(np.abs(local[:2]) > np.array(S.TUBE_RACK_HALF)+.015):
                raise WorkMotionError("Local rack motion requires both endpoints above the padded rack footprint")
    transit_z = max(start[2], target[2]) + (settings["transit_lift_m"] if path_mode == "lift_travel" else 0.)
    vertices = [start, np.array([*start[:2], transit_z]), np.array([*target[:2], transit_z]), target]
    heading0 = float(np.arctan2(start_rotation[1, 0], start_rotation[0, 0]))
    dh = (goal["heading_rad"] - heading0 + np.pi) % (2*np.pi) - np.pi
    if path_mode == "vertical":
        if np.linalg.norm(start[:2]-target[:2]) > settings["arrival_tolerance_m"] or abs(dh) > .01:
            raise WorkMotionError("Vertical insertion/withdrawal must retain XY and tool heading")
        vertices = [start, target]
    joint_path, previous = [start_q.copy()], start_q.copy()
    start_blend_samples, start_blend_error = 0, 0.
    start_contacts = model_contacts(model, data)
    if start_contacts:
        raise WorkMotionError(f"Start state intersects estimated padded scene: {start_contacts}")
    for segment, (first, last) in enumerate(zip(vertices, vertices[1:])):
        duration = max(np.linalg.norm(last-first) / settings["cartesian_speed_m_s"] * 1.875,
                       abs(dh) / settings["heading_speed_rad_s"] * 1.875 if segment == 1 else dt, dt)
        steps = max(1, int(np.ceil(duration / dt)))
        for k in range(1, steps+1):
            u = k / steps
            s = u*u*u*(10 + u*(-15 + 6*u))
            point = first + s*(last-first)
            heading = heading0 if segment == 0 else heading0 + s*dh if segment == 1 else heading0 + dh
            world_point = (world_from_base @ np.r_[point, 1])[:3]
            tolerances = dict(tol_pos=settings.get("ik_position_tolerance_m", 2e-4),
                              tol_rot=settings.get("ik_rotation_tolerance_rad", 2e-3))
            q, ok = ik.solve(world_point, heading, q_init=previous, iters=100, **tolerances)
            if not ok:
                q, ok = ik.solve_robust(world_point, heading, q_init=previous)
                if ok:
                    q, ok = ik.solve(world_point, heading, q_init=q, iters=300, **tolerances)
            if not ok:
                raise WorkMotionError(f"IK failed at segment {segment}, sample {k}; no trajectory executed")
            if np.max(np.abs(q-previous)) > settings["max_ik_joint_step_rad"]:
                raise WorkMotionError("IK branch jump exceeds configured limit")
            if len(joint_path) == 1 and np.max(np.abs(q-previous)) > 1e-5:
                blend = _start_blend(previous, q, dt, settings)
                origin = ik.fk(previous)[0]
                for index, sample in enumerate(blend, 1):
                    u = index/len(blend)
                    progress = u**3*(10-15*u+6*u*u)
                    expected = origin+progress*(world_point-origin)
                    deviation = float(np.linalg.norm(ik.fk(sample)[0]-expected))
                    start_blend_error = max(start_blend_error, deviation)
                if start_blend_error > 2e-4:
                    raise WorkMotionError("Start blend exceeds 0.2 mm Cartesian path-deviation limit")
                joint_path.extend(blend)
                start_blend_samples = len(blend)
            else:
                joint_path.append(q.copy())
            previous = q
    times, joints, peak_v, peak_a = _retime(np.array(joint_path), dt, settings)
    # Uniformly speed up the already checked/retimed profile. Scaling only IK
    # sample speed/acceleration knobs can change retiming discontinuously and
    # accidentally make the arm several times faster than requested.
    multiplier = settings.get("speed_multiplier", 1.)
    if multiplier != 1.:
        accelerated_times = np.arange(int(np.ceil(times[-1]/multiplier/dt))+1)*dt
        query = np.minimum(accelerated_times*multiplier, times[-1])
        joints = np.column_stack([np.interp(query, times, joints[:, j]) for j in range(6)])
        effective_limits = dict(settings, max_joint_velocity_rad_s=settings["max_joint_velocity_rad_s"]*multiplier,
                                max_joint_acceleration_rad_s2=settings["max_joint_acceleration_rad_s2"]*multiplier**2)
        times, joints, peak_v, peak_a = _retime(joints, dt, effective_limits)
    for index, q in enumerate(joints):
        # Midpoint checks cover joint-space interpolation between sampled commands.
        for sample in (q,) if index == 0 else ((joints[index-1]+q)/2, q):
            data.qpos[indices] = sample
            mujoco.mj_forward(model, data)
            if model_contacts(model, data):
                raise WorkMotionError(f"Collision in estimated padded scene at trajectory sample {index}: {model_contacts(model, data)}")
    points = []
    for time_s, q in zip(times, joints):
        nanoseconds = round(float(time_s) * 1e9)
        points.append(dict(positions=q.tolist(), time_from_start=dict(sec=nanoseconds//10**9, nanosec=nanoseconds%10**9)))
    return dict(joint_names=list(ARM_JOINTS), points=points, frame_id="base", dt_s=dt, path_mode=path_mode,
                speed_multiplier=multiplier,
                start_blend_samples=start_blend_samples,
                start_blend_max_position_error_m=start_blend_error,
                effective_joint_velocity_limit_rad_s=settings["max_joint_velocity_rad_s"]*multiplier,
                effective_joint_acceleration_limit_rad_s2=settings["max_joint_acceleration_rad_s2"]*multiplier**2,
                duration_s=float(times[-1]), peak_sampled_joint_velocity_rad_s=peak_v,
                planning_wall_time_s=time.perf_counter()-started,
                peak_sampled_joint_acceleration_rad_s2=peak_a, goal=goal,
                path_vertices_base_m=[p.tolist() for p in vertices],
                collision_model=("estimated rack/dish inflated boxes" if collision_model_factory is None else
                                 "fixed open labware geometry positioned only by RGB estimates; all four tube corridors modeled") +
                                " + known robot/bench; sampled checks and interpolation midpoints",
                backend="MuJoCo position actuators; ROS JointTrajectory-shaped data only; no ROS execution tested")


def execute_work_trajectory(sim, trajectory, settings, on_step=None):
    """Consume preplanned joints only. Read robot telemetry, never fixture truth."""
    started = time.perf_counter()
    if tuple(trajectory["joint_names"]) != tuple(ARM_JOINTS):
        raise WorkMotionError("Trajectory joint names do not match the robot model")
    dt = trajectory["dt_s"]
    points = trajectory["points"]
    if not np.isfinite(dt) or not np.isclose(dt, sim.control_dt, atol=1e-9, rtol=0) or len(points) < 2:
        raise WorkMotionError("Trajectory requires the simulator's control period and at least two points")
    for index, point in enumerate(points):
        q = np.asarray(point["positions"], float)
        stamp = point["time_from_start"]
        time_s = stamp["sec"] + stamp["nanosec"] * 1e-9
        if q.shape != (6,) or not np.isfinite(q).all() or not np.isclose(time_s, index*dt, atol=1e-8, rtol=0):
            raise WorkMotionError("Trajectory contains invalid joints or inconsistent sample times")
        limits = sim.model.jnt_range[[sim.model.joint(name).id for name in ARM_JOINTS]]
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise WorkMotionError("Trajectory exceeds robot joint limits")
    expected_start = np.array(trajectory["points"][0]["positions"])
    if np.max(np.abs(sim.arm_q-expected_start)) > .01:
        raise WorkMotionError("Robot has moved since planning; replan from current joints")
    goal_matrix = RigidTransform("base", "tcp", trajectory["goal"].get("T_base_from_tcp_goal", trajectory["goal"]["T_base_from_tcp_work"])).matrix
    target = goal_matrix[:3, 3]
    world_from_base = make_transform_matrix(sim.data.body("base_link").xmat.reshape(3, 3), sim.data.body("base_link").xpos)
    expected_target = (world_from_base @ np.r_[target, 1])[:3]
    expected_rotation = world_from_base[:3, :3] @ goal_matrix[:3, :3]
    def orientation_error(rotation):
        return rotation_error_deg(make_transform_matrix(rotation), make_transform_matrix(sim.tool_frame()))
    def update_viewer():
        if on_step:
            try:
                on_step()
            except WorkMotionError:
                sim.set_arm_targets(sim.arm_q)
                raise
    ik = VerticalIK(sim.model)
    peak, peak_rotation, peak_lateral = 0., 0., 0.
    for point in trajectory["points"][1:]:
        command = np.array(point["positions"])
        sim.set_arm_targets(command)
        sim.step()
        update_viewer()
        expected, rotation = ik.fk(command)
        delta = sim.tcp()-expected
        error = float(np.linalg.norm(delta))
        lateral = float(np.linalg.norm(delta[:2]))
        angle = orientation_error(rotation)
        peak = max(peak, error)
        peak_rotation = max(peak_rotation, angle)
        peak_lateral = max(peak_lateral, lateral)
        if (error > settings["max_tracking_error_m"] or angle > settings["max_tracking_orientation_error_deg"]
                or lateral > settings.get("max_lateral_tracking_error_m", float("inf"))):
            sim.set_arm_targets(sim.arm_q)
            raise WorkMotionError(f"TCP tracking error {error:.4f} m (lateral {lateral:.4f} m) / {angle:.3f} deg exceeds limit; hold current joints")
    for _ in range(int(settings["settle_timeout_s"] / sim.control_dt)):
        if (np.linalg.norm(sim.tcp()-expected_target) <= settings["arrival_tolerance_m"]
                and orientation_error(expected_rotation) <= settings["arrival_orientation_tolerance_deg"]):
            break
        sim.step()
        update_viewer()
    arrival = float(np.linalg.norm(sim.tcp()-expected_target))
    arrival_rotation = orientation_error(expected_rotation)
    if arrival > settings["arrival_tolerance_m"] or arrival_rotation > settings["arrival_orientation_tolerance_deg"]:
        sim.set_arm_targets(sim.arm_q)
        raise WorkMotionError(f"Goal arrival failed: {arrival:.4f} m / {arrival_rotation:.3f} deg error")
    return dict(status="reached_work" if trajectory["goal"].get("goal_name", "work") == "work" else "reached_goal",
                arrival_error_to_command_m=arrival, peak_tcp_tracking_error_m=peak,
                peak_tcp_lateral_tracking_error_m=peak_lateral,
                execution_wall_time_s=time.perf_counter()-started,
                arrival_orientation_error_deg=arrival_rotation, peak_tcp_orientation_tracking_error_deg=peak_rotation,
                note="Tracking relative to commanded estimate-based goal, not an actual-rack clearance certificate")
