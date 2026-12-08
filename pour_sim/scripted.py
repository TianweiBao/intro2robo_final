"""Scripted verification trajectories for PiperX pick -> lift -> transfer -> roll-pour.

Used to verify physical grasping, pouring kinematics across all 3 slots, zero collisions,
wrist Gemini 305 views, and IK joint margins before RL training.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import specs as S
from .ik import GripperIK
from .sim import PourSim


def _min_jerk(s: float) -> float:
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _move_pose(
    sim: PourSim,
    ik: GripperIK,
    q_cmd: np.ndarray,
    p0: np.ndarray,
    y0: float,
    t0: float,
    p1: np.ndarray,
    y1: float,
    t1: float,
    duration: float,
    on_step: Callable[[], None] | None = None,
    grasp_mode: str = "side",
) -> np.ndarray:
    n = max(1, int(math.ceil(duration / sim.control_dt)))
    for k in range(1, n + 1):
        s = _min_jerk(k / n)
        p = p0 + s * (p1 - p0)
        y = y0 + s * (y1 - y0)
        t = t0 + s * (t1 - t0)
        q, ok = ik.solve(p, y, t, q_init=q_cmd, iters=60, grasp_mode=grasp_mode)
        if not ok:
            q, ok = ik.solve_robust(p, y, t, q_init=q_cmd, grasp_mode=grasp_mode)
        if not ok:
            raise RuntimeError(f"IK failed ({grasp_mode}) at p={p.round(4)}, yaw={y:.3f}, angle={t:.3f}")
        q_cmd = q
        sim.set_arm_targets(q_cmd)
        sim.step()
        if on_step is not None:
            on_step()
    return q_cmd


def _hold(
    sim: PourSim,
    q_cmd: np.ndarray,
    duration: float,
    on_step: Callable[[], None] | None = None,
) -> None:
    n = max(1, int(math.ceil(duration / sim.control_dt)))
    for _ in range(n):
        sim.set_arm_targets(q_cmd)
        sim.step()
        if on_step is not None:
            on_step()


def pour_target_for_dish(dish_pos: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute nominal PiperX (grasp_center xyz, approach_yaw) for 15-deg pitched wrist-roll pour.

    At pitch=15 deg and roll~120 deg, the vertical tube tilts primarily along +y0 (left) with a
    small forward shift (~15 mm) along +pour_dir, so offsetting by -0.025*y0 - 0.015*pour_dir
    lands the ballistic water stream dead-center inside the 66 mm ID dish.
    """
    pour_yaw = float(math.atan2(dish_pos[1], dish_pos[0]))
    pour_dir = np.array([math.cos(pour_yaw), math.sin(pour_yaw), 0.0])
    pour_y0 = np.array([-math.sin(pour_yaw), math.cos(pour_yaw), 0.0])
    pour_pos = np.array([dish_pos[0], dish_pos[1], S.SIDE_POUR_HEIGHT]) - 0.025 * pour_y0 - 0.015 * pour_dir
    return pour_pos, pour_yaw


def run_scripted_side_pour(
    sim: PourSim,
    on_phase: Callable[[str], None] | None = None,
    on_step: Callable[[], None] | None = None,
    pour_roll_rad: float = 2.15,
) -> dict:
    """Execute full scripted PiperX pick -> lift -> transfer -> roll-pour episode."""
    ik = GripperIK(sim.model)
    q_cmd = sim.arm_q
    src = sim.source_tube

    _, rack_yaw = sim.rack_pose()
    tube_grasp = sim.tube_grasp_pos(src)
    dish = sim.dish_pos()

    approach_yaw = float(rack_yaw - math.pi / 2.0)
    app_dir = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0])
    pour_pos, pour_yaw = pour_target_for_dish(dish)

    p_cur = sim.ee_pos()
    y_cur, r_cur = sim.ee_yaw_tilt()
    min_margin_rad = 1e9

    def track_step():
        nonlocal min_margin_rad
        q = sim.arm_q
        m = float(np.min(np.minimum(q - ik.lo, ik.hi - q)))
        if m < min_margin_rad:
            min_margin_rad = m
        if on_step is not None:
            on_step()

    def move(p_dst, y_dst, r_dst, dur):
        nonlocal q_cmd, p_cur, y_cur, r_cur
        q_cmd = _move_pose(
            sim, ik, q_cmd, p_cur, y_cur, r_cur, np.asarray(p_dst, float), y_dst, r_dst, dur, track_step, grasp_mode="side"
        )
        p_cur, y_cur, r_cur = np.asarray(p_dst, float).copy(), float(y_dst), float(r_dst)

    def phase(label: str):
        if on_phase is not None:
            on_phase(label)

    # 1. Open gripper & move to 15-deg pitched pre-grasp behind the tube
    phase("Pre-grasp")
    sim.set_gripper(S.GRIPPER_CMD_OPEN_SIDE)
    grasp_target = np.array([tube_grasp[0], tube_grasp[1], S.SIDE_GRASP_HEIGHT])
    pregrasp = grasp_target - 0.068 * app_dir
    move(pregrasp, approach_yaw, 0.0, 1.0)

    # 2. Slide forward onto tube & clamp parallel rubber pads
    phase("Grasp tube")
    move(grasp_target, approach_yaw, 0.0, 0.7)
    sim.set_gripper(S.GRIPPER_CMD_CLOSED)
    _hold(sim, q_cmd, 0.45, track_step)

    # 3. Lift straight up cleanly above the 62.5 mm rack upper deck
    phase("Lift from rack")
    above_tube = np.array([tube_grasp[0], tube_grasp[1], 0.195])
    move(above_tube, approach_yaw, 0.0, 0.8)

    # 4. Transfer smoothly along an outer-radius arc to near the dish
    phase("Transfer to dish")
    mid_arc = np.array([max(tube_grasp[0], pour_pos[0]) + 0.025, 0.0, 0.195])
    move(mid_arc, 0.5 * (approach_yaw + pour_yaw), 0.0, 0.65)
    above_dish = np.array([pour_pos[0], pour_pos[1], 0.195])
    move(above_dish, pour_yaw, 0.0, 0.65)
    move(pour_pos, pour_yaw, 0.0, 0.50)

    # 5. Pure wrist roll around gripper axis to tilt & pour water into dish
    phase("Tilt & pour")
    move(pour_pos, pour_yaw, pour_roll_rad, 1.1)
    for _ in range(int(2.6 / sim.control_dt)):
        sim.set_arm_targets(q_cmd)
        sim.step()
        track_step()
        if sim.target_poured_fraction() >= 0.92:
            break

    return {
        "active_slot": sim.active_slot,
        "slot_idx": sim.active_slot_idx,
        "source_tube": src,
        "poured_target_ul": sim.events.poured_target_ul,
        "poured_fraction": sim.target_poured_fraction(),
        "spilled_ul": sim.events.spilled_ul,
        "spilled_fraction": sim.spilled_fraction(),
        "grasping_end": sim.is_grasping(src),
        "task_success": sim.is_task_success(),
        "robot_env_collisions": sim.events.robot_env_collision_steps,
        "self_collisions": sim.events.self_collision_steps,
        "min_joint_margin_deg": float(np.degrees(min_margin_rad)),
        "sim_time_s": float(sim.data.time),
    }


run_scripted_pour = run_scripted_side_pour
