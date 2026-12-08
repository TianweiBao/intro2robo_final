"""Inverse kinematics for the AgileX PiPER-X 6-DoF arm + AGX parallel gripper + Gemini 305 wrist camera.

Orientation parameterization for `grasp_center` (`gripper_base` frame):
  - Fixed downward pitch `p = S.SIDE_PITCH_RAD` (15 deg) around the horizontal finger-closing axis `y0`:
      * Finger-closing axis `y0 = (-sin(yaw), cos(yaw), 0)` stays 100% horizontal -> parallel finger
        pad planes remain 100% vertical against the upright 50 mL Falcon tube.
      * Gripper approach axis `z0 = (cos(p)*cos(yaw), cos(p)*sin(yaw), -sin(p))` points outward and
        15 deg downward, giving 20-40 deg PiperX joint4 margin across all 3 rack slots and tilting
        the wrist-mounted Orbbec Gemini 305 cleanly onto the rack and dish.
      * Camera sits on `-x0` (on top of the gripper barrel at roll=0).
  - Increasing `roll` (> 0, up to ~2.18 rad) rolls smoothly around `z0` via `joint6`, tipping the tube
    mouth toward `+y0` (left into the dish) while keeping the lower finger cradling the tube.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import specs as S

# PiperX elbow-up IK seed (joint1..joint6 in radians)
SEED_Q_SIDE = np.array([0.0, 1.55, -0.55, -0.60, 0.0, 0.0], dtype=float)
SEED_Q = SEED_Q_SIDE.copy()


def desired_side_rotation(
    yaw: float,
    roll: float = 0.0,
    pitch: float = S.SIDE_PITCH_RAD,
) -> np.ndarray:
    """3x3 world-from-gripper_base rotation matrix for pitched side-grasp (yaw, roll, pitch)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    z0 = np.array([cp * cy, cp * sy, -sp], dtype=float)
    x0 = np.array([-sp * cy, -sp * sy, -cp], dtype=float)
    y0 = np.array([-sy, cy, 0.0], dtype=float)
    x_ax = cr * x0 - sr * y0
    y_ax = sr * x0 + cr * y0
    return np.column_stack((x_ax, y_ax, z0))


def extract_side_yaw_roll(R: np.ndarray) -> tuple[float, float]:
    """Exact closed-form recovery of (approach_yaw, roll) from a pitched side-grasp rotation matrix."""
    z0 = R[:, 2]
    yaw = math.atan2(float(z0[1]), float(z0[0]))
    cy, sy = math.cos(yaw), math.sin(yaw)
    y0 = np.array([-sy, cy, 0.0], dtype=float)
    x0 = np.cross(y0, z0)
    xn = float(np.linalg.norm(x0))
    if xn > 1e-8:
        x0 /= xn
    cos_r = float(np.dot(R[:, 0], x0))
    sin_r = float(-np.dot(R[:, 0], y0))
    roll = math.atan2(sin_r, cos_r)
    return yaw, roll


def desired_flange_rotation(yaw: float, tilt: float = 0.0) -> np.ndarray:
    """Alias retained for API compatibility (PiperX defaults to pitched side-grasp)."""
    return desired_side_rotation(yaw, tilt, pitch=S.SIDE_PITCH_RAD)


def extract_yaw_tilt(R: np.ndarray) -> tuple[float, float]:
    return extract_side_yaw_roll(R)


def desired_rotation_for_mode(yaw: float, angle: float, grasp_mode: str = "side") -> np.ndarray:
    return desired_side_rotation(yaw, angle, pitch=S.SIDE_PITCH_RAD)


def extract_angles_for_mode(R: np.ndarray, grasp_mode: str = "side") -> tuple[float, float]:
    return extract_side_yaw_roll(R)


class GripperIK:
    """Damped-least-squares 6-DoF IK on a private MjData instance for PiperX."""

    def __init__(self, model: mujoco.MjModel, site: str = "grasp_center"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site_name = site
        self.sid = model.site(site).id
        jids = [model.joint(j).id for j in S.ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0].copy()
        self.hi = model.jnt_range[jids, 1].copy()
        self._elbow_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link3")
        self._wrist_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link4")
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))
        self._ready_q: np.ndarray | None = None

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def _is_above_bench(self) -> bool:
        if self._elbow_bid >= 0 and float(self.d.xpos[self._elbow_bid][2]) < 0.05:
            return False
        if self._wrist_bid >= 0 and float(self.d.xpos[self._wrist_bid][2]) < 0.05:
            return False
        return True

    def solve_rot(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray | None = None,
        iters: int = 80,
        tol_pos: float = 3e-4,
        tol_rot: float = 3e-3,
        damping: float = 1e-3,
        max_step: float = 0.25,
    ) -> tuple[np.ndarray, bool]:
        target_pos = np.asarray(target_pos, dtype=float)
        q_target = np.zeros(4)
        mujoco.mju_mat2Quat(q_target, np.ascontiguousarray(target_R, dtype=float).ravel())
        q_cur = np.zeros(4)
        e_rot = np.zeros(3)
        q = np.clip(
            np.array(SEED_Q_SIDE if q_init is None else q_init, dtype=float),
            self.lo + 1e-4,
            self.hi - 1e-4,
        )
        eye6 = damping * np.eye(6)
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            e_pos = target_pos - self.d.site_xpos[self.sid]
            mujoco.mju_mat2Quat(q_cur, R.ravel())
            mujoco.mju_subQuat(e_rot, q_target, q_cur)
            e_rot_w = R @ e_rot
            if np.linalg.norm(e_pos) < tol_pos and np.linalg.norm(e_rot_w) < tol_rot:
                return q, self._is_above_bench()
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.sid)
            J = np.vstack((self._jp[:, self.dadr], self._jr[:, self.dadr]))
            err = np.concatenate((e_pos, e_rot_w))
            dq = J.T @ np.linalg.solve(J @ J.T + eye6, err)
            step = float(np.max(np.abs(dq)))
            if step > max_step:
                dq *= max_step / step
            q = np.clip(q + dq, self.lo + 1e-4, self.hi - 1e-4)
        return q, False

    def solve(
        self,
        target_pos: np.ndarray,
        yaw: float,
        tilt: float = 0.0,
        q_init: np.ndarray | None = None,
        iters: int = 80,
        tol_pos: float = 3e-4,
        tol_rot: float = 3e-3,
        grasp_mode: str = "side",
    ) -> tuple[np.ndarray, bool]:
        R_des = desired_rotation_for_mode(yaw, tilt, grasp_mode)
        return self.solve_rot(target_pos, R_des, q_init=q_init, iters=iters, tol_pos=tol_pos, tol_rot=tol_rot)

    def solve_robust(
        self,
        target_pos: np.ndarray,
        yaw: float,
        tilt: float = 0.0,
        q_init: np.ndarray | None = None,
        n_random: int = 12,
        grasp_mode: str = "side",
    ) -> tuple[np.ndarray, bool]:
        """Try q_init plus diverse PiperX elbow-up seeds; pick solution with best joint margin."""
        target_pos = np.asarray(target_pos, dtype=float)
        R_des = desired_rotation_for_mode(yaw, tilt, grasp_mode)
        base_yaw = float(np.clip(math.atan2(target_pos[1], target_pos[0]), self.lo[0] + 0.1, self.hi[0] - 0.1))
        alt_seeds = [
            np.array([base_yaw, 1.70, -0.55, -0.85, 0.0, -tilt]),
            np.array([base_yaw, 1.40, -0.50, -0.55, 0.0, -tilt]),
            np.array([base_yaw, 1.00, -0.45, -0.25, 0.0, -tilt]),
            np.array([base_yaw, 0.55, -0.55, 0.45, 0.0, -tilt]),
            np.array([base_yaw, 1.85, -0.85, -0.75, 0.0, -tilt]),
            np.array([base_yaw, 0.25, -0.35, 0.35, 0.0, -tilt]),
        ]
        seeds = ([q_init] if q_init is not None else []) + alt_seeds
        rng = np.random.default_rng(42)
        for _ in range(n_random):
            s = np.array([base_yaw, 1.35, -0.60, -0.45, 0.0, -tilt]) + rng.normal(0.0, 0.45, 6)
            seeds.append(s)

        best = None
        last_q = alt_seeds[0]
        for s in seeds:
            q, ok = self.solve_rot(target_pos, R_des, q_init=s, iters=180)
            last_q = q
            if ok:
                margin = float(np.min(np.minimum(q - self.lo, self.hi - q)))
                if q_init is not None:
                    dist = float(np.linalg.norm(q - q_init))
                    score = margin - 0.30 * dist
                else:
                    score = margin
                if best is None or score > best[1]:
                    best = (q, score, margin)
                if q_init is not None and margin > 0.25 and np.linalg.norm(q - q_init) < 0.6:
                    break
        if best is None:
            return last_q, False
        return best[0], True

    def ready_q(
        self,
        pos: tuple[float, float, float] | None = None,
        yaw: float | None = None,
        angle: float | None = None,
        grasp_mode: str = "side",
    ) -> np.ndarray:
        if pos is None and yaw is None and angle is None and self._ready_q is not None:
            return self._ready_q.copy()
        p = np.array(S.SHARED_READY_SIDE_POS if pos is None else pos, dtype=float)
        y = float(S.SHARED_READY_SIDE_YAW if yaw is None else yaw)
        a = float(S.SHARED_READY_SIDE_ROLL if angle is None else angle)
        q, ok = self.solve_robust(p, y, a, grasp_mode=grasp_mode)
        if not ok:
            raise RuntimeError(f"Failed to solve PiperX ready IK for pos={p}, yaw={y}, roll={a}")
        if pos is None and yaw is None and angle is None:
            self._ready_q = q.copy()
        return q
