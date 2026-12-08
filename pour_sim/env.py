"""Gymnasium environment for PiperX + wrist Gemini 305 single-tube water pick-and-pour.

Task (4 stages):
  0: Approach & side-grasp the water tube from whichever of the 3 rack holes it occupies
  1: Lift the tube straight out of the #FC9A32 rack
  2: Transfer & orient the tube near the #FC9A32 destination dish
  3: Wrist-roll tilt & pour the water cleanly into the dish (>= 80% poured, <= 10% spill)

Action space (6-D continuous in [-1, 1], 10 Hz control, fixed 15 deg downward wrist pitch):
    [dx, dy, dz, dyaw, droll, grip]
  - (dx, dy, dz): Cartesian delta on grasp_center target (m/step)
  - dyaw:         delta on horizontal approach heading yaw (rad/step)
  - droll:        delta on wrist roll around gripper axis (rad/step)
  - grip:         gripper target mapped from -1 (open, 0.032 m) to +1 (closed, 0.010 m)

Observation space (Dict):
  - "state":   privileged 48-D float32 vector (Stage 1 Teacher + Stage 3 Asymmetric Critic)
  - "proprio": 13-D hardware-available float32 vector (EE pose, yaw, roll, gripper, arm_q)
  - "vis_aux": 12-D single-frame wrist-camera-frame targets [tube_cam(3), dish_cam(3), rack_cam(3), vis_flags(3)]
  - "aux":     12-D recurrent world-frame belief & progress [tube_xyz(3), dish_xy(2), rack_xy(2), rack_yaw_sc(2), poured, grasp, stage]
  - "rgb":     (when render_rgb=True) HxWx3 uint8 wrist Gemini 305 RGB image (default 160x256)
  - "depth":   (when render_rgb=True) HxW uint16 realistic Gemini 305 aligned depth (0.1 mm units; 0 = invalid)
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import specs as S
from .ik import GripperIK, extract_angles_for_mode
from .randomization import (
    PourRandomizationConfig,
    augment_rgb,
    randomize_pour_sim,
    simulate_gemini305_depth,
)
from .scripted import pour_target_for_dish
from .sim import POUR_SCENE_SHARED_XML, PourSim

STATE_DIM = 48
PROPRIO_DIM = 13
VIS_AUX_DIM = 12   # [tube_cam(3), dish_cam(3), rack_cam(3), vis_tube, vis_dish, vis_rack]
AUX_DIM = 12       # [tube_xyz(3), dish_xy(2), rack_xy(2), sin/cos_rack_yaw(2), poured_frac, grasping, stage/3]
ACT_DIM = 6

ACTION_SCALE = np.array([0.022, 0.022, 0.022, 0.20, 0.18], dtype=np.float32)
POUR_TILT_TARGET = 2.15       # ~123 deg wrist roll -> ~116 deg tube tilt @ 15 deg downward pitch
LIFT_Z_CLEAR = 0.088          # tube bottom >= 88 mm (>25 mm clear of 62.5 mm rack)
POUR_DONE_FRAC = 0.88         # target slightly above 0.80 bar so policy drains cleanly
CAM_AUX_SCALE = 0.50          # meters -> normalized camera-frame coordinates


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class PourEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        xml_path=None,
        grasp_mode: str = "side",
        layout: str = "shared",
        rand_cfg: PourRandomizationConfig | None = None,
        randomize: bool = True,
        render_rgb: bool = False,
        rgb_size: tuple[int, int] = S.GEMINI305_RGB_SIZE,  # (width, height) = (256, 160), 16:10 Gemini 305
        augment_images: bool = False,
        max_steps: int = 135,
        substeps_per_action: int = 5,                      # 5 * 0.02 s = 0.10 s -> 10 Hz policy
        action_delay_prob: float = 0.0,
        proprio_noise_std: float = 0.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.grasp_mode = "side"
        self.layout = "shared"
        if xml_path is None:
            xml_path = POUR_SCENE_SHARED_XML

        self.sim = PourSim(xml_path=xml_path, control_dt=0.02, grasp_mode="side")
        self.ik = GripperIK(self.sim.model)
        self.rand_cfg = rand_cfg or PourRandomizationConfig()
        self.randomize = randomize
        self.render_rgb = render_rgb
        self.rgb_w, self.rgb_h = int(rgb_size[0]), int(rgb_size[1])
        self.augment_images = augment_images
        self.max_steps = int(max_steps)
        self.substeps_per_action = int(substeps_per_action)
        self.action_delay_prob = float(action_delay_prob)
        self.proprio_noise_std = float(proprio_noise_std)
        self.rng = np.random.default_rng(seed)

        self.ws_low = np.array(S.SHARED_WORKSPACE_LOW, dtype=float)
        self.ws_high = np.array(S.SHARED_WORKSPACE_HIGH, dtype=float)
        self.yaw_range = S.SIDE_YAW_RANGE
        self.angle_range = S.SIDE_ROLL_RANGE
        self.grip_open = S.GRIPPER_CMD_OPEN_SIDE
        self.grip_closed = S.GRIPPER_CMD_CLOSED

        self.ws_mid = 0.5 * (self.ws_low + self.ws_high)
        self.ws_half = 0.5 * (self.ws_high - self.ws_low)
        self.jnt_mid = 0.5 * (self.ik.lo + self.ik.hi)
        self.jnt_half = 0.5 * (self.ik.hi - self.ik.lo)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

        obs_dict: dict[str, spaces.Space] = {
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(STATE_DIM,), dtype=np.float32),
            "proprio": spaces.Box(low=-np.inf, high=np.inf, shape=(PROPRIO_DIM,), dtype=np.float32),
            "vis_aux": spaces.Box(low=-np.inf, high=np.inf, shape=(VIS_AUX_DIM,), dtype=np.float32),
            "aux": spaces.Box(low=-np.inf, high=np.inf, shape=(AUX_DIM,), dtype=np.float32),
        }
        if self.render_rgb:
            obs_dict["rgb"] = spaces.Box(low=0, high=255, shape=(self.rgb_h, self.rgb_w, 3), dtype=np.uint8)
            obs_dict["depth"] = spaces.Box(low=0, high=65535, shape=(self.rgb_h, self.rgb_w), dtype=np.uint16)
        self.observation_space = spaces.Dict(obs_dict)

        self.cmd_pos = self.sim.ee_pos()
        self.cmd_yaw, self.cmd_tilt = self.sim.ee_yaw_tilt()
        self.cmd_grip = float(self.grip_open)
        self.q_cmd = self.sim.arm_q
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._step_count = 0
        self._success_dwell = 0
        self._milestones = {"grasped": False, "lifted": False, "poured": False}
        self._prev_poured_frac = 0.0
        self._prev_spilled_frac = 0.0

    def _pour_yaw_target(self) -> float:
        _, py = pour_target_for_dish(self.sim.dish_pos())
        return float(py)

    def _grasp_yaw_target(self) -> float:
        _, rack_yaw = self.sim.rack_pose()
        return float(rack_yaw - math.pi / 2.0)

    def _pour_target_pos(self) -> np.ndarray:
        pour_pos, _ = pour_target_for_dish(self.sim.dish_pos())
        return pour_pos

    def _current_stage(self) -> int:
        src = self.sim.source_tube
        grasped = self.sim.is_grasping(src)
        tz = float(self.sim.tube_pos(src)[2])
        if not grasped:
            return 0  # approach & side-grasp tube
        if tz < LIFT_Z_CLEAR and not self._milestones["lifted"]:
            return 1  # lift straight out of rack
        pour_pos = self._pour_target_pos()
        d_pour = float(np.linalg.norm(self.sim.ee_pos() - pour_pos))
        yaw_err = abs(_wrap_angle(self.sim.ee_yaw_tilt()[0] - self._pour_yaw_target()))
        if d_pour > 0.055 or yaw_err > 0.38:
            return 2  # transfer & orient near dish
        return 3      # wrist-roll tilt & pour water into dish

    def _close_fraction(self, g_pos: float) -> float:
        """0.0 at open (0.032 m), 1.0 at closed (0.010 m)."""
        return float(np.clip((g_pos - self.grip_open) / (self.grip_closed - self.grip_open), 0.0, 1.0))

    def _get_proprio(self, add_noise: bool = False) -> np.ndarray:
        ee_p = self.sim.ee_pos()
        yaw, tilt = self.sim.ee_yaw_tilt()
        g = self.sim.gripper_pos
        q = self.sim.arm_q
        if add_noise and self.proprio_noise_std > 0.0:
            ee_p = ee_p + self.rng.normal(0.0, self.proprio_noise_std * 0.003, size=3)
            yaw += float(self.rng.normal(0.0, self.proprio_noise_std * 0.012))
            tilt += float(self.rng.normal(0.0, self.proprio_noise_std * 0.012))
            g += float(self.rng.normal(0.0, self.proprio_noise_std * 0.0005))
            q = q + self.rng.normal(0.0, self.proprio_noise_std * 0.008, size=6)
        ee_norm = (ee_p - self.ws_mid) / self.ws_half
        q_norm = (q - self.jnt_mid) / self.jnt_half
        g_norm = 2.0 * (g - self.grip_open) / (self.grip_closed - self.grip_open) - 1.0
        return np.concatenate(
            [
                ee_norm,
                [math.sin(yaw), math.cos(yaw), tilt / self.angle_range[1], g_norm],
                q_norm,
            ]
        ).astype(np.float32)

    def _get_obs(self) -> dict[str, np.ndarray]:
        proprio = self._get_proprio(add_noise=self.randomize)
        src = self.sim.source_tube
        ee_p = self.sim.ee_pos()
        t_grasp = self.sim.tube_grasp_pos(src)
        t_pos = self.sim.tube_pos(src)
        t_tilt = self.sim.tube_tilt_rad(src)
        t_vel = self.sim.data.qvel[self.sim.tube_dadr[src] : self.sim.tube_dadr[src] + 3].copy()
        slot_p = self.sim.slot_pos()
        rack_pos, rack_yaw = self.sim.rack_pose()
        dish_p = self.sim.dish_pos()
        pour_p = self._pour_target_pos()
        stage = self._current_stage()

        # Single-frame eye-in-hand camera-frame 3D targets + visibility flags
        t_cam, t_vis = self.sim.world_to_wrist_cam(t_grasp, self.rgb_w, self.rgb_h)
        d_cam, d_vis = self.sim.world_to_wrist_cam(dish_p + np.array([0.0, 0.0, 0.025]), self.rgb_w, self.rgb_h)
        r_cam, r_vis = self.sim.world_to_wrist_cam(rack_pos + np.array([0.0, 0.0, 0.030]), self.rgb_w, self.rgb_h)

        vis_aux = np.concatenate(
            [
                np.clip(t_cam / CAM_AUX_SCALE, -2.5, 2.5),
                np.clip(d_cam / CAM_AUX_SCALE, -2.5, 2.5),
                np.clip(r_cam / CAM_AUX_SCALE, -2.5, 2.5),
                [float(t_vis), float(d_vis), float(r_vis)],
            ]
        ).astype(np.float32)

        scalars = np.array(
            [
                float(self.sim.is_grasping(src)),
                float(self._milestones["lifted"]),
                self.sim.target_poured_fraction(),
                self.sim.spilled_fraction(),
                stage / 3.0,
                float(t_vis),
            ],
            dtype=np.float32,
        )

        state = np.concatenate(
            [
                proprio,                                    # 13
                (t_grasp - ee_p) * 5.0,                     # 3
                (t_pos - self.ws_mid) / self.ws_half,       # 3
                [t_tilt / math.pi],                         # 1
                t_vel * 2.0,                                # 3
                (slot_p - ee_p) * 5.0,                      # 3
                (rack_pos - self.ws_mid) / self.ws_half,    # 3
                [math.sin(rack_yaw), math.cos(rack_yaw)],   # 2
                [float(self.sim.active_slot_idx - 1)],      # 1 (-1, 0, +1)
                (dish_p - ee_p) * 5.0,                      # 3
                (dish_p - self.ws_mid) / self.ws_half,      # 3
                (pour_p - ee_p) * 5.0,                      # 3
                scalars,                                    # 6
                [self._step_count / float(self.max_steps)], # 1 -> total 48
            ]
        ).astype(np.float32)

        # Recurrent GRU world-frame belief targets (supervised at every step even when objects leave FOV)
        aux = np.array(
            [
                (t_pos[0] - self.ws_mid[0]) / self.ws_half[0],
                (t_pos[1] - self.ws_mid[1]) / self.ws_half[1],
                (t_pos[2] - self.ws_mid[2]) / self.ws_half[2],
                (dish_p[0] - self.ws_mid[0]) / self.ws_half[0],
                (dish_p[1] - self.ws_mid[1]) / self.ws_half[1],
                (rack_pos[0] - self.ws_mid[0]) / self.ws_half[0],
                (rack_pos[1] - self.ws_mid[1]) / self.ws_half[1],
                math.sin(rack_yaw),
                math.cos(rack_yaw),
                self.sim.target_poured_fraction(),
                float(self.sim.is_grasping(src)),
                stage / 3.0,
            ],
            dtype=np.float32,
        )

        obs: dict[str, np.ndarray] = {"state": state, "proprio": proprio, "vis_aux": vis_aux, "aux": aux}
        if self.render_rgb:
            rgb, depth_m, trans_mask = self.sim.render_rgbd(
                "wrist", self.rgb_w, self.rgb_h, return_translucent_mask=True
            )
            if self.augment_images:
                rgb = augment_rgb(rgb, self.rng)
            depth_u16 = simulate_gemini305_depth(depth_m, trans_mask, self.rng, randomize=self.augment_images)
            obs["rgb"] = rgb
            obs["depth"] = depth_u16
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        slot_idx = options.get("slot_idx") if options else None
        if self.randomize:
            randomize_pour_sim(self.sim, self.rng, self.rand_cfg, slot_idx=slot_idx)
        else:
            s_idx = int(self.rng.integers(0, S.N_SLOTS)) if slot_idx is None else int(slot_idx)
            self.sim.reset(slot_idx=s_idx)

        self.cmd_pos = self.sim.ee_pos()
        self.cmd_yaw, self.cmd_tilt = self.sim.ee_yaw_tilt()
        self.cmd_grip = float(self.grip_open)
        self.q_cmd = self.sim.arm_q
        self._prev_action[:] = 0.0
        self._step_count = 0
        self._success_dwell = 0
        self._milestones = {"grasped": False, "lifted": False, "poured": False}
        self._prev_poured_frac = 0.0
        self._prev_spilled_frac = 0.0
        return self._get_obs(), {
            "active_slot": self.sim.active_slot,
            "slot_idx": self.sim.active_slot_idx,
            "source_tube": self.sim.source_tube,
        }

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.action_delay_prob > 0.0 and self.rng.random() < self.action_delay_prob:
            eff_action = self._prev_action
        else:
            eff_action = action

        new_pos = np.clip(self.cmd_pos + eff_action[:3] * ACTION_SCALE[:3], self.ws_low, self.ws_high)
        new_yaw = float(np.clip(self.cmd_yaw + eff_action[3] * ACTION_SCALE[3], *self.yaw_range))
        new_tilt = float(np.clip(self.cmd_tilt + eff_action[4] * ACTION_SCALE[4], *self.angle_range))
        new_grip = float(self.grip_open + 0.5 * (eff_action[5] + 1.0) * (self.grip_closed - self.grip_open))

        q_next, ik_ok = self.ik.solve(
            new_pos,
            new_yaw,
            new_tilt,
            q_init=self.q_cmd,
            iters=35,
            tol_pos=1e-3,
            tol_rot=1e-2,
            grasp_mode="side",
        )
        if not ik_ok:
            q_alt, alt_ok = self.ik.solve_robust(
                new_pos, new_yaw, new_tilt, q_init=self.q_cmd, n_random=3, grasp_mode="side"
            )
            if alt_ok and float(np.max(np.abs(q_alt - self.q_cmd))) <= 0.45:
                q_next, ik_ok = q_alt, True
        if ik_ok:
            dq = q_next - self.q_cmd
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.35:
                q_next = self.q_cmd + dq * (0.35 / max_dq)
                fk_p, fk_R = self.ik.fk(q_next)
                self.cmd_pos = np.clip(fk_p, self.ws_low, self.ws_high)
                self.cmd_yaw, self.cmd_tilt = extract_angles_for_mode(fk_R, "side")
            else:
                self.cmd_pos, self.cmd_yaw, self.cmd_tilt = new_pos, new_yaw, new_tilt
        else:
            q_next = self.q_cmd

        self.cmd_grip = new_grip
        q_start = self.q_cmd.copy()

        env_col_before = self.sim.events.robot_env_collision_steps
        self_col_before = self.sim.events.self_collision_steps

        self.sim.set_gripper(self.cmd_grip)
        sim_unstable = False
        for k in range(1, self.substeps_per_action + 1):
            alpha = k / float(self.substeps_per_action)
            self.sim.set_arm_targets(q_start + alpha * (q_next - q_start))
            self.sim.step(1)
            if not (np.isfinite(self.sim.data.qpos).all() and np.isfinite(self.sim.data.qvel).all()):
                sim_unstable = True
                break
        self.q_cmd = q_next.copy()
        self._step_count += 1

        if sim_unstable:
            self.sim.reset(slot_idx=self.sim.active_slot_idx)
            return (
                self._get_obs(),
                -0.2,
                True,
                False,
                {
                    "active_slot": self.sim.active_slot,
                    "slot_idx": self.sim.active_slot_idx,
                    "source_tube": self.sim.source_tube,
                    "stage": 0,
                    "poured_fraction": 0.0,
                    "spilled_fraction": 0.0,
                    "grasping_end": False,
                    "task_success": False,
                    "env_collisions": 0,
                    "fail_reason": "sim_unstable",
                },
            )

        reward, terminated, fail_reason = self._compute_reward(
            action=action,
            ik_ok=ik_ok,
            env_col_delta=self.sim.events.robot_env_collision_steps - env_col_before,
            self_col_delta=self.sim.events.self_collision_steps - self_col_before,
        )
        self._prev_action = action.copy()
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        info = {
            "active_slot": self.sim.active_slot,
            "slot_idx": self.sim.active_slot_idx,
            "source_tube": self.sim.source_tube,
            "stage": self._current_stage(),
            "poured_fraction": self.sim.target_poured_fraction(),
            "spilled_fraction": self.sim.spilled_fraction(),
            "grasping_end": self.sim.is_grasping(self.sim.source_tube),
            "task_success": self.sim.is_task_success(),
            "env_collisions": self.sim.events.robot_env_collision_steps,
            "fail_reason": fail_reason,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _compute_reward(
        self,
        action: np.ndarray,
        ik_ok: bool,
        env_col_delta: int,
        self_col_delta: int,
    ) -> tuple[float, bool, str]:
        src = self.sim.source_tube
        ee_p = self.sim.ee_pos()
        ee_yaw, ee_tilt = self.sim.ee_yaw_tilt()
        close_frac = self._close_fraction(self.sim.gripper_pos)
        t_grasp = self.sim.tube_grasp_pos(src)
        t_pos = self.sim.tube_pos(src)
        slot_p = self.sim.slot_pos()
        pour_p = self._pour_target_pos()

        grasped = self.sim.is_grasping(src)
        poured_frac = self.sim.target_poured_fraction()
        spilled_frac = self.sim.spilled_fraction()

        reward = 0.0

        # Continuous pouring progress & spill penalty
        d_pour = poured_frac - self._prev_poured_frac
        d_spill = spilled_frac - self._prev_spilled_frac
        reward += 55.0 * d_pour - 75.0 * d_spill
        self._prev_poured_frac = poured_frac
        self._prev_spilled_frac = spilled_frac

        # One-time milestone bonuses
        if grasped and not self._milestones["grasped"]:
            self._milestones["grasped"] = True
            reward += 20.0
        if grasped and float(t_pos[2]) >= LIFT_Z_CLEAR and not self._milestones["lifted"]:
            self._milestones["lifted"] = True
            reward += 25.0
        if grasped and poured_frac >= S.POUR_SUCCESS_FRACTION and not self._milestones["poured"]:
            self._milestones["poured"] = True
            reward += 40.0

        stage = self._current_stage()
        grasp_yaw_tgt = self._grasp_yaw_target()
        pour_yaw_tgt = self._pour_yaw_target()
        app_dir = np.array([math.cos(grasp_yaw_tgt), math.sin(grasp_yaw_tgt), 0.0])

        reward -= 0.05
        if stage == 0:
            yaw_err = abs(_wrap_angle(ee_yaw - grasp_yaw_tgt))
            grasp_pt = np.array([t_grasp[0], t_grasp[1], S.SIDE_GRASP_HEIGHT])
            rel = ee_p - grasp_pt
            along = float(np.dot(rel[:2], app_dir[:2]))
            lat = float(np.linalg.norm(rel[:2] - along * app_dir[:2]))
            z_err = abs(float(rel[2]))
            corridor = (
                math.exp(-((lat / 0.022) ** 2))
                * math.exp(-((z_err / 0.022) ** 2))
                * math.exp(-((yaw_err / 0.25) ** 2))
            )
            tgt = grasp_pt - (1.0 - corridor) * 0.068 * app_dir
            dist = float(np.linalg.norm(ee_p - tgt))
            aligned = lat < 0.018 and z_err < 0.018 and yaw_err < 0.22 and abs(ee_tilt) < 0.15
            near_grasp = float(np.linalg.norm(ee_p - grasp_pt)) < 0.020 and aligned

            reward += (
                0.35 * math.exp(-10.0 * dist)
                + 0.12 * math.exp(-3.0 * yaw_err)
                + 0.08 * math.exp(-5.0 * abs(ee_tilt))
            )
            if near_grasp:
                reward += 0.35 * close_frac
            else:
                reward += 0.08 * math.exp(-3.0 * close_frac)

        elif stage == 1:
            d_xy = float(np.linalg.norm(t_pos[:2] - slot_p[:2]))
            lift_prog = float(np.clip((t_pos[2] - S.TUBE_REST_Z) / (LIFT_Z_CLEAR - S.TUBE_REST_Z), 0.0, 1.0))
            reward += 0.25 + 0.45 * lift_prog + 0.12 * math.exp(-15.0 * d_xy) + 0.08 * math.exp(-5.0 * abs(ee_tilt))

        elif stage == 2:
            d_pour = float(np.linalg.norm(ee_p - pour_p))
            yaw_err = abs(_wrap_angle(ee_yaw - pour_yaw_tgt))
            reward += (
                0.40
                + 0.35 * math.exp(-6.0 * d_pour)
                + 0.15 * math.exp(-2.5 * yaw_err)
                + 0.10 * math.exp(-5.0 * abs(ee_tilt))
            )

        else:  # stage == 3: tilt & pour cleanly into dish
            d_pour = float(np.linalg.norm(ee_p - pour_p))
            yaw_err = abs(_wrap_angle(ee_yaw - pour_yaw_tgt))
            tilt_err = abs(ee_tilt - POUR_TILT_TARGET)
            reward += (
                0.60
                + 0.20 * math.exp(-12.0 * d_pour)
                + 0.10 * math.exp(-3.0 * yaw_err)
                + 0.35 * math.exp(-1.5 * tilt_err)
            )

        # Safety & smoothness penalties
        if env_col_delta > 0:
            reward -= 0.15 * min(env_col_delta, 3)
        if self_col_delta > 0:
            reward -= 0.40 * min(self_col_delta, 3)
        if not ik_ok:
            reward -= 0.05
        reward -= 0.015 * float(np.sum((action - self._prev_action) ** 2))
        reward -= 0.005 * float(np.sum(action ** 2))

        # Terminal success: >= 80% poured, <= 10% spilled, still holding tube (hold 3 steps -> ~88-95% poured)
        if self.sim.is_task_success():
            self._success_dwell += 1
            if self._success_dwell >= 3:
                rem = max(0, self.max_steps - self._step_count)
                return (reward + 150.0 + 1.5 * rem) * 0.02, True, ""
        else:
            self._success_dwell = 0

        # Early failure terminations
        if spilled_frac > 0.20:
            return (reward - 12.0) * 0.02, True, "excess_spill"
        if not grasped and self.sim.tube_tilt_rad(src) > math.radians(55.0):
            return (reward - 10.0) * 0.02, True, "tipped_tube"
        if self._milestones["lifted"] and not grasped and float(t_pos[2]) < 0.05:
            return (reward - 10.0) * 0.02, True, "dropped_tube"

        return reward * 0.02, False, ""

    def render(self):
        return self.sim.render("wrist", self.rgb_w, self.rgb_h)

    def close(self):
        self.sim.close()
