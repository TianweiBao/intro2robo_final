"""ROS-free core for deploying the PiPER-X wrist RGB-D pour policy on hardware.

Shared by:
  - deploy/ros2_pour_node.py        (real PiPER-X + Gemini 305 over ROS 2)
  - deploy/check_wrist_cam.py       (real-vs-sim wrist camera alignment check)
  - deploy/sim_closed_loop_test.py  (this exact code path, closed loop in MuJoCo)

Conventions that must match the sim (pour_sim/env.py):
  - Policy RGB:   256x160 uint8, resized from the 16:10 Gemini 305 color stream (94 x 68 deg FOV).
  - Policy depth: 256x160 uint16 in 0.1 mm units, 0 = invalid, valid only in [0.055, 1.20] m.
                  Must be aligned to color (D2C). Point-sampled (nearest), like the sim renderer.
  - Gripper:      the sim/policy use the finger HALF-opening (0.032 m open, 0.010 m closed).
                  The agx_arm_ctrl driver uses the TOTAL width (0..0.1 m) = 2 x half-opening.
  - Joints:       joint1..joint6 in radians, zero/sign convention of AgileX agx_arm_urdf
                  (checked at startup against the driver's /feedback/tcp_pose).
  - Actions:      6-D [dx, dy, dz, dyaw, droll, grip] in [-1, 1], integrated on a commanded
                  grasp_center pose exactly like PourEnv.step, then solved to joints with GripperIK.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, ACTION_SCALE, AUX_DIM, CAM_AUX_SCALE, PROPRIO_DIM, VIS_AUX_DIM  # noqa: E402
from pour_sim.ik import GripperIK, extract_angles_for_mode  # noqa: E402
from pour_sim.sim import POUR_SCENE_SHARED_XML  # noqa: E402
from rl.networks import VisualStudentPolicy  # noqa: E402

DEFAULT_CKPT = ROOT / "outputs" / "pour_rl_piperx_wrist" / "visual_dagger_best.pt"
POLICY_SIZE = (int(S.GEMINI305_RGB_SIZE[0]), int(S.GEMINI305_RGB_SIZE[1]))  # (W, H) = (256, 160)
POLICY_ASPECT = POLICY_SIZE[0] / POLICY_SIZE[1]  # 1.6 (16:10)

SIM_POLICY_HZ = 10.0       # training control rate (PourEnv: 5 substeps x 0.02 s)
SIM_MAX_STEPS = 135        # PourEnv episode length
SIM_MAX_STEP_DQ = 0.35     # rad: per-step joint change cap in PourEnv.step

GRIP_OPEN_HALF = float(S.GRIPPER_CMD_OPEN_SIDE)   # 0.032 m -> 64 mm total width
GRIP_CLOSED_HALF = float(S.GRIPPER_CMD_CLOSED)    # 0.010 m -> 20 mm total width (squeezes the 29.4 mm tube)


# ----------------------------------------------------------------------------------------------
# Image conversion (duck-typed on sensor_msgs/Image fields, so it is testable without ROS)
# ----------------------------------------------------------------------------------------------
_ENCODINGS = {
    "rgb8": (np.uint8, 3),
    "bgr8": (np.uint8, 3),
    "rgba8": (np.uint8, 4),
    "bgra8": (np.uint8, 4),
    "mono8": (np.uint8, 1),
    "8uc1": (np.uint8, 1),
    "16uc1": (np.uint16, 1),
    "mono16": (np.uint16, 1),
    "32fc1": (np.float32, 1),
}


def ros_image_to_numpy(msg) -> np.ndarray:
    """Decode a sensor_msgs/Image into (H, W, C) or (H, W) numpy, honoring row padding and endianness."""
    enc = str(msg.encoding).lower()
    if enc not in _ENCODINGS:
        raise ValueError(f"Unsupported image encoding '{msg.encoding}'")
    dtype, ch = _ENCODINGS[enc]
    dt = np.dtype(dtype).newbyteorder(">" if getattr(msg, "is_bigendian", False) else "<")
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    row_bytes = w * ch * dt.itemsize
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < h * step or step < row_bytes:
        raise ValueError(f"Image buffer too small: {buf.size} bytes for {h}x{step} ({msg.encoding})")
    rows = np.ascontiguousarray(buf[: h * step].reshape(h, step)[:, :row_bytes])
    arr = rows.view(dt).reshape(h, w, ch).astype(dtype, copy=False)
    if enc in ("rgb8", "bgr8", "rgba8", "bgra8"):
        arr = arr[:, :, :3]
        if enc.startswith("bgr"):
            arr = arr[:, :, ::-1]
        return np.ascontiguousarray(arr)
    if enc in ("mono8", "8uc1"):
        return np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr[:, :, 0])


def check_aspect(width: int, height: int, what: str = "color") -> None:
    aspect = width / float(height)
    if abs(aspect - POLICY_ASPECT) > 0.02:
        raise ValueError(
            f"{what} stream is {width}x{height} (aspect {aspect:.3f}); the policy was trained on the 16:10 "
            f"Gemini 305 view (94 x 68 deg). Use a 16:10 profile such as 1280x800."
        )


def rgb_to_policy(rgb: np.ndarray, size: tuple[int, int] = POLICY_SIZE) -> np.ndarray:
    """Full-resolution 16:10 RGB uint8 -> policy RGB (H, W, 3) uint8."""
    h, w = rgb.shape[:2]
    check_aspect(w, h, "color")
    if (w, h) == tuple(size):
        return np.array(rgb, dtype=np.uint8, copy=True)
    return np.array(Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).resize(size, Image.BILINEAR))


def depth_to_policy(depth: np.ndarray, depth_units_m: float, size: tuple[int, int] = POLICY_SIZE) -> np.ndarray:
    """Full-resolution aligned depth -> policy depth (H, W) uint16 in 0.1 mm units, 0 = invalid.

    `depth_units_m` is the metric size of one raw unit (0.001 for uint16 millimeters, 1.0 for float meters).
    Downsampling picks the center pixel of each block (no averaging), matching the sim's point-sampled
    depth renderer and keeping depth edges and stereo holes sharp.
    """
    h, w = depth.shape[:2]
    check_aspect(w, h, "depth")
    ow, oh = int(size[0]), int(size[1])
    rows = np.minimum(((np.arange(oh) + 0.5) * h / oh).astype(np.int64), h - 1)
    cols = np.minimum(((np.arange(ow) + 0.5) * w / ow).astype(np.int64), w - 1)
    raw = depth[rows[:, None], cols[None, :]]
    z = raw.astype(np.float64) * float(depth_units_m)
    valid = np.isfinite(z) & (raw > 0)
    valid &= (z >= S.GEMINI305_DEPTH_MIN_M) & (z <= S.GEMINI305_DEPTH_MAX_M)
    out = np.zeros((oh, ow), dtype=np.uint16)
    out[valid] = np.clip(np.round(z[valid] * S.GEMINI305_DEPTH_SCALE), 1, 65535).astype(np.uint16)
    return out


def center_depth_m(depth: np.ndarray, depth_units_m: float, half: int = 10) -> float:
    """Median valid depth (m) of the central (2*half)^2 patch, for a tape-measure sanity check."""
    h, w = depth.shape[:2]
    patch = depth[h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half].astype(np.float64) * depth_units_m
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else float("nan")


# ----------------------------------------------------------------------------------------------
# Policy wrapper
# ----------------------------------------------------------------------------------------------
@dataclass
class StepOut:
    action: np.ndarray        # raw policy mean in [-1, 1]
    q_target: np.ndarray      # joint1..6 target (rad)
    grip_half: float          # commanded finger half-opening (m); driver width = 2x
    ik_ok: bool
    cmd_pos: np.ndarray       # commanded grasp_center xyz (m, base frame)
    cmd_yaw: float            # rad
    cmd_roll: float           # rad
    aux: np.ndarray           # raw 12-D memory aux prediction
    tube_xyz: np.ndarray      # decoded aux estimates (m / rad / fractions)
    dish_xy: np.ndarray
    rack_xy: np.ndarray
    rack_yaw: float
    poured: float
    grasping: float
    stage: float
    infer_ms: float


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PiperPourPolicy:
    """VisualStudentPolicy + PourEnv action integration + GripperIK, for one real or simulated episode."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_CKPT,
        device: str | None = None,
        speed_scale: float = 1.0,
        joint6_limit_deg: float | None = None,
        cpu_threads: int = 4,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            # torch's default (one thread per core) oversubscribes: ~700 ms/step with 24 threads vs ~8 ms with 4
            # on the lab machine's Core Ultra 9.
            torch.set_num_threads(max(1, int(cpu_threads)))
        self.speed_scale = float(np.clip(speed_scale, 0.1, 1.0))

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        robot, camera = ckpt.get("robot"), ckpt.get("camera")
        if robot != "piper_x" or camera != "gemini305_wrist_rgbd":
            raise ValueError(
                f"{self.ckpt_path} is a robot={robot!r} camera={camera!r} checkpoint; this deploy code needs "
                "a PiPER-X wrist Gemini 305 student (e.g. outputs/pour_rl_piperx_wrist/visual_dagger_best.pt)."
            )
        if "student_state" not in ckpt:
            raise ValueError(f"{self.ckpt_path} has no 'student_state' (a teacher checkpoint cannot run on images).")
        self.ckpt_sha256 = file_sha256(self.ckpt_path)
        self.rgb_w, self.rgb_h = (int(v) for v in ckpt.get("rgb_size", list(POLICY_SIZE)))
        if (self.rgb_w, self.rgb_h) != POLICY_SIZE:
            raise ValueError(f"Checkpoint image size {self.rgb_w}x{self.rgb_h} != {POLICY_SIZE}")

        # Same MJCF as training, so FK/IK are bit-identical to PourEnv.
        self.model = mujoco.MjModel.from_xml_path(str(POUR_SCENE_SHARED_XML))
        self.ik = GripperIK(self.model)
        if joint6_limit_deg is not None:
            lim = math.radians(float(joint6_limit_deg))
            self.ik.lo[5] = max(self.ik.lo[5], -lim)
            self.ik.hi[5] = min(self.ik.hi[5], lim)
        self._flange_sid = self.model.site("flange").id
        key = self.model.key("ready_side")
        self.ready_q = np.asarray(key.qpos, dtype=float)[self.ik.qadr].copy()

        self.ws_low = np.array(S.SHARED_WORKSPACE_LOW, dtype=float)
        self.ws_high = np.array(S.SHARED_WORKSPACE_HIGH, dtype=float)
        self.ws_mid = 0.5 * (self.ws_low + self.ws_high)
        self.ws_half = 0.5 * (self.ws_high - self.ws_low)
        self.yaw_range = S.SIDE_YAW_RANGE
        self.roll_range = S.SIDE_ROLL_RANGE
        # Proprio normalization uses the training joint ranges (not a narrowed joint6 limit).
        jlo = self.model.jnt_range[[self.model.joint(j).id for j in S.ARM_JOINTS], 0]
        jhi = self.model.jnt_range[[self.model.joint(j).id for j in S.ARM_JOINTS], 1]
        self.jnt_mid = 0.5 * (jlo + jhi)
        self.jnt_half = 0.5 * (jhi - jlo)

        self.policy = VisualStudentPolicy(
            proprio_dim=ckpt.get("proprio_dim", PROPRIO_DIM),
            act_dim=ACT_DIM,
            vis_aux_dim=ckpt.get("vis_aux_dim", VIS_AUX_DIM),
            aux_dim=ckpt.get("aux_dim", AUX_DIM),
            vis_dim=128,
            gru_dim=256,
            pretrained_backbone=False,
            freeze_stem=False,
        ).to(self.device)
        self.policy.load_state_dict(ckpt["student_state"])
        self.policy.eval()
        self.reset(self.ready_q)

    # -- kinematics ---------------------------------------------------------------------------
    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """grasp_center position and rotation (base frame) for joint angles q."""
        return self.ik.fk(np.asarray(q, dtype=float))

    def flange_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.ik.fk(np.asarray(q, dtype=float))
        d = self.ik.d
        return d.site_xpos[self._flange_sid].copy(), d.site_xmat[self._flange_sid].reshape(3, 3).copy()

    def yaw_roll(self, q: np.ndarray) -> tuple[float, float]:
        return extract_angles_for_mode(self.fk(q)[1], "side")

    # -- episode --------------------------------------------------------------------------------
    def reset(self, q_now: np.ndarray) -> None:
        """Start a new episode from the measured joint angles (mirrors PourEnv.reset)."""
        self.hidden = self.policy.init_hidden(1, self.device)
        self.prev_action = torch.zeros((1, ACT_DIM), device=self.device)
        self.q_cmd = np.asarray(q_now, dtype=float).copy()
        p, R = self.fk(self.q_cmd)
        self.cmd_pos = p
        self.cmd_yaw, self.cmd_roll = extract_angles_for_mode(R, "side")
        self.cmd_grip = GRIP_OPEN_HALF
        self.steps = 0
        self.grasp_pose: tuple[np.ndarray, float] | None = None  # measured (pos, yaw) when the grasp closed
        self._close_hist: list[tuple[np.ndarray, float]] = []

    def proprio(self, q: np.ndarray, grip_half: float) -> np.ndarray:
        """13-D proprio, identical to PourEnv._get_proprio (without training noise)."""
        p, R = self.fk(q)
        yaw, roll = extract_angles_for_mode(R, "side")
        ee_norm = (p - self.ws_mid) / self.ws_half
        q_norm = (np.asarray(q, dtype=float) - self.jnt_mid) / self.jnt_half
        g_norm = 2.0 * (grip_half - GRIP_OPEN_HALF) / (GRIP_CLOSED_HALF - GRIP_OPEN_HALF) - 1.0
        return np.concatenate(
            [ee_norm, [math.sin(yaw), math.cos(yaw), roll / self.roll_range[1], g_norm], q_norm]
        ).astype(np.float32)

    def _images_to_tensors(self, rgb: np.ndarray, depth_u16: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if rgb.shape != (self.rgb_h, self.rgb_w, 3) or depth_u16.shape != (self.rgb_h, self.rgb_w):
            raise ValueError(f"Expected policy-size images {self.rgb_w}x{self.rgb_h}, got {rgb.shape} / {depth_u16.shape}")
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.uint8)).unsqueeze(0).to(self.device)
        # int32 keeps the encoder on its integer path (0.1 mm units, 0 = invalid), same as sim uint16.
        dep_t = torch.from_numpy(depth_u16.astype(np.int32)).unsqueeze(0).to(self.device)
        return rgb_t, dep_t

    @torch.no_grad()
    def step(self, rgb: np.ndarray, depth_u16: np.ndarray, q_meas: np.ndarray, grip_half_meas: float) -> StepOut:
        """One policy step: policy-size RGB-D + measured joints/gripper -> next joint and gripper targets."""
        t0 = time.perf_counter()
        rgb_t, dep_t = self._images_to_tensors(rgb, depth_u16)
        prop_t = torch.from_numpy(self.proprio(q_meas, grip_half_meas)).unsqueeze(0).to(self.device)
        mean, _, aux_t, self.hidden = self.policy.forward_step(rgb_t, dep_t, prop_t, self.prev_action, self.hidden)
        action = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
        aux = aux_t.squeeze(0).cpu().numpy().astype(np.float32)
        infer_ms = 1000.0 * (time.perf_counter() - t0)
        self.prev_action = torch.from_numpy(action).unsqueeze(0).to(self.device)

        # Action integration: identical to PourEnv.step (speed_scale = 1 reproduces it exactly).
        k = self.speed_scale
        new_pos = np.clip(self.cmd_pos + action[:3] * ACTION_SCALE[:3] * k, self.ws_low, self.ws_high)
        new_yaw = float(np.clip(self.cmd_yaw + action[3] * ACTION_SCALE[3] * k, *self.yaw_range))
        new_roll = float(np.clip(self.cmd_roll + action[4] * ACTION_SCALE[4] * k, *self.roll_range))
        new_grip = float(GRIP_OPEN_HALF + 0.5 * (action[5] + 1.0) * (GRIP_CLOSED_HALF - GRIP_OPEN_HALF))

        q_next, ik_ok = self.ik.solve(
            new_pos, new_yaw, new_roll, q_init=self.q_cmd, iters=35, tol_pos=1e-3, tol_rot=1e-2, grasp_mode="side"
        )
        if not ik_ok:
            q_alt, alt_ok = self.ik.solve_robust(
                new_pos, new_yaw, new_roll, q_init=self.q_cmd, n_random=3, grasp_mode="side"
            )
            if alt_ok and float(np.max(np.abs(q_alt - self.q_cmd))) <= 0.45:
                q_next, ik_ok = q_alt, True
        if ik_ok:
            dq = q_next - self.q_cmd
            max_dq = float(np.max(np.abs(dq)))
            cap = SIM_MAX_STEP_DQ * k
            if max_dq > cap:
                q_next = self.q_cmd + dq * (cap / max_dq)
                fk_p, fk_R = self.fk(q_next)
                self.cmd_pos = np.clip(fk_p, self.ws_low, self.ws_high)
                self.cmd_yaw, self.cmd_roll = extract_angles_for_mode(fk_R, "side")
            else:
                self.cmd_pos, self.cmd_yaw, self.cmd_roll = new_pos, new_yaw, new_roll
        else:
            q_next = self.q_cmd.copy()
        self.q_cmd = np.asarray(q_next, dtype=float).copy()
        self.cmd_grip = new_grip
        self.steps += 1

        # Remember where the tube was grasped (used by the scripted return-to-rack). Once the fingers have
        # stopped on an object (opening above the closed target and no longer shrinking), use the measured
        # pose at the first step of this close where the opening was already at that final value, i.e.
        # when the fingers reached the tube, before the policy started lifting. Re-opening clears it.
        closing = action[5] > 0.0
        g = float(grip_half_meas)
        if not closing:
            self.grasp_pose = None
            self._close_hist = []
        else:
            self._close_hist.append((np.asarray(q_meas, dtype=float).copy(), g))
            if (
                self.grasp_pose is None
                and len(self._close_hist) >= 2
                and g > GRIP_CLOSED_HALF + 0.002
                and abs(g - self._close_hist[-2][1]) < 0.0005
            ):
                q_touch = next(qh for qh, gh in self._close_hist if abs(gh - g) < 0.0015)
                p_t, R_t = self.fk(q_touch)
                self.grasp_pose = (p_t, float(extract_angles_for_mode(R_t, "side")[0]))

        return StepOut(
            action=action,
            q_target=self.q_cmd.copy(),
            grip_half=new_grip,
            ik_ok=bool(ik_ok),
            cmd_pos=self.cmd_pos.copy(),
            cmd_yaw=float(self.cmd_yaw),
            cmd_roll=float(self.cmd_roll),
            aux=aux,
            tube_xyz=aux[0:3] * self.ws_half + self.ws_mid,
            dish_xy=aux[3:5] * self.ws_half[:2] + self.ws_mid[:2],
            rack_xy=aux[5:7] * self.ws_half[:2] + self.ws_mid[:2],
            rack_yaw=float(math.atan2(float(aux[7]), float(aux[8]))),
            poured=float(aux[9]),
            grasping=float(aux[10]),
            stage=float(aux[11] * 3.0),
            infer_ms=infer_ms,
        )

    @torch.no_grad()
    def predict_camera_targets(self, rgb: np.ndarray, depth_u16: np.ndarray) -> dict[str, np.ndarray]:
        """Single-frame visual head: tube/dish/rack points in the camera optical frame (m) + visibility probs.

        Targets as trained (PourEnv vis_aux): tube grasp point, dish floor + 25 mm, rack base + 30 mm.
        """
        rgb_t, dep_t = self._images_to_tensors(rgb, depth_u16)
        raw = self.policy.aux_head(self.policy.encoder(rgb_t, dep_t)).squeeze(0).cpu().numpy()
        return {
            "tube_cam": raw[0:3] * CAM_AUX_SCALE,
            "dish_cam": raw[3:6] * CAM_AUX_SCALE,
            "rack_cam": raw[6:9] * CAM_AUX_SCALE,
            "visible": 1.0 / (1.0 + np.exp(-raw[9:12])),
        }


# ----------------------------------------------------------------------------------------------
# Episode stop rule (the sim ends episodes with privileged success checks the real robot lacks)
# ----------------------------------------------------------------------------------------------
class StopRule:
    """Stop when the policy's own poured estimate stays above a threshold, or at the step limit."""

    def __init__(self, poured_thresh: float = 0.85, consecutive: int = 3, max_steps: int = SIM_MAX_STEPS):
        self.poured_thresh = float(poured_thresh)
        self.consecutive = int(consecutive)
        self.max_steps = int(max_steps)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.steps = 0

    def update(self, out: StepOut) -> str | None:
        self.steps += 1
        self.count = self.count + 1 if out.poured >= self.poured_thresh else 0
        if self.count >= self.consecutive:
            return "poured_estimate"
        if self.steps >= self.max_steps:
            return "max_steps"
        return None


# ----------------------------------------------------------------------------------------------
# Scripted motions (go to ready, return tube to rack)
# ----------------------------------------------------------------------------------------------
def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def plan_joint_move(
    q0: np.ndarray, q1: np.ndarray, rate_hz: float, max_vel: float = 0.3, min_time: float = 2.0
) -> list[np.ndarray]:
    """Min-jerk joint-space move; duration set so the peak joint speed stays near max_vel (rad/s)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    dist = float(np.max(np.abs(q1 - q0)))
    # Min-jerk peak velocity is 1.875 x average.
    duration = max(min_time, 1.875 * dist / max(max_vel, 1e-3))
    n = max(1, int(math.ceil(duration * rate_hz)))
    return [q0 + min_jerk(k / n) * (q1 - q0) for k in range(1, n + 1)]


def plan_cartesian_move(
    pol: PiperPourPolicy,
    q_init: np.ndarray,
    pose0: tuple[np.ndarray, float, float],
    pose1: tuple[np.ndarray, float, float],
    duration: float,
    rate_hz: float,
) -> list[np.ndarray]:
    """Min-jerk straight-line move of grasp_center (pos, yaw, roll) at the fixed 15 deg pitch."""
    (p0, y0, r0), (p1, y1, r1) = pose0, pose1
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    n = max(1, int(math.ceil(duration * rate_hz)))
    q = np.asarray(q_init, dtype=float).copy()
    out = []
    for k in range(1, n + 1):
        s = min_jerk(k / n)
        p, y, r = p0 + s * (p1 - p0), y0 + s * (y1 - y0), r0 + s * (r1 - r0)
        q_new, ok = pol.ik.solve(p, y, r, q_init=q, iters=60, grasp_mode="side")
        if not ok:
            q_new, ok = pol.ik.solve_robust(p, y, r, q_init=q, n_random=4, grasp_mode="side")
        if not ok or float(np.max(np.abs(q_new - q))) > 0.25:
            raise RuntimeError(f"Scripted IK failed near p={np.round(p, 3)}, yaw={y:.2f}, roll={r:.2f}")
        q = q_new
        out.append(q.copy())
    return out


def plan_return_to_rack(
    pol: PiperPourPolicy,
    q_start: np.ndarray,
    grasp_pose: tuple[np.ndarray, float],
    grip_closed_half: float,
    rate_hz: float,
    clear_z: float = 0.09,
    release_dz: float = 0.010,
    back_off: float = 0.07,
) -> list[tuple[np.ndarray, float]]:
    """Scripted (q, grip_half) waypoints: rise, unroll, carry over the slot, lower, release, back off, ready.

    The slot location is the commanded grasp pose recorded when the policy closed the gripper,
    so the tube goes back into the hole it came from. `clear_z` lifts the tube bottom ~9 cm above
    its seated height (clear of the 62.5 mm rack and 45 mm dish) while carrying. The arm rises before
    unrolling, so the tube does not swing down into the dish rim.
    """
    g_pos, g_yaw = np.asarray(grasp_pose[0], dtype=float), float(grasp_pose[1])
    p_now, R_now = pol.fk(q_start)
    yaw_now, roll_now = extract_angles_for_mode(R_now, "side")
    z_carry = max(float(g_pos[2]) + clear_z, float(p_now[2]))
    above = np.array([g_pos[0], g_pos[1], z_carry])
    release = np.array([g_pos[0], g_pos[1], g_pos[2] + release_dz])
    app = np.array([math.cos(g_yaw), math.sin(g_yaw), 0.0])
    retreat = release - back_off * app

    wps: list[tuple[np.ndarray, float]] = []
    q = np.asarray(q_start, dtype=float).copy()

    def seg(pose0, pose1, duration, grip):
        nonlocal q
        for qq in plan_cartesian_move(pol, q, pose0, pose1, duration, rate_hz):
            wps.append((qq, grip))
        q = wps[-1][0].copy()

    p_up = np.array([p_now[0], p_now[1], z_carry])
    seg((p_now, yaw_now, roll_now), (p_up, yaw_now, roll_now), 1.5, grip_closed_half)                 # rise
    seg((p_up, yaw_now, roll_now), (p_up, yaw_now, 0.0), 2.5, grip_closed_half)                        # unroll
    seg((p_up, yaw_now, 0.0), (above, g_yaw, 0.0), 3.5, grip_closed_half)                              # carry
    seg((above, g_yaw, 0.0), (release, g_yaw, 0.0), 3.0, grip_closed_half)                             # lower
    for _ in range(int(math.ceil(1.0 * rate_hz))):                                                     # release
        wps.append((q.copy(), GRIP_OPEN_HALF))
    seg((release, g_yaw, 0.0), (retreat, g_yaw, 0.0), 2.0, GRIP_OPEN_HALF)                             # back off
    for qq in plan_joint_move(q, pol.ready_q, rate_hz, max_vel=0.3, min_time=3.0):                     # ready
        wps.append((qq, GRIP_OPEN_HALF))
    return wps


# ----------------------------------------------------------------------------------------------
# Pose check against the driver's TCP feedback
# ----------------------------------------------------------------------------------------------
def quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def compare_flange_pose(
    pol: PiperPourPolicy, q: np.ndarray, tcp_pos: np.ndarray, tcp_quat_xyzw: np.ndarray
) -> dict[str, float]:
    """MuJoCo FK flange pose vs. driver /feedback/tcp_pose (launched with tcp_offset = 0).

    Position and the flange z-axis (joint6 axis) are convention-free; the full rotation error is
    reported for information only, since the driver's flange x/y axes may be defined differently.
    """
    p_fk, R_fk = pol.flange_pose(q)
    R_tcp = quat_xyzw_to_mat(tcp_quat_xyzw)
    z_cos = float(np.clip(np.dot(R_fk[:, 2], R_tcp[:, 2]), -1.0, 1.0))
    rot_cos = float(np.clip((np.trace(R_fk.T @ R_tcp) - 1.0) / 2.0, -1.0, 1.0))
    return {
        "pos_err_m": float(np.linalg.norm(p_fk - np.asarray(tcp_pos, dtype=float))),
        "z_axis_err_deg": math.degrees(math.acos(z_cos)),
        "rot_err_deg": math.degrees(math.acos(rot_cos)),
        "fk_x": float(p_fk[0]),
        "fk_y": float(p_fk[1]),
        "fk_z": float(p_fk[2]),
    }


# ----------------------------------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------------------------------
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class EpisodeRecorder:
    """Per-tick policy inputs/outputs -> <dir>/<stamp>_<tag>.npz plus a .json with run metadata."""

    def __init__(self, out_dir: Path, tag: str, meta: dict):
        self.out_dir = Path(out_dir)
        self.tag = tag
        self.meta = dict(meta)
        self.meta.setdefault("git_commit", git_commit())
        self.meta["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.rows: list[dict] = []
        self.saved_path: Path | None = None

    def add(
        self,
        phase: str,
        rgb: np.ndarray,
        depth: np.ndarray,
        q: np.ndarray,
        grip_width: float,
        q_target: np.ndarray | None = None,
        grip_cmd_width: float | None = None,
        out: StepOut | None = None,
    ) -> None:
        nan6 = np.full(6, np.nan)
        self.rows.append(
            {
                "t": time.time(),
                "phase": phase,
                "rgb": np.asarray(rgb, dtype=np.uint8),
                "depth": np.asarray(depth, dtype=np.uint16),
                "q": np.asarray(q, dtype=np.float64),
                "grip_width": float(grip_width),
                "q_target": nan6 if q_target is None else np.asarray(q_target, dtype=np.float64),
                "grip_cmd_width": np.nan if grip_cmd_width is None else float(grip_cmd_width),
                "action": np.full(ACT_DIM, np.nan) if out is None else out.action.astype(np.float64),
                "aux": np.full(AUX_DIM, np.nan) if out is None else out.aux.astype(np.float64),
                "ik_ok": True if out is None else bool(out.ik_ok),
                "infer_ms": np.nan if out is None else float(out.infer_ms),
            }
        )

    def save(self, extra_meta: dict | None = None) -> Path | None:
        if not self.rows:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.tag}"
        arrays = {k: np.stack([r[k] for r in self.rows]) for k in self.rows[0] if k != "phase"}
        arrays["phase"] = np.array([r["phase"] for r in self.rows])
        np.savez_compressed(stem.with_suffix(".npz"), **arrays)
        meta = dict(self.meta)
        meta["ticks"] = len(self.rows)
        meta.update(extra_meta or {})
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
        self.saved_path = stem.with_suffix(".npz")
        return self.saved_path
