"""Domain randomization & realistic Orbbec Gemini 305 RGB-D noise model for PiperX pouring.

Supports two tiers:
  - Physics/geometry randomization (Stage 1 teacher + Stage 2/3 visual):
      * Random hole selection (`slot_1`, `slot_2`, or `slot_3`) for the single 50 mL tube
      * Rack & dish pose perturbations (±4 cm xy, ±10 deg yaw)
      * Water volume (24–36 mL), tube mass, and gripper/tube friction perturbations
  - Visual & RGB-D randomization (Stage 2 visual DAgger + Stage 3 Asymmetric PPO):
      * #FC9A32 PLA appearance jitter (brightness/shading/speculars around #FC9A32)
      * Clear/frosted polypropylene tube translucency (`pp_clear`, `pp_rim`) and water alpha jitter
      * Bench, floor, robot & wrist-mount material jitter + lighting position/intensity jitter
      * Wrist-mounted Gemini 305 extrinsic jitter (±8 mm, ±2 deg) and FOV jitter (±2 deg)
      * Realistic Gemini 305 stereo depth model: Min-Z cutoff (4.5–7 cm), aligned D2C border,
        range-dependent Gaussian stereo noise (<=1% @ 50 cm), edge silhouette dropout, and
        heavy random depth dropout/corruption on translucent clear polypropylene & water pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from . import specs as S
from .sim import PourSim

LABWARE_BODIES = ("tube_rack", "dish")
FOOTPRINT_HALF = {
    "tube_rack": S.SHARED_TUBE_RACK_HALF,
    "dish": (S.DISH.radius + S.DISH_WALL, S.DISH.radius + S.DISH_WALL),
}
BACKGROUND_MATERIALS = ("bench", "floor", "px_gray", "px_light", "wrist_mount_mat")
PLA_ORANGE_MATERIALS = ("pla_rack", "pla_dish")


@dataclass
class PourRandomizationConfig:
    random_slot: bool = True
    labware_xy: float = 0.04             # +-4 cm
    labware_yaw_deg: float = 10.0        # +-10 deg
    tube_volume_ul: tuple[float, float] = (24000.0, 36000.0)
    # Physics randomization
    tube_mass_scale: tuple[float, float] = (0.75, 1.30)
    tube_friction_scale: tuple[float, float] = (0.80, 1.25)
    # Visual & wrist camera randomization
    visual: bool = True
    color_jitter: float = 0.12
    pla_brightness_scale: tuple[float, float] = (0.86, 1.10)
    pla_rgb_jitter: float = 0.035
    light_scale: tuple[float, float] = (0.60, 1.40)
    light_pos_jitter: float = 0.35
    wrist_cam_pos: float = 0.008         # +-8 mm wrist bracket tolerance
    wrist_cam_rot_deg: float = 2.0       # +-2.0 deg wrist bracket angle tolerance
    fovy_jitter_deg: float = 2.0         # +-2.0 deg FOV tolerance (Gemini 305 spec +-3 deg)
    # Legacy aliases accepted by existing training scripts
    overhead_cam_pos: float = 0.008
    overhead_cam_rot_deg: float = 2.0


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def _rects_overlap(c1, h1, yaw1, c2, h2, yaw2, margin: float) -> bool:
    axes = [np.array([math.cos(a), math.sin(a)]) for a in (yaw1, yaw1 + math.pi / 2, yaw2, yaw2 + math.pi / 2)]
    d = np.asarray(c2) - np.asarray(c1)

    def radius(h, yaw, ax):
        u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        return h[0] * abs(float(u @ ax)) + h[1] * abs(float(v @ ax))

    return all(abs(float(d @ ax)) < radius(h1, yaw1, ax) + radius(h2, yaw2, ax) + margin for ax in axes)


def _small_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    norm = float(np.linalg.norm(axis))
    axis = np.array([0.0, 0.0, 1.0]) if norm < 1e-8 else axis / norm
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, math.radians(float(rng.uniform(-max_deg, max_deg))))
    return q


def randomize_pour_sim(
    sim: PourSim,
    rng: np.random.Generator,
    cfg: PourRandomizationConfig | None = None,
    slot_idx: int | None = None,
) -> dict:
    """Reset and randomize `sim`. Returns sampled episode metadata."""
    cfg = cfg or PourRandomizationConfig()
    m = sim.model

    if slot_idx is None:
        chosen_slot = int(rng.integers(0, S.N_SLOTS)) if cfg.random_slot else 1
    else:
        chosen_slot = int(slot_idx)
    vol = float(rng.uniform(cfg.tube_volume_ul[0], cfg.tube_volume_ul[1]))
    sim.reset(tube_volumes=vol, dish_volume=0.0, slot_idx=chosen_slot)

    # Labware poses within +-labware_xy and +-labware_yaw_deg, non-overlapping and reachable by PiperX.
    rack_base_gid = m.geom("rack_base").id
    footprint_half = {
        "tube_rack": (float(m.geom_size[rack_base_gid, 0]), float(m.geom_size[rack_base_gid, 1])),
        "dish": FOOTPRINT_HALF["dish"],
    }
    nominal = {n: (m.body_pos[m.body(n).id].copy(), m.body_quat[m.body(n).id].copy()) for n in LABWARE_BODIES}
    nom_x_min = min(float(p[0]) for p, _ in nominal.values())
    nom_x_max = max(float(p[0]) for p, _ in nominal.values())
    x_lo = max(0.365, nom_x_min - cfg.labware_xy)
    x_hi = min(0.485, nom_x_max + cfg.labware_xy)

    poses = {}
    for _ in range(100):
        cand = {}
        for n in LABWARE_BODIES:
            pos, quat = nominal[n]
            yaw = 2.0 * math.atan2(float(quat[3]), float(quat[0]))
            yaw += math.radians(float(rng.uniform(-cfg.labware_yaw_deg, cfg.labware_yaw_deg)))
            xy = pos[:2] + rng.uniform(-cfg.labware_xy, cfg.labware_xy, size=2)
            xy[0] = float(np.clip(xy[0], x_lo, x_hi))
            # Keep total radius inside comfortable PiperX 15-deg pitched side-grasp envelope [0.39, 0.51] m
            r_xy = float(np.hypot(xy[0], xy[1]))
            if r_xy < 0.395:
                xy = xy * (0.395 / max(r_xy, 1e-6))
            elif r_xy > 0.505:
                xy = xy * (0.505 / r_xy)
            cand[n] = (xy, yaw)
        (a, pa), (b, pb) = cand.items()
        if not _rects_overlap(pa[0], footprint_half[a], pa[1], pb[0], footprint_half[b], pb[1], 0.04):
            poses = cand
            break
    for n, (xy, yaw) in poses.items():
        b = m.body(n).id
        m.body_pos[b, :2] = xy
        m.body_quat[b] = _yaw_quat(yaw)

    # Dynamics randomization on the water tube
    bid = sim.tube_body_ids[S.TUBE_NAME]
    m.body_mass[bid] *= float(rng.uniform(*cfg.tube_mass_scale))
    fscale = float(rng.uniform(*cfg.tube_friction_scale))
    for gid in sim.tube_col_geoms[S.TUBE_NAME]:
        m.geom_friction[gid] *= fscale

    # Visual & wrist camera randomization
    if cfg.visual:
        for name in BACKGROUND_MATERIALS:
            mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            if mid >= 0:
                m.mat_rgba[mid, :3] = np.clip(
                    m.mat_rgba[mid, :3] + rng.uniform(-cfg.color_jitter, cfg.color_jitter, size=3),
                    0.03,
                    0.98,
                )

        # Preserve #FC9A32 printed PLA orange hue while varying brightness, shading, and surface gloss
        base_orange = np.array(S.PRINTED_ORANGE_RGB, dtype=float)
        for name in PLA_ORANGE_MATERIALS:
            mid = m.material(name).id
            b_scale = float(rng.uniform(*cfg.pla_brightness_scale))
            rgb = np.clip(base_orange * b_scale + rng.uniform(-cfg.pla_rgb_jitter, cfg.pla_rgb_jitter, size=3), 0.05, 1.0)
            m.mat_rgba[mid, :3] = rgb
            m.mat_specular[mid] = float(rng.uniform(0.14, 0.45))
            m.mat_shininess[mid] = float(rng.uniform(0.20, 0.55))

        # Vary clear/frosted 50 mL polypropylene tube translucency & rim brightness
        pp_mid = m.material("pp_clear").id
        m.mat_rgba[pp_mid, :3] = np.clip(m.mat_rgba[pp_mid, :3] + rng.uniform(-0.05, 0.05, size=3), 0.78, 1.0)
        m.mat_rgba[pp_mid, 3] = float(rng.uniform(0.26, 0.52))
        rim_mid = m.material("pp_rim").id
        m.mat_rgba[rim_mid, :3] = np.clip(m.mat_rgba[rim_mid, :3] + rng.uniform(-0.06, 0.06, size=3), 0.75, 1.0)
        m.mat_rgba[rim_mid, 3] = float(rng.uniform(0.60, 0.92))

        # Vary clear water subtle tint & alpha
        for c in sim.containers.values():
            c.rgb = np.clip(np.array(S.WATER_RGB) + rng.uniform(-0.04, 0.04, size=3), 0.75, 1.0)
            c.alpha = float(rng.uniform(0.12, 0.32))
            sim.visuals.update_container(c)

        for lid in range(m.nlight):
            m.light_diffuse[lid] *= float(rng.uniform(*cfg.light_scale))
            m.light_pos[lid] += rng.uniform(-cfg.light_pos_jitter, cfg.light_pos_jitter, size=3)

        # Wrist camera extrinsic & FOV jitter
        pos_j = max(float(cfg.wrist_cam_pos), 0.0)
        rot_j = max(float(cfg.wrist_cam_rot_deg), 0.0)
        cid = sim.wrist_cam_id
        if pos_j > 0.0:
            m.cam_pos[cid] += rng.uniform(-pos_j, pos_j, size=3)
        if rot_j > 0.0:
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, m.cam_quat[cid].copy(), _small_rotation(rng, rot_j))
            m.cam_quat[cid] = q
        if cfg.fovy_jitter_deg > 0.0:
            m.cam_fovy[cid] += float(rng.uniform(-cfg.fovy_jitter_deg, cfg.fovy_jitter_deg))

    sim.seat_tubes_in_rack()

    return {
        "slot_idx": chosen_slot,
        "active_slot": sim.active_slot,
        "source_tube": sim.source_tube,
        "tube_volume_ul": vol,
        "labware": {n: (xy.tolist(), math.degrees(yaw)) for n, (xy, yaw) in poses.items()},
    }


def augment_rgb(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast real-world Gemini 305 RGB appearance augmentation (brightness/contrast/WB/noise) on uint8 HxWx3."""
    x = img.astype(np.float32) / 255.0
    contrast = float(rng.uniform(0.82, 1.18))
    brightness = float(rng.uniform(-0.08, 0.08))
    wb = rng.uniform(0.93, 1.07, size=(1, 1, 3)).astype(np.float32)
    x = (x - 0.5) * contrast + 0.5 + brightness
    x = x * wb
    noise_std = float(rng.uniform(0.0, 0.025))
    if noise_std > 0.0:
        x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    return np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)


def simulate_gemini305_depth(
    depth_m: np.ndarray,
    translucent_mask: np.ndarray | None,
    rng: np.random.Generator,
    randomize: bool = True,
) -> np.ndarray:
    """Convert raw MuJoCo metric depth (H, W) into realistic Orbbec Gemini 305 aligned depth (uint16).

    Encodes valid depth in 0.1 mm units (`uint16` in [1, 12000], 0 = invalid/missing).
    Models:
      - Min-Z stereo cutoff (4.5-7.0 cm, nominal 5.5 cm) and Max-Z (1.20 m)
      - Depth-to-RGB FOV mismatch border (88x65 deg depth inside 94x68 deg RGB)
      - Range-dependent stereo noise (sigma(z) ~ 0.8 mm + 0.012 * z^2 -> ~3.8 mm @ 50 cm, <=1%)
      - Depth-discontinuity silhouette dropout
      - Heavy random dropout & elevated noise on translucent clear polypropylene tube & water pixels
    """
    h, w = depth_m.shape
    z = depth_m.astype(np.float32, copy=True)

    min_z = float(rng.uniform(0.045, 0.070)) if randomize else S.GEMINI305_DEPTH_MIN_M
    max_z = S.GEMINI305_DEPTH_MAX_M
    valid = np.isfinite(z) & (z >= min_z) & (z <= max_z)

    # Aligned depth-to-color border dead zone (88 deg H x 65 deg V inside 94 deg H x 68 deg V RGB)
    bx = max(1, int(round(w * 0.032)))
    by = max(1, int(round(h * 0.022)))
    valid[:by, :] = False
    valid[h - by :, :] = False
    valid[:, :bx] = False
    valid[:, w - bx :] = False

    if randomize:
        # Global stereo calibration scale/bias jitter
        z = z * float(rng.uniform(0.985, 1.015)) + float(rng.uniform(-0.0025, 0.0025))
        # Range-dependent Gaussian stereo noise (<= 1% at 50 cm)
        k_quad = float(rng.uniform(0.006, 0.016))
        sigma = 0.0006 + k_quad * (np.clip(z, 0.0, max_z) ** 2)
        z = z + rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma

        # Silhouette / occlusion edge dropout
        gx = np.abs(np.diff(depth_m, axis=1, prepend=depth_m[:, :1]))
        gy = np.abs(np.diff(depth_m, axis=0, prepend=depth_m[:1, :]))
        edge = (gx > 0.025) | (gy > 0.025)
        drop_edge = float(rng.uniform(0.30, 0.65))
        valid &= ~(edge & (rng.random(z.shape) < drop_edge))

        # Sparse random stereo matching holes on opaque surfaces (1-4%)
        valid &= rng.random(z.shape) >= float(rng.uniform(0.005, 0.035))

        # Heavy realistic stereo corruption on clear/frosted polypropylene tube & water!
        if translucent_mask is not None and np.any(translucent_mask):
            # Coarse 8x8 block dropout + per-pixel dropout -> 45%..88% of tube depth missing
            gh, gw = max(1, (h + 7) // 8), max(1, (w + 7) // 8)
            block_p = float(rng.uniform(0.25, 0.65))
            blocks = (rng.random((gh, gw)) < block_p).repeat(8, axis=0).repeat(8, axis=1)[:h, :w]
            pix_p = float(rng.uniform(0.30, 0.70))
            tube_drop = translucent_mask & (blocks | (rng.random(z.shape) < pix_p))
            valid &= ~tube_drop
            # Remaining valid clear-tube depth has elevated stereo error (+-15..30 mm)
            tube_noise = rng.normal(0.0, float(rng.uniform(0.012, 0.028)), size=z.shape).astype(np.float32)
            z = np.where(translucent_mask, z + tube_noise, z)
    else:
        # Clean benchmark still models nominal Gemini 305 stereo characteristics & translucent tube dropout
        sigma = 0.0006 + 0.010 * (np.clip(z, 0.0, max_z) ** 2)
        z = z + rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma
        if translucent_mask is not None and np.any(translucent_mask):
            valid &= ~(translucent_mask & (rng.random(z.shape) < 0.55))
            tube_noise = rng.normal(0.0, 0.015, size=z.shape).astype(np.float32)
            z = np.where(translucent_mask, z + tube_noise, z)

    valid &= (z >= min_z) & (z <= max_z)
    out = np.zeros((h, w), dtype=np.uint16)
    out[valid] = np.clip(np.rint(z[valid] * S.GEMINI305_DEPTH_SCALE), 1, int(max_z * S.GEMINI305_DEPTH_SCALE)).astype(
        np.uint16
    )
    return out
