"""Render raw frames for the report figures (run in the `mujoco` conda env).

Writes outputs/paper_figs_raw/:
  rollout.npz   -- one held-out nominal-appearance student rollout: external view, wrist RGB,
                   policy depth input, ideal depth, tube mask, stage/poured/spill per step
  setup.npz     -- nominal scene at the ready pose: overview + close-ups
  dr_views.npz  -- wrist RGB / ideal depth / sensor depth for several full-DR scenes (t=0 and pre-grasp)

Usage: MUJOCO_GL=egl python scripts/paper_figs/render_frames.py [--ext-test]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pour_sim.env as env_mod  # noqa: E402
from paper_evals import DEV, SEED, load_student, rand_cfg  # noqa: E402
from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, PourEnv  # noqa: E402
from pour_sim.randomization import simulate_gemini305_depth  # noqa: E402

OUT = ROOT / "outputs" / "paper_figs_raw"
EXT_W, EXT_H = 1200, 750


def free_cam(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def render_cam(sim, cam, w=EXT_W, h=EXT_H) -> np.ndarray:
    r = sim._get_renderer(w, h)
    r.disable_depth_rendering()
    r.disable_segmentation_rendering()
    r.update_scene(sim.data, camera=cam)
    return r.render().copy()


EXT_CAM = dict(lookat=(0.31, 0.0, 0.19), distance=1.02, azimuth=156.0, elevation=-21.0)


class DepthTap:
    """Wrap the env depth model so we also keep the ideal depth and tube mask of the last frame."""

    def __init__(self):
        self.last = None
        self.orig = env_mod.simulate_gemini305_depth

    def __call__(self, depth_m, mask, rng, randomize=True):
        out = self.orig(depth_m, mask, rng, randomize=randomize)
        self.last = (depth_m.copy(), None if mask is None else mask.copy())
        return out


@torch.no_grad()
def rollout(ep: int = 1) -> None:
    tap = DepthTap()
    env_mod.simulate_gemini305_depth = tap
    pol = load_student()
    env = PourEnv(grasp_mode="side", layout="shared", rand_cfg=rand_cfg(False), randomize=True, render_rgb=True,
                  augment_images=False, action_delay_prob=0.10, proprio_noise_std=0.5, seed=SEED)
    obs, _ = env.reset(seed=SEED + ep * 29, options={"slot_idx": ep % S.N_SLOTS})
    h = pol.init_hidden(1, DEV)
    prev = torch.zeros((1, ACT_DIM), device=DEV)
    cam = free_cam(**EXT_CAM)
    rec = {k: [] for k in ("ext", "rgb", "depth", "ideal", "mask", "stage", "poured", "spill")}
    closeups = {}
    for step in range(env.max_steps):
        rec["ext"].append(render_cam(env.sim, cam))
        rec["rgb"].append(obs["rgb"])
        rec["depth"].append(obs["depth"])
        rec["ideal"].append(tap.last[0])
        rec["mask"].append(tap.last[1])
        rec["stage"].append(int(round(float(obs["aux"][11]) * 3)))
        if step in CLOSEUP_STEPS:
            ee = env.sim.ee_pos()
            for j, (az, el, dist) in enumerate(CLOSEUP_VIEWS):
                closeups[f"closeup_t{step}_v{j}"] = render_cam(env.sim, free_cam(ee, dist, az, el), 900, 900)
        mean, _, _, h = pol.forward_step(
            torch.from_numpy(obs["rgb"]).unsqueeze(0).to(DEV), torch.from_numpy(obs["depth"]).unsqueeze(0).to(DEV),
            torch.from_numpy(obs["proprio"]).unsqueeze(0).to(DEV), prev, h)
        act = np.clip(mean.squeeze(0).cpu().numpy(), -1, 1).astype(np.float32)
        obs, _, term, trunc, info = env.step(act)
        rec["poured"].append(float(info["poured_fraction"]))
        rec["spill"].append(float(info["spilled_fraction"]))
        prev = torch.from_numpy(act).unsqueeze(0).to(DEV)
        if term or trunc:
            break
    rec["ext"].append(render_cam(env.sim, cam))
    print(f"rollout ep {ep}: success={info['task_success']} steps={step+1} poured={info['poured_fraction']:.3f}")
    env.close()
    env_mod.simulate_gemini305_depth = tap.orig
    np.savez_compressed(OUT / "rollout.npz", success=info["task_success"], episode=ep,
                        **{k: np.asarray(v) for k, v in rec.items()})
    np.savez_compressed(OUT / "closeups.npz", **closeups)


CLOSEUP_STEPS = (14, 20)
CLOSEUP_VIEWS = ((250.0, -12.0, 0.30), (120.0, -15.0, 0.30), (200.0, -25.0, 0.34))


def setup() -> None:
    env = PourEnv(grasp_mode="side", layout="shared", randomize=False, render_rgb=True, seed=0)
    env.reset(seed=0, options={"slot_idx": 1})
    sim = env.sim
    rack, _ = sim.rack_pose()
    dish = sim.dish_pos()
    ee = sim.ee_pos()
    frames = {
        "overview": render_cam(sim, free_cam(**EXT_CAM)),
        "gripper": render_cam(sim, free_cam(lookat=ee + np.array([0.0, 0.0, 0.01]), distance=0.32, azimuth=205.0,
                                             elevation=-18.0), 900, 900),
        "rack": render_cam(sim, free_cam(lookat=np.array([rack[0], rack[1], 0.05]), distance=0.36, azimuth=150.0,
                                          elevation=-28.0), 900, 900),
        "dish": render_cam(sim, free_cam(lookat=np.array([dish[0], dish[1], 0.03]), distance=0.26, azimuth=170.0,
                                          elevation=-30.0), 900, 900),
    }
    env.close()
    np.savez_compressed(OUT / "setup.npz", **frames)
    print("setup done")


@torch.no_grad()
def dr_views(n: int = 6, pregrasp_step: int = 14) -> None:
    """Full-DR scenes: keep t=0 and a pre-grasp frame (policy drives the arm in)."""
    tap = DepthTap()
    env_mod.simulate_gemini305_depth = tap
    pol = load_student()
    env = PourEnv(grasp_mode="side", layout="shared", rand_cfg=rand_cfg(True), randomize=True, render_rgb=True,
                  augment_images=True, action_delay_prob=0.10, proprio_noise_std=0.5, seed=SEED)
    out = {k: [] for k in ("rgb0", "depth0", "ideal0", "rgb1", "depth1", "ideal1", "stage1")}
    for ep in range(n):
        obs, _ = env.reset(seed=SEED + ep * 29, options={"slot_idx": ep % S.N_SLOTS})
        out["rgb0"].append(obs["rgb"]); out["depth0"].append(obs["depth"]); out["ideal0"].append(tap.last[0])
        h = pol.init_hidden(1, DEV)
        prev = torch.zeros((1, ACT_DIM), device=DEV)
        for step in range(pregrasp_step):
            mean, _, _, h = pol.forward_step(
                torch.from_numpy(obs["rgb"]).unsqueeze(0).to(DEV), torch.from_numpy(obs["depth"]).unsqueeze(0).to(DEV),
                torch.from_numpy(obs["proprio"]).unsqueeze(0).to(DEV), prev, h)
            act = np.clip(mean.squeeze(0).cpu().numpy(), -1, 1).astype(np.float32)
            obs, *_ = env.step(act)
            prev = torch.from_numpy(act).unsqueeze(0).to(DEV)
        out["rgb1"].append(obs["rgb"]); out["depth1"].append(obs["depth"]); out["ideal1"].append(tap.last[0])
        out["stage1"].append(int(round(float(obs["aux"][11]) * 3)))
    env.close()
    env_mod.simulate_gemini305_depth = tap.orig
    np.savez_compressed(OUT / "dr_views.npz", **{k: np.asarray(v) for k, v in out.items()})
    print("dr views done")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--ext-test" in sys.argv:
        env = PourEnv(grasp_mode="side", layout="shared", randomize=False, render_rgb=False, seed=0)
        env.reset(seed=0, options={"slot_idx": 1})
        import imageio.v2 as imageio
        imageio.imwrite(OUT / "ext_test.png", render_cam(env.sim, free_cam(**EXT_CAM), 600, 375))
        print(env.sim.rack_pose(), env.sim.dish_pos(), env.sim.ee_pos())
        env.close()
    else:
        parts = [a for a in sys.argv[1:] if not a.startswith("--")] or ["rollout", "setup", "dr_views"]
        for p in parts:
            {"rollout": rollout, "setup": setup, "dr_views": dr_views}[p]()
