"""Render media for the project website (run in the `mujoco` conda env).

Every clip is one held-out student episode from the report's evaluation suites
(scripts/paper_figs/paper_evals.py: same seeds, slots and randomization).

Writes website/assets/:
  video/<clip>.mp4, <clip>.webp  50 fps external view with a wrist-camera inset, and its poster frame
  video/hero.mp4, hero.webp      the three nominal-slot clips back to back
  data/clips.json                per-frame [phase, poured, spilled, close-up cut(, hero slot)] for the video overlays
  scrub/<clip>/                  per-control-step frames for the interactive viewer:
                                   ext_XX.webp, and sprite sheets rgb.webp, depth.webp, ideal.webp
  img/                           setup close-ups and randomized wrist views (from outputs/paper_figs_raw)

Usage:
  MUJOCO_GL=egl python scripts/site/render_site_media.py            # everything
  MUJOCO_GL=egl python scripts/site/render_site_media.py slot2 hero # selected parts
  MUJOCO_GL=egl python scripts/site/render_site_media.py --test     # camera framing previews only
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "paper_figs"))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import pour_sim.env as env_mod  # noqa: E402
from paper_evals import DEV, SEED, load_student, rand_cfg  # noqa: E402
from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, PourEnv  # noqa: E402

SITE = ROOT / "website" / "assets"
RAW = ROOT / "outputs" / "paper_figs_raw"
FPS = 50                      # one frame per 20 ms simulator step (5 per 10 Hz policy step)
W, H = 1280, 720
INSET_W, INSET_H, INSET_PAD, INSET_BORDER = 400, 250, 28, 3
HOLD_S = 0.8                  # freeze the last frame this long
DEPTH_LO, DEPTH_HI = 0.05, 0.70
INVALID = np.array([0.80, 0.80, 0.80])
PHASES = ["grasp", "lift", "transfer", "pour"]
# viridis at 0, 0.1, ..., 1 (the paper figures' depth colormap; matplotlib is not in the `mujoco` env)
_VIRIDIS = np.array([[0x44, 0x01, 0x54], [0x48, 0x24, 0x75], [0x41, 0x44, 0x87], [0x35, 0x5f, 0x8d],
                     [0x2a, 0x78, 0x8e], [0x21, 0x91, 0x8c], [0x22, 0xa8, 0x84], [0x44, 0xbf, 0x70],
                     [0x7a, 0xd1, 0x51], [0xbd, 0xdf, 0x26], [0xfd, 0xe7, 0x25]], dtype=np.float32) / 255.0

EXT_CAM = dict(lookat=(0.32, 0.0, 0.15), distance=0.90, azimuth=154.0, elevation=-22.0)

# name -> (suite, episode). Episode ids index the 60-episode held-out suites (slot = ep % 3).
CLIPS = {
    "slot1": ("nominal", 0),
    "slot2": ("nominal", 1),
    "slot3": ("nominal", 2),
    "randomized": ("randomized", 4),
    "failure": ("randomized", 22),
}
SCRUB_CLIPS = ("slot2",)
# clips that cut to a low close-up of the dish once the pour phase starts: (distance, azimuth, elevation)
POUR_CLOSEUP = {"failure": (0.42, 120.0, -10.0)}


def free_cam(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = distance, azimuth, elevation
    return c


def render_cam(sim, cam, w=W, h=H) -> np.ndarray:
    r = sim._get_renderer(w, h)
    r.disable_depth_rendering()
    r.disable_segmentation_rendering()
    r.update_scene(sim.data, camera=cam)
    return r.render().copy()


def depth_rgb(z_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.clip((z_m - DEPTH_LO) / (DEPTH_HI - DEPTH_LO), 0.0, 1.0)
    xs = np.linspace(0.0, 1.0, len(_VIRIDIS))
    out = np.stack([np.interp(x, xs, _VIRIDIS[:, c]) for c in range(3)], axis=-1)
    out[~valid] = INVALID
    return (out * 255).astype(np.uint8)


def sensor_depth_rgb(d_u16: np.ndarray) -> np.ndarray:
    return depth_rgb(d_u16.astype(np.float32) / S.GEMINI305_DEPTH_SCALE, d_u16 > 0)


def ideal_depth_rgb(z: np.ndarray) -> np.ndarray:
    valid = np.isfinite(z) & (z >= S.GEMINI305_DEPTH_MIN_M) & (z <= S.GEMINI305_DEPTH_MAX_M)
    return depth_rgb(np.nan_to_num(z), valid)


def with_inset(ext: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    out = ext.copy()
    x1, y0 = W - INSET_PAD, INSET_PAD          # top-right: the dish sits bottom-right in this view
    x0, y1 = x1 - INSET_W, y0 + INSET_H
    b = INSET_BORDER
    out[y0 - b:y1 + b, x0 - b:x1 + b] = 255
    out[y0:y1, x0:x1] = wrist
    return out


class DepthTap:
    """Wrap the env depth model so we also keep the ideal depth of the last frame."""

    def __init__(self):
        self.last = None
        self.orig = env_mod.simulate_gemini305_depth

    def __call__(self, depth_m, mask, rng, randomize=True):
        out = self.orig(depth_m, mask, rng, randomize=randomize)
        self.last = depth_m.copy()
        return out


def write_mp4(path: Path, frames, fps=FPS, crf=22) -> None:
    w = imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=16, pixelformat="yuv420p",
                           ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"])
    for f in frames:
        w.append_data(f)
    w.close()


def save_webp(path: Path, arr: np.ndarray, size=None, quality=82, lossless=False) -> None:
    im = Image.fromarray(arr)
    if size is not None:
        im = im.resize(size, Image.LANCZOS)
    im.save(path, "WEBP", quality=quality, lossless=lossless, method=6)


@torch.no_grad()
def record(name: str, pol) -> dict:
    suite, ep = CLIPS[name]
    visual = suite == "randomized"
    tap = DepthTap()
    env_mod.simulate_gemini305_depth = tap
    env = PourEnv(grasp_mode="side", layout="shared", rand_cfg=rand_cfg(visual), randomize=True, render_rgb=True,
                  augment_images=visual, action_delay_prob=0.10, proprio_noise_std=0.5, seed=SEED)
    obs, _ = env.reset(seed=SEED + ep * 29, options={"slot_idx": ep % S.N_SLOTS})
    sim, cam = env.sim, free_cam(**EXT_CAM)
    close_cam = None
    if name in POUR_CLOSEUP:
        dist, az, el = POUR_CLOSEUP[name]
        close_cam = free_cam(sim.dish_pos() + np.array([0.0, 0.0, 0.06]), dist, az, el)

    frames, fmeta = [], []
    last_ext = [None]
    cut = [False]

    def grab():
        stage = env._current_stage()
        cut[0] = cut[0] or (close_cam is not None and stage == 3)
        ext = render_cam(sim, cam)
        last_ext[0] = ext
        shown = render_cam(sim, close_cam) if cut[0] else ext
        frames.append(with_inset(shown, sim.render("wrist", INSET_W, INSET_H)))
        fmeta.append([stage, round(sim.target_poured_fraction(), 4), round(sim.spilled_fraction(), 4), int(cut[0])])

    grab()
    orig_step = sim.step

    def tapped_step(n: int = 1):
        orig_step(n)
        grab()

    sim.step = tapped_step

    scrub = {k: [] for k in ("ext", "rgb", "depth", "ideal", "stage", "poured", "spill")}
    h = pol.init_hidden(1, DEV)
    prev = torch.zeros((1, ACT_DIM), device=DEV)
    info = {}
    for step in range(env.max_steps):
        scrub["ext"].append(last_ext[0])
        scrub["rgb"].append(obs["rgb"])
        scrub["depth"].append(obs["depth"])
        scrub["ideal"].append(tap.last)
        scrub["stage"].append(env._current_stage())
        scrub["poured"].append(round(sim.target_poured_fraction(), 4))
        scrub["spill"].append(round(sim.spilled_fraction(), 4))
        mean, _, _, h = pol.forward_step(
            torch.from_numpy(obs["rgb"]).unsqueeze(0).to(DEV), torch.from_numpy(obs["depth"]).unsqueeze(0).to(DEV),
            torch.from_numpy(obs["proprio"]).unsqueeze(0).to(DEV), prev, h)
        act = np.clip(mean.squeeze(0).cpu().numpy(), -1, 1).astype(np.float32)
        obs, _, term, trunc, info = env.step(act)
        prev = torch.from_numpy(act).unsqueeze(0).to(DEV)
        if term or trunc:
            break
    # final observation, so the viewer ends on the finished pour
    scrub["ext"].append(last_ext[0])
    scrub["rgb"].append(obs["rgb"])
    scrub["depth"].append(obs["depth"])
    scrub["ideal"].append(tap.last)
    scrub["stage"].append(env._current_stage())
    scrub["poured"].append(round(sim.target_poured_fraction(), 4))
    scrub["spill"].append(round(sim.spilled_fraction(), 4))

    sim.step = orig_step
    env.close()
    env_mod.simulate_gemini305_depth = tap.orig

    result = {
        "name": name, "suite": suite, "episode": ep, "slot": info["active_slot"],
        "success": bool(info["task_success"]), "poured": float(info["poured_fraction"]),
        "spilled": float(info["spilled_fraction"]), "fail_reason": info["fail_reason"] or "",
        "steps": step + 1,
    }
    print(f"[{name}] {suite} ep {ep} {result['slot']} success={result['success']} steps={result['steps']} "
          f"poured={result['poured']*100:.1f}% spill={result['spilled']*100:.1f}% {result['fail_reason']}", flush=True)
    return {"frames": frames, "fmeta": fmeta, "scrub": scrub, "result": result}


def hold(frames, fmeta):
    n = int(HOLD_S * FPS)
    return frames + [frames[-1]] * n, fmeta + [fmeta[-1]] * n


def export_clip(name: str, rec: dict) -> dict:
    frames, fmeta = hold(rec["frames"], rec["fmeta"])
    write_mp4(SITE / "video" / f"{name}.mp4", frames)
    save_webp(SITE / "video" / f"{name}.webp", frames[0], quality=80)
    return {**rec["result"], "fps": FPS, "frames": fmeta}


def export_scrub(name: str, rec: dict) -> dict:
    sc = rec["scrub"]
    d = SITE / "scrub" / name
    d.mkdir(parents=True, exist_ok=True)
    for i, ext in enumerate(sc["ext"]):
        save_webp(d / f"ext_{i:02d}.webp", ext, size=(960, 540), quality=80)
    sheets = {
        "rgb": np.concatenate(sc["rgb"], axis=0),
        "depth": np.concatenate([sensor_depth_rgb(x) for x in sc["depth"]], axis=0),
        "ideal": np.concatenate([ideal_depth_rgb(x) for x in sc["ideal"]], axis=0),
    }
    for k, sheet in sheets.items():
        save_webp(d / f"{k}.webp", sheet, quality=92)
    return {**rec["result"], "n": len(sc["ext"]), "frame_w": 256, "frame_h": 160,
            "stage": sc["stage"], "poured": sc["poured"], "spill": sc["spill"]}


def export_hero(recs: dict) -> dict:
    """slot1 -> slot2 -> slot3 with a short crossfade between episodes."""
    fade = int(0.3 * FPS)
    frames, fmeta = [], []
    for i, name in enumerate(("slot1", "slot2", "slot3")):
        f, m = hold(recs[name]["frames"], recs[name]["fmeta"])
        m = [x + [i] for x in m]
        if frames:
            a, b = frames[-fade:], f[:fade]
            frames[-fade:] = [((1 - t) * x.astype(np.float32) + t * y.astype(np.float32)).astype(np.uint8)
                              for t, x, y in zip(np.linspace(0, 1, fade), a, b)]
            fmeta[-fade:] = m[:fade]
            f, m = f[fade:], m[fade:]
        frames += f
        fmeta += m
    write_mp4(SITE / "video" / "hero.mp4", frames, crf=21)
    save_webp(SITE / "video" / "hero.webp", frames[0], quality=82)
    return {"fps": FPS, "frames": fmeta, "slots": ["slot_1", "slot_2", "slot_3"]}


def export_stills() -> None:
    d = SITE / "img"
    d.mkdir(parents=True, exist_ok=True)
    setup = np.load(RAW / "setup.npz")
    for k in ("overview", "gripper", "rack", "dish"):
        save_webp(d / f"setup_{k}.webp", setup[k], quality=85)
    cl = np.load(RAW / "closeups.npz")
    for k in cl.files:
        save_webp(d / f"{k}.webp", cl[k], size=(600, 600), quality=85)
    dr = np.load(RAW / "dr_views.npz")
    for i in range(dr["rgb0"].shape[0]):
        save_webp(d / f"dr{i}_rgb0.webp", dr["rgb0"][i], quality=92)
        save_webp(d / f"dr{i}_rgb1.webp", dr["rgb1"][i], quality=92)
        save_webp(d / f"dr{i}_depth1.webp", sensor_depth_rgb(dr["depth1"][i]), quality=92)
        save_webp(d / f"dr{i}_ideal1.webp", ideal_depth_rgb(dr["ideal1"][i]), quality=92)
    print("stills done", flush=True)


def test_framing() -> None:
    d = ROOT / "outputs" / "site_test"
    d.mkdir(parents=True, exist_ok=True)
    env = PourEnv(grasp_mode="side", layout="shared", randomize=False, render_rgb=False, seed=0)
    for slot in (0, 2):
        env.reset(seed=0, options={"slot_idx": slot})
        for j, (dist, az, el) in enumerate(((1.02, 156.0, -21.0), (0.92, 156.0, -22.0), (0.85, 150.0, -24.0))):
            cam = free_cam(lookat=(0.33, 0.0, 0.17), distance=dist, azimuth=az, elevation=el)
            ext = render_cam(env.sim, cam)
            imageio.imwrite(d / f"frame_s{slot}_v{j}.png", with_inset(ext, env.sim.render("wrist", INSET_W, INSET_H)))
    env.close()
    print("wrote", d)


def main(argv: list[str]) -> None:
    if "--test" in argv:
        test_framing()
        return
    parts = [a for a in argv if not a.startswith("--")] or [*CLIPS, "hero", "stills"]
    for sub in ("video", "data", "scrub", "img"):
        (SITE / sub).mkdir(parents=True, exist_ok=True)
    meta_path = SITE / "data" / "clips.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"clips": {}, "scrub": {}}

    need = set(p for p in parts if p in CLIPS)
    if "hero" in parts:
        need |= {"slot1", "slot2", "slot3"}
    pol = load_student() if need else None
    recs = {}
    for name in CLIPS:
        if name not in need:
            continue
        recs[name] = record(name, pol)
        if name in parts:
            meta["clips"][name] = export_clip(name, recs[name])
            if name in SCRUB_CLIPS:
                meta["scrub"][name] = export_scrub(name, recs[name])
    if "hero" in parts:
        meta["hero"] = export_hero(recs)
    if "stills" in parts:
        export_stills()
    meta_path.write_text(json.dumps(meta, separators=(",", ":")))
    print("wrote", meta_path, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
