"""Wrist Gemini 305 alignment check: one real RGB-D frame vs. the sim camera at the same joint angles.

Run this on a snapshot recorded at the ready pose, before any live policy run:
    python3 deploy/ros2_pour_node.py --live --ready-only --record deploy_runs
    python deploy/check_wrist_cam.py --snapshot deploy_runs/<stamp>_live.npz

It renders the MuJoCo wrist camera at the snapshot's joint angles (nominal rack and dish) and writes
a 2x3 panel: real RGB | sim RGB | blend, and real depth | sim depth | depth difference. Markers:
yellow = nominal slot/dish/rack positions, cyan/magenta/orange = the policy's single-frame
tube/dish/rack estimates. It then prints:
  - bench depth error (real - sim): checks depth units and camera mount height/pitch,
  - where the policy sees the dish and rack relative to nominal (training covered +-4 cm, +-10 deg),
  - the nominal labware placement in the arm base frame.

Without --snapshot it runs a self-test: a randomized sim scene stands in for the real camera and is
sent through the same 1280x800 / millimeter-depth pipeline as the hardware stream.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from deploy.pour_controller import DEFAULT_CKPT, PiperPourPolicy, depth_to_policy, rgb_to_policy  # noqa: E402
from pour_sim import specs as S  # noqa: E402
from pour_sim.randomization import PourRandomizationConfig, randomize_pour_sim, simulate_gemini305_depth  # noqa: E402
from pour_sim.sim import POUR_SCENE_SHARED_XML, PourSim  # noqa: E402
from scripts.check_pour_scene import colorize_depth_u16  # noqa: E402

W, H = S.GEMINI305_RGB_SIZE
SCALE = 2  # display scale per panel (512x320)


def _font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def set_arm(sim: PourSim, q: np.ndarray, grip_width: float) -> None:
    sim.data.qpos[sim.arm_qadr] = q
    sim.data.qpos[sim.gripper_qadr] = S.gripper_joint_positions(0.5 * grip_width)
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def project(sim: PourSim, p_cam: np.ndarray) -> tuple[float, float] | None:
    """Camera optical frame point -> policy-image pixel (same pinhole as PourSim.world_to_wrist_cam)."""
    if p_cam[2] <= 0.03:
        return None
    f = 0.5 * H / math.tan(0.5 * math.radians(float(sim.model.cam_fovy[sim.wrist_cam_id])))
    return f * p_cam[0] / p_cam[2] + 0.5 * W, f * p_cam[1] / p_cam[2] + 0.5 * H


def world_to_cam(sim: PourSim, p: np.ndarray) -> np.ndarray:
    o, R = sim.wrist_cam_pose()
    return R.T @ (np.asarray(p, dtype=float) - o)


def cam_to_world(sim: PourSim, p_cam: np.ndarray) -> np.ndarray:
    o, R = sim.wrist_cam_pose()
    return o + R @ np.asarray(p_cam, dtype=float)


def nominal_points(sim: PourSim) -> dict[str, np.ndarray]:
    """Labware points in world frame, at the heights the policy's visual head was trained on."""
    rack_pos, _ = sim.rack_pose()
    pts = {f"S{i + 1}": np.r_[sim.slot_pos(i)[:2], S.TUBE_RACK_UPPER_DECK_Z] for i in range(S.N_SLOTS)}
    pts["DISH"] = sim.dish_pos() + np.array([0.0, 0.0, 0.025])
    pts["RACK"] = rack_pos + np.array([0.0, 0.0, 0.030])
    return pts


def bench_mask(sim: PourSim) -> np.ndarray:
    r = sim._get_renderer(W, H)
    r.enable_segmentation_rendering()
    r.update_scene(sim.data, camera="wrist")
    seg = r.render()
    r.disable_segmentation_rendering()
    return (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == sim.model.geom("bench_top").id)


def diff_colormap(diff_m: np.ndarray, valid: np.ndarray, lim: float = 0.03) -> np.ndarray:
    x = np.clip(diff_m / lim, -1.0, 1.0)
    img = np.zeros(diff_m.shape + (3,), dtype=np.float32)
    img[..., 0] = np.where(x > 0, 1.0, 1.0 + x)
    img[..., 1] = 1.0 - np.abs(x)
    img[..., 2] = np.where(x < 0, 1.0, 1.0 - x)
    img = (img * 255).astype(np.uint8)
    img[~valid] = (70, 70, 70)
    return img


def self_test_frame(seed: int, slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, PourSim]:
    """Randomized sim scene through the hardware image pipeline (1280x800 rgb8, 16UC1 mm)."""
    sim = PourSim(POUR_SCENE_SHARED_XML)
    rng = np.random.default_rng(seed)
    cfg = PourRandomizationConfig(visual=False, wrist_cam_pos=0.0, wrist_cam_rot_deg=0.0, fovy_jitter_deg=0.0)
    randomize_pour_sim(sim, rng, cfg, slot_idx=slot)
    rgb, depth_m, mask = sim.render_rgbd("wrist", 1280, 800, return_translucent_mask=True)
    d01 = simulate_gemini305_depth(depth_m, mask, rng, randomize=True)
    depth_mm = np.round(d01.astype(np.float64) / 10.0).astype(np.uint16)
    return rgb_to_policy(rgb), depth_to_policy(depth_mm, 0.001), sim.arm_q, 2.0 * sim.gripper_pos, sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=None, help=".npz from ros2_pour_node.py --record")
    ap.add_argument("--index", type=int, default=None, help="Tick to use (default: the 'ready' snapshot, else 0)")
    ap.add_argument("--slot", type=int, choices=[1, 2, 3], default=2, help="Slot the real tube is in (for the sim render)")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--seed", type=int, default=7, help="Self-test scene seed")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "wrist_cam_check.png")
    args = ap.parse_args()

    truth_sim = None
    if args.snapshot is not None:
        snap = np.load(args.snapshot)
        phases = list(snap["phase"])
        idx = args.index if args.index is not None else (phases.index("ready") if "ready" in phases else 0)
        rgb, depth, q, grip_w = snap["rgb"][idx], snap["depth"][idx], snap["q"][idx], float(snap["grip_width"][idx])
        source = f"{args.snapshot.name} tick {idx} ({phases[idx]})"
    else:
        rgb, depth, q, grip_w, truth_sim = self_test_frame(args.seed, args.slot - 1)
        source = f"SELF-TEST: randomized sim scene (seed {args.seed}) through the 1280x800 / mm-depth pipeline"
    print(f"Source: {source}")

    # Reference: nominal scene at the same joint angles
    sim = PourSim(POUR_SCENE_SHARED_XML)
    sim.reset(slot_idx=args.slot - 1)
    set_arm(sim, q, grip_w)
    sim_rgb, sim_depth_m, sim_mask = sim.render_rgbd("wrist", W, H, return_translucent_mask=True)
    sim_depth = simulate_gemini305_depth(sim_depth_m, sim_mask, np.random.default_rng(0), randomize=False)
    bench = bench_mask(sim)

    # Depth comparison on the bench (nominal labware positions may differ from the real ones)
    real_m = depth.astype(np.float64) / S.GEMINI305_DEPTH_SCALE
    simd_m = sim_depth.astype(np.float64) / S.GEMINI305_DEPTH_SCALE
    both = (depth > 0) & (sim_depth > 0)
    diff = np.where(both, real_m - simd_m, 0.0)
    on_bench = both & bench
    top, bottom = on_bench.copy(), on_bench.copy()
    top[H // 2 :, :] = False
    bottom[: H // 2, :] = False

    def med(mask):
        return float(np.median(diff[mask])) if mask.sum() > 50 else float("nan")

    stats = {
        "real_valid_pct": 100.0 * float((depth > 0).mean()),
        "sim_valid_pct": 100.0 * float((sim_depth > 0).mean()),
        "bench_px": int(on_bench.sum()),
        "bench_median_mm": 1000.0 * med(on_bench),
        "bench_mad_mm": 1000.0 * float(np.median(np.abs(diff[on_bench] - med(on_bench)))) if on_bench.sum() > 50 else float("nan"),
        "bench_top_mm": 1000.0 * med(top),
        "bench_bottom_mm": 1000.0 * med(bottom),
    }

    # Policy estimates
    pol = PiperPourPolicy(args.ckpt)
    cam_pred = pol.predict_camera_targets(rgb, depth)
    pol.reset(q)
    mem = pol.step(rgb, depth, q, 0.5 * grip_w)
    nom = nominal_points(sim)
    rack_pos, rack_yaw = sim.rack_pose()
    pred_world = {k: cam_to_world(sim, cam_pred[f"{k}_cam"]) for k in ("tube", "dish", "rack")}
    nearest_slot = min(range(S.N_SLOTS), key=lambda i: np.linalg.norm(pred_world["tube"][:2] - nom[f"S{i + 1}"][:2]))
    off = {
        "dish": 1000.0 * (pred_world["dish"][:2] - nom["DISH"][:2]),
        "rack": 1000.0 * (pred_world["rack"][:2] - nom["RACK"][:2]),
        "tube": 1000.0 * (pred_world["tube"][:2] - nom[f"S{nearest_slot + 1}"][:2]),
    }
    yaw_off = math.degrees((mem.rack_yaw - rack_yaw + math.pi) % (2 * math.pi) - math.pi)

    # ---- panel ----
    def up(img, resample=Image.NEAREST):
        return Image.fromarray(img).resize((W * SCALE, H * SCALE), resample)

    real_img, sim_img = up(rgb, Image.BILINEAR), up(sim_rgb, Image.BILINEAR)
    blend = Image.blend(real_img, sim_img, 0.5)
    panels = [real_img, sim_img, blend, up(colorize_depth_u16(depth)), up(colorize_depth_u16(sim_depth)), up(diff_colormap(diff, both))]
    font = _font(14)
    for im in (panels[0], panels[1], panels[2], panels[5]):
        d = ImageDraw.Draw(im)
        for name, p in nom.items():
            uv = project(sim, world_to_cam(sim, p))
            if uv:
                u, v = uv[0] * SCALE, uv[1] * SCALE
                r = 14 if name == "DISH" else 8
                d.ellipse((u - r, v - r, u + r, v + r), outline=(255, 230, 0), width=2)
                d.text((u + r + 2, v - 8), name, fill=(255, 230, 0), font=font)
    d = ImageDraw.Draw(panels[0])
    colors = {"tube": (0, 255, 255), "dish": (255, 0, 255), "rack": (255, 150, 0)}
    for k, col in colors.items():
        uv = project(sim, cam_pred[f"{k}_cam"])
        vis = float(cam_pred["visible"][["tube", "dish", "rack"].index(k)])
        if uv:
            u, v = uv[0] * SCALE, uv[1] * SCALE
            d.line((u - 10, v, u + 10, v), fill=col, width=3)
            d.line((u, v - 10, u, v + 10), fill=col, width=3)
            d.text((u - 20, v + 12), f"{k} {vis:.2f}", fill=col, font=font)

    titles = [
        "REAL rgb (yellow nominal, + policy estimates)",
        "SIM rgb at same joints (nominal labware)",
        "50/50 blend",
        "REAL depth (red = invalid)",
        "SIM depth",
        "depth real - sim (blue -3 cm .. red +3 cm)",
    ]
    pw, ph = W * SCALE, H * SCALE
    header = 150
    canvas = Image.new("RGB", (3 * pw, header + 2 * ph), (18, 22, 28))
    for i, (im, t) in enumerate(zip(panels, titles)):
        x, y = (i % 3) * pw, header + (i // 3) * ph
        canvas.paste(im, (x, y))
        dd = ImageDraw.Draw(canvas)
        dd.rectangle((x, y, x + pw, y + 20), fill=(18, 22, 28))
        dd.text((x + 6, y + 3), t, fill=(240, 240, 240), font=font)

    p_ee, _ = pol.fk(q)
    lines = [
        f"{source}",
        f"q(deg)={np.round(np.degrees(q), 1).tolist()}  grasp_center=({p_ee[0]:.3f},{p_ee[1]:.3f},{p_ee[2]:.3f}) m  gripper {1000 * grip_w:.0f} mm",
        f"depth valid: real {stats['real_valid_pct']:.0f}% / sim {stats['sim_valid_pct']:.0f}%   bench real-sim: median {stats['bench_median_mm']:+.1f} mm "
        f"(MAD {stats['bench_mad_mm']:.1f}), image top {stats['bench_top_mm']:+.1f} mm, bottom {stats['bench_bottom_mm']:+.1f} mm",
        f"policy vs nominal (mm): dish {np.round(off['dish']).astype(int).tolist()}  rack {np.round(off['rack']).astype(int).tolist()}  "
        f"tube vs S{nearest_slot + 1} {np.round(off['tube']).astype(int).tolist()}  rack yaw {yaw_off:+.1f} deg (coarse)",
        f"nominal placement (base frame): rack center ({rack_pos[0]:.3f}, {rack_pos[1]:.3f}) yaw {math.degrees(rack_yaw):.1f} deg; "
        f"dish center ({nom['DISH'][0]:.3f}, {nom['DISH'][1]:.3f})",
    ]
    if truth_sim is not None:
        t_rack, t_yaw = truth_sim.rack_pose()
        t_dish = truth_sim.dish_pos()
        lines.append(
            f"self-test truth vs nominal (mm): dish {np.round(1000 * (t_dish[:2] - nom['DISH'][:2])).astype(int).tolist()}  "
            f"rack {np.round(1000 * (t_rack[:2] - rack_pos[:2])).astype(int).tolist()}  rack yaw {math.degrees(t_yaw - rack_yaw):+.1f} deg  "
            f"tube in S{truth_sim.active_slot_idx + 1}"
        )
    dd = ImageDraw.Draw(canvas)
    for i, ln in enumerate(lines):
        dd.text((10, 8 + 22 * i), ln, fill=(235, 238, 245), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    sim.close()
    if truth_sim is not None:
        truth_sim.close()

    print("\n".join(lines[1:]))
    print("\nChecks:")
    warn = False
    if not math.isnan(stats["bench_median_mm"]) and abs(stats["bench_median_mm"]) > 10:
        warn = True
        print(f"  ! Bench depth is off by {stats['bench_median_mm']:+.0f} mm: check --depth-units-m, the camera mount, and the arm's base height.")
    if not math.isnan(stats["bench_top_mm"]) and abs(stats["bench_top_mm"] - stats["bench_bottom_mm"]) > 15:
        warn = True
        print("  ! Top/bottom depth error differs: the camera pitch on the wrist mount differs from the model (18 deg tilt).")
    for k in ("dish", "rack"):
        if np.max(np.abs(off[k])) > 40:
            warn = True
            print(f"  ! Policy sees the {k} at {np.round(off[k]).astype(int).tolist()} mm from nominal (training range +-40 mm "
                  "in x and y): move it toward nominal.")
    if abs(yaw_off) > 10:
        warn = True
        print(f"  ! Rack yaw estimate is {yaw_off:+.0f} deg from nominal (training range +-10 deg; this estimate is coarse, "
              "so also check the rack angle by eye against the yellow slot markers).")
    if stats["real_valid_pct"] < 40:
        warn = True
        print(f"  ! Only {stats['real_valid_pct']:.0f}% of depth pixels are valid: check D2C alignment and the depth stream.")
    if not warn:
        print("  ok: depth, camera pitch, and labware placement are within the ranges the policy was trained on.")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
