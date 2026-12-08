"""Verify PiperX + wrist Orbbec Gemini 305 single-tube #FC9A32 water pick-and-pour scene:
stability, IK margins, t=0 wrist visibility, RGB-D depth noise model, and pick->lift->transfer->pour.

Saves wrist RGB-D/side snapshots, visual DR examples, and a scripted demo video into outputs/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pour_sim import specs as S  # noqa: E402
from pour_sim.randomization import (  # noqa: E402
    PourRandomizationConfig,
    augment_rgb,
    randomize_pour_sim,
    simulate_gemini305_depth,
)
from pour_sim.scene_builder import write_shared_pour_scene  # noqa: E402
from pour_sim.scripted import run_scripted_side_pour  # noqa: E402
from pour_sim.sim import PourSim  # noqa: E402


def colorize_depth_u16(depth_u16: np.ndarray, max_m: float = 0.85) -> np.ndarray:
    """Visualize uint16 Gemini 305 depth (0.1 mm units) as RGB (red = invalid/missing stereo depth)."""
    valid = depth_u16 > 0
    z_m = depth_u16.astype(np.float32) / S.GEMINI305_DEPTH_SCALE
    norm = np.clip(1.0 - z_m / max_m, 0.0, 1.0)
    # Near=bright cyan-yellow, Far=deep navy, Invalid=dark red
    r = np.clip(norm * 1.4 - 0.3, 0.0, 1.0)
    g = np.clip(norm * 1.2, 0.0, 1.0)
    b = np.clip(0.25 + 0.75 * (1.0 - np.abs(norm - 0.5) * 1.6), 0.0, 1.0)
    img = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    img[~valid] = (150, 28, 36)
    return img


def main() -> int:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    xml_path = write_shared_pour_scene()
    tag = "piperx_wrist"
    print(f"Generated {xml_path} [robot=piper_x, cam=gemini305_wrist]")

    sim = PourSim(xml_path, grasp_mode="side")
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else ""))

    try:
        # 1. Static resting stability check across all 3 holes of the #FC9A32 rack
        max_drift = 0.0
        max_tilt_deg = 0.0
        for s_idx in range(S.N_SLOTS):
            sim.reset(slot_idx=s_idx)
            p0 = sim.tube_pos().copy()
            for _ in range(50):
                sim.step()
            max_drift = max(max_drift, float(np.linalg.norm(sim.tube_pos() - p0)))
            max_tilt_deg = max(max_tilt_deg, float(np.degrees(sim.tube_tilt_rad())))
        check(
            "single water tube rests stably upright in all 3 rack holes",
            max_drift < 0.008 and max_tilt_deg < 6.0,
            f"max_drift={max_drift * 1000:.2f} mm, max_tilt={max_tilt_deg:.2f} deg",
        )

        # 2. t=0 Gemini 305 wrist visibility check across 100 randomized starts (+-4 cm, +-10 deg, extrinsic DR)
        vis_rng = np.random.default_rng(7)
        dr_cfg = PourRandomizationConfig()
        both_vis = 0
        tube_vis_n = 0
        dish_vis_n = 0
        n_vis = 100
        for k in range(n_vis):
            randomize_pour_sim(sim, vis_rng, dr_cfg, slot_idx=k % S.N_SLOTS)
            _, tv = sim.world_to_wrist_cam(sim.tube_grasp_pos())
            _, dv = sim.world_to_wrist_cam(sim.dish_pos() + np.array([0.0, 0.0, 0.025]))
            tube_vis_n += int(tv)
            dish_vis_n += int(dv)
            both_vis += int(tv and dv)
        check(
            "t=0 wrist Gemini 305 sees both tube and dish across randomized poses",
            both_vis >= 95,
            f"both={both_vis}/{n_vis}, tube={tube_vis_n}/{n_vis}, dish={dish_vis_n}/{n_vis}",
        )

        # Save nominal wrist RGB-D & side views
        sim.reset(slot_idx=1)
        w_rgb, w_depth_m, w_tmask = sim.render_rgbd("wrist", 512, 320)
        w_depth_u16 = simulate_gemini305_depth(w_depth_m, w_tmask, np.random.default_rng(0), randomize=False)
        Image.fromarray(w_rgb).save(out_dir / f"pour_{tag}_ready_rgb.png")
        Image.fromarray(colorize_depth_u16(w_depth_u16)).save(out_dir / f"pour_{tag}_ready_depth.png")
        Image.fromarray(sim.render("side", 640, 400)).save(out_dir / f"pour_{tag}_side.png")

        # Save a 2x3 grid of randomized wrist RGB + Depth pairs across slots 1..3
        dr_rng = np.random.default_rng(11)
        tiles = []
        for k in range(6):
            randomize_pour_sim(sim, dr_rng, dr_cfg, slot_idx=k % S.N_SLOTS)
            rgb_r, dep_m, tmask = sim.render_rgbd("wrist", 256, 160)
            rgb_aug = augment_rgb(rgb_r, dr_rng)
            dep_u16 = simulate_gemini305_depth(dep_m, tmask, dr_rng, randomize=True)
            tiles.append(np.concatenate([rgb_aug, colorize_depth_u16(dep_u16)], axis=1))
        grid = np.concatenate(
            [
                np.concatenate(tiles[:2], axis=1),
                np.concatenate(tiles[2:4], axis=1),
                np.concatenate(tiles[4:6], axis=1),
            ],
            axis=0,
        )
        Image.fromarray(grid).save(out_dir / "pour_piperx_rgbd_dr_examples.png")

        # 3. Full pick -> lift -> transfer -> pour for all 3 slots
        frames = []
        midpour_saved = False
        vid_rng = np.random.default_rng(42)
        for s_idx in range(S.N_SLOTS):
            sim.reset(slot_idx=s_idx)
            step_i = 0

            def on_step():
                nonlocal step_i, midpour_saved
                step_i += 1
                if s_idx == 1 and not midpour_saved and sim.events.poured_target_ul > 5000.0:
                    midpour_saved = True
                    Image.fromarray(sim.render("side", 640, 400)).save(out_dir / f"pour_{tag}_midpour_side.png")
                    Image.fromarray(sim.render("wrist", 512, 320)).save(out_dir / f"pour_{tag}_midpour_wrist.png")
                if step_i % 3 == 0:
                    wr, wd_m, wt = sim.render_rgbd("wrist", 384, 240)
                    wd_c = colorize_depth_u16(simulate_gemini305_depth(wd_m, wt, vid_rng, randomize=False))
                    sd = sim.render("side", 384, 240)
                    frames.append(np.concatenate((wr, wd_c, sd), axis=1))

            res = run_scripted_side_pour(sim, on_step=on_step)
            ok = (
                res["task_success"]
                and res["poured_fraction"] >= S.POUR_SUCCESS_FRACTION
                and res["spilled_fraction"] <= S.POUR_MAX_SPILL_FRACTION
                and res["self_collisions"] == 0
                and res["robot_env_collisions"] == 0
            )
            check(
                f"nominal pick-transfer-pour ({res['active_slot']})",
                ok,
                f"poured={res['poured_fraction']*100:.1f}%, spill={res['spilled_fraction']*100:.1f}%, "
                f"hold={res['grasping_end']}, env_col={res['robot_env_collisions']}, "
                f"self_col={res['self_collisions']}, min_margin={res['min_joint_margin_deg']:.1f}deg, "
                f"t={res['sim_time_s']:.1f}s",
            )

        if frames:
            imageio.mimsave(out_dir / f"pour_{tag}_scripted_demo.mp4", frames, fps=30, macro_block_size=1)
            print(f"Saved {out_dir / f'pour_{tag}_scripted_demo.mp4'} ({len(frames)} frames)")

        # 4. Randomized pose & slot trials (+-4 cm, +-10 deg) across 12 scenes
        rng = np.random.default_rng(123)
        rcfg = PourRandomizationConfig(labware_xy=0.04, labware_yaw_deg=10.0, visual=False)
        n_rand = 12
        rand_ok = 0
        margins = []
        for idx in range(n_rand):
            info = randomize_pour_sim(sim, rng, rcfg, slot_idx=idx % S.N_SLOTS)
            res = run_scripted_side_pour(sim)
            margins.append(res["min_joint_margin_deg"])
            if res["task_success"] and res["self_collisions"] == 0:
                rand_ok += 1
            else:
                print(
                    f"  rand trial {idx} ({info['active_slot']}) failed: "
                    f"poured={res['poured_fraction']*100:.1f}%, spill={res['spilled_fraction']*100:.1f}%, "
                    f"hold={res['grasping_end']}, env_col={res['robot_env_collisions']}, "
                    f"self_col={res['self_collisions']}, margin={res['min_joint_margin_deg']:.1f}deg"
                )
        min_m = f", min_margin={min(margins):.1f}deg" if margins else ""
        check(f"randomized pose/slot trials (±4 cm, ±10 deg){min_m}", rand_ok == n_rand, f"{rand_ok}/{n_rand}")

    finally:
        sim.close()

    print(f"\n{sum(results)}/{len(results)} scene checks passed [{tag}]")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
