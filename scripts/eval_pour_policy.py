"""Evaluate trained PiperX wrist RGB-D visual RL policy on held-out randomized scenes and record demo video."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, AUX_DIM, PROPRIO_DIM, VIS_AUX_DIM, PourEnv  # noqa: E402
from pour_sim.randomization import PourRandomizationConfig  # noqa: E402
from rl.networks import VisualStudentPolicy  # noqa: E402
from scripts.check_pour_scene import colorize_depth_u16  # noqa: E402


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size=size)
    except OSError:
        return ImageFont.load_default()


_HUD_FONT = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
_BADGE_FONT = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)


def _annotate_frame(
    wrist_rgb: np.ndarray,
    wrist_depth: np.ndarray,
    side_rgb: np.ndarray,
    slot_name: str,
    step_num: int,
    poured_frac: float,
    spilled_frac: float,
    status: str,
) -> np.ndarray:
    """Compose 3-panel (Wrist RGB | Wrist Depth | Side View) frame with status HUD."""
    header_h = 32
    panel_h, panel_w = side_rgb.shape[:2]
    total_w = panel_w * 3
    total_h = header_h + panel_h

    w_rgb_r = np.array(Image.fromarray(wrist_rgb).resize((panel_w, panel_h), Image.BILINEAR), dtype=np.uint8)
    w_dep_r = np.array(Image.fromarray(wrist_depth).resize((panel_w, panel_h), Image.NEAREST), dtype=np.uint8)

    canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    canvas[:header_h, :] = (18, 22, 28)
    canvas[header_h:, :panel_w] = w_rgb_r
    canvas[header_h:, panel_w : 2 * panel_w] = w_dep_r
    canvas[header_h:, 2 * panel_w :] = side_rgb

    base_img = Image.fromarray(canvas).convert("RGBA")
    overlay = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    odraw.line((0, header_h - 1, total_w, header_h - 1), fill=(48, 55, 68, 255), width=1)
    odraw.line((panel_w, header_h, panel_w, total_h), fill=(18, 22, 28, 255), width=2)
    odraw.line((2 * panel_w, header_h, 2 * panel_w, total_h), fill=(18, 22, 28, 255), width=2)

    poured_pct = float(np.clip(poured_frac * 100.0, 0.0, 100.0))
    spill_pct = float(np.clip(spilled_frac * 100.0, 0.0, 100.0))
    metrics_str = f"PiperX Gemini305 | {slot_name} | Step={step_num:03d} | Poured={poured_pct:3.0f}% | Spill={spill_pct:2.0f}% | "
    tx, ty = 12, 7
    odraw.text((tx, ty), metrics_str, fill=(242, 245, 250, 255), font=_HUD_FONT)

    status_colors = {
        "Running": (155, 205, 255, 255),
        "Success": (80, 230, 135, 255),
        "Fail": (255, 105, 105, 255),
    }
    tag_color = status_colors.get(status, (242, 245, 250, 255))
    tag_x = tx + int(round(odraw.textlength(metrics_str, font=_HUD_FONT)))
    odraw.text((tag_x, ty), f"[{status}]", fill=tag_color, font=_HUD_FONT)

    badges = (
        (10, "Gemini 305 Wrist RGB (Input)", (245, 248, 252, 255)),
        (panel_w + 10, "Gemini 305 Depth (Input, Red=Invalid)", (245, 248, 252, 255)),
        (2 * panel_w + 10, "External Side View (Visualization)", (222, 228, 238, 255)),
    )
    for bx, label, text_rgba in badges:
        tw = int(round(odraw.textlength(label, font=_BADGE_FONT)))
        pad_x, pad_y = 8, 4
        box_h = 22
        box_w = pad_x * 2 + tw
        by0 = total_h - 8 - box_h
        by1 = total_h - 8
        odraw.rounded_rectangle((bx, by0, bx + box_w, by1), radius=5, fill=(18, 22, 28, 205))
        odraw.text((bx + pad_x, by0 + pad_y - 1), label, fill=text_rgba, font=_BADGE_FONT)

    composed = Image.alpha_composite(base_img, overlay).convert("RGB")
    return np.asarray(composed)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "outputs" / "pour_rl_piperx_wrist" / "visual_ppo_best.pt")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=30000)
    ap.add_argument("--video-episodes", type=int, default=6)
    ap.add_argument(
        "--no-visual-dr",
        action="store_true",
        help="Keep fixed nominal bench color, lighting, and wrist-camera pose while still randomizing slot & labware poses",
    )
    ap.add_argument("--out-video", type=Path, default=ROOT / "outputs" / "pour_visual_rl_piperx_wrist_demo.mp4")
    ap.add_argument(
        "--out-report", type=Path, default=ROOT / "outputs" / "pour_rl_piperx_wrist" / "visual_eval_report.json"
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    rgb_w, rgb_h = ckpt.get("rgb_size", list(S.GEMINI305_RGB_SIZE))

    student = VisualStudentPolicy(
        proprio_dim=ckpt.get("proprio_dim", PROPRIO_DIM),
        act_dim=ACT_DIM,
        vis_aux_dim=ckpt.get("vis_aux_dim", VIS_AUX_DIM),
        aux_dim=ckpt.get("aux_dim", AUX_DIM),
        vis_dim=128,
        gru_dim=256,
        pretrained_backbone=False,
        freeze_stem=False,
    ).to(device)
    student.load_state_dict(ckpt["student_state"])
    student.eval()

    use_vis_dr = not args.no_visual_dr
    rand_cfg = PourRandomizationConfig(
        labware_xy=0.04,
        labware_yaw_deg=10.0,
        wrist_cam_pos=0.008 if use_vis_dr else 0.0,
        wrist_cam_rot_deg=2.0 if use_vis_dr else 0.0,
        fovy_jitter_deg=2.0 if use_vis_dr else 0.0,
        visual=use_vis_dr,
    )
    env = PourEnv(
        grasp_mode="side",
        layout="shared",
        rand_cfg=rand_cfg,
        randomize=True,
        render_rgb=True,
        rgb_size=(rgb_w, rgb_h),
        augment_images=use_vis_dr,
        action_delay_prob=0.10,
        proprio_noise_std=0.5,
        seed=args.seed,
    )

    per_slot = {s: [] for s in S.SLOTS}
    recorded_per_slot = {s: 0 for s in S.SLOTS}
    target_per_slot = max(1, (args.video_episodes + S.N_SLOTS - 1) // S.N_SLOTS)
    trials = []
    video_frames = []

    try:
        for ep in range(args.episodes):
            s_idx = ep % S.N_SLOTS
            slot_name = S.SLOTS[s_idx]
            obs, _ = env.reset(seed=args.seed + ep * 29, options={"slot_idx": s_idx})
            h = student.init_hidden(1, device)
            prev_act = torch.zeros((1, ACT_DIM), device=device)
            ep_ret = 0.0
            need_vid = (
                (recorded_per_slot[slot_name] < target_per_slot and sum(recorded_per_slot.values()) < args.video_episodes)
                if args.no_visual_dr
                else (ep < args.video_episodes)
            )
            ep_frames = []
            min_margin_rad = 1e9
            t0_tube_err_mm = 0.0
            t0_dish_err_mm = 0.0

            for step in range(env.max_steps):
                rgb_t = torch.from_numpy(obs["rgb"]).unsqueeze(0).to(device)
                dep_t = torch.from_numpy(obs["depth"]).unsqueeze(0).to(device)
                prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
                mean, _, aux_pred, h = student.forward_step(rgb_t, dep_t, prop_t, prev_act, h)
                act = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
                aux_np = aux_pred.squeeze(0).cpu().numpy()

                if step == 0:
                    d_tube = (aux_np[:2] - obs["aux"][:2]) * env.ws_half[:2] * 1000.0
                    t0_tube_err_mm = float(np.hypot(d_tube[0], d_tube[1]))
                    d_dish = (aux_np[3:5] - obs["aux"][3:5]) * env.ws_half[:2] * 1000.0
                    t0_dish_err_mm = float(np.hypot(d_dish[0], d_dish[1]))

                if need_vid:
                    cur_w_rgb = obs["rgb"].copy()
                    cur_w_dep = colorize_depth_u16(obs["depth"])
                    sd = env.sim.render("side", 448, 280)

                obs, r, term, trunc, info = env.step(act)
                ep_ret += r
                q = env.sim.arm_q
                m = float(np.min(np.minimum(q - env.ik.lo, env.ik.hi - q)))
                if m < min_margin_rad:
                    min_margin_rad = m
                prev_act = torch.from_numpy(act).unsqueeze(0).to(device)

                if need_vid:
                    done_now = bool(term or trunc)
                    status_str = ("Success" if info["task_success"] else "Fail") if done_now else "Running"
                    ep_frames.append(
                        _annotate_frame(
                            cur_w_rgb,
                            cur_w_dep,
                            sd,
                            slot_name=slot_name,
                            step_num=step + 1,
                            poured_frac=float(info["poured_fraction"]),
                            spilled_frac=float(info["spilled_fraction"]),
                            status=status_str,
                        )
                    )
                if term or trunc:
                    break

            if need_vid and (info["task_success"] or not args.no_visual_dr):
                for _ in range(16):
                    ep_frames.append(ep_frames[-1])
                video_frames.extend(ep_frames)
                recorded_per_slot[slot_name] += 1

            rec = {
                "episode": ep,
                "active_slot": info["active_slot"],
                "slot_idx": int(info["slot_idx"]),
                "task_success": bool(info["task_success"]),
                "poured_fraction": float(info["poured_fraction"]),
                "spilled_fraction": float(info["spilled_fraction"]),
                "grasping_end": bool(info["grasping_end"]),
                "env_collisions": int(info["env_collisions"]),
                "min_joint_margin_deg": float(np.degrees(min_margin_rad)),
                "t0_tube_xy_err_mm": t0_tube_err_mm,
                "t0_dish_xy_err_mm": t0_dish_err_mm,
                "end_stage": int(info["stage"]),
                "steps": step + 1,
                "return": float(ep_ret),
                "fail_reason": info["fail_reason"],
            }
            trials.append(rec)
            per_slot[info["active_slot"]].append(float(rec["task_success"]))
            fail_tag = rec["fail_reason"] or ("" if rec["task_success"] else f"timeout_st{rec['end_stage']}")
            print(
                f"ep {ep:2d} ({info['active_slot']}): succ={str(rec['task_success']):5s} "
                f"poured={rec['poured_fraction']*100:5.1f}% spill={rec['spilled_fraction']*100:4.1f}% "
                f"hold={str(rec['grasping_end']):5s} steps={rec['steps']:3d} "
                f"jnt_margin={rec['min_joint_margin_deg']:4.1f}deg fail={fail_tag}"
            )
    finally:
        env.close()

    if video_frames:
        args.out_video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.out_video, video_frames, fps=15, macro_block_size=1)
        print(f"Saved evaluation demo video to {args.out_video} ({len(video_frames)} frames)")

    fail_breakdown: dict[str, int] = {}
    for t in trials:
        if not t["task_success"]:
            k = t["fail_reason"] or f"timeout_stage_{t['end_stage']}"
            fail_breakdown[k] = fail_breakdown.get(k, 0) + 1

    summary = {
        "checkpoint": str(args.ckpt),
        "robot": "piper_x",
        "camera": "gemini305_wrist_rgbd",
        "visual_dr": use_vis_dr,
        "episodes": args.episodes,
        "success_rate": float(np.mean([t["task_success"] for t in trials])),
        "per_slot_success": {s: float(np.mean(v)) for s, v in per_slot.items()},
        "mean_poured_fraction": float(np.mean([t["poured_fraction"] for t in trials])),
        "mean_spilled_fraction": float(np.mean([t["spilled_fraction"] for t in trials])),
        "hold_rate": float(np.mean([t["grasping_end"] for t in trials])),
        "mean_t0_tube_xy_err_mm": float(np.mean([t["t0_tube_xy_err_mm"] for t in trials])),
        "mean_t0_dish_xy_err_mm": float(np.mean([t["t0_dish_xy_err_mm"] for t in trials])),
        "mean_min_joint_margin_deg": float(np.mean([t["min_joint_margin_deg"] for t in trials])),
        "mean_steps": float(np.mean([t["steps"] for t in trials])),
        "fail_breakdown": fail_breakdown,
        "trials": trials,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(summary, indent=2))
    print(
        f"\nSUMMARY: success={summary['success_rate']*100:.1f}% "
        f"(slot_1={summary['per_slot_success']['slot_1']*100:.0f}%, "
        f"slot_2={summary['per_slot_success']['slot_2']*100:.0f}%, "
        f"slot_3={summary['per_slot_success']['slot_3']*100:.0f}%), "
        f"mean_poured={summary['mean_poured_fraction']*100:.1f}%, "
        f"mean_spill={summary['mean_spilled_fraction']*100:.1f}%, "
        f"t0_tube_err={summary['mean_t0_tube_xy_err_mm']:.1f}mm, "
        f"t0_dish_err={summary['mean_t0_dish_xy_err_mm']:.1f}mm"
    )
    print(f"Failure breakdown: {fail_breakdown}")
    print(f"Report written to {args.out_report}")


if __name__ == "__main__":
    main()
