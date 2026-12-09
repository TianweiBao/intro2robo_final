"""Closed-loop test of the deploy code path in MuJoCo, with camera-format inputs.

Runs deploy/pour_controller.py exactly as the ROS node does, but with the sim standing in for the
hardware: each policy step renders the wrist camera at the Gemini 305 stream resolution (1280x800 RGB,
uint16 depth in millimeters), passes it through rgb_to_policy / depth_to_policy, reads joint angles
and the gripper as total width (as /feedback/joint_states reports them), and applies the controller's
joint and gripper targets. The episode ends by the deploy stop rule (policy's own poured estimate or
max steps), not by the sim's privileged success check; success is then judged by the sim.

--rate-hz sets the deploy policy rate. Each step's motion is the same as in training, so at 5 Hz the
arm moves at half speed and the physics (including water flow) runs twice as long per step.

Example:
    python deploy/sim_closed_loop_test.py --episodes 30 --rate-hz 5 --return-to-rack
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from deploy.pour_controller import (  # noqa: E402
    DEFAULT_CKPT,
    PiperPourPolicy,
    StopRule,
    depth_to_policy,
    plan_return_to_rack,
    rgb_to_policy,
)
from pour_sim import specs as S  # noqa: E402
from pour_sim.env import PourEnv  # noqa: E402
from pour_sim.randomization import PourRandomizationConfig, augment_rgb, simulate_gemini305_depth  # noqa: E402

CAM_W, CAM_H = 1280, 800


def camera_frames(sim, rng: np.random.Generator, visual_dr: bool) -> tuple[np.ndarray, np.ndarray]:
    """Wrist camera as the Orbbec driver would publish it: rgb8 1280x800 and 16UC1 depth in mm."""
    rgb, depth_m, mask = sim.render_rgbd("wrist", CAM_W, CAM_H, return_translucent_mask=True)
    if visual_dr:
        rgb = augment_rgb(rgb, rng)
    d01mm = simulate_gemini305_depth(depth_m, mask, rng, randomize=visual_dr)  # 0.1 mm units, 0 = invalid
    depth_mm = np.round(d01mm.astype(np.float64) / 10.0).astype(np.uint16)
    return rgb, depth_mm


def run_episode(env, pol, stop_rule, rng, args, slot_idx, seed) -> dict:
    env.reset(seed=seed, options={"slot_idx": slot_idx})
    sim = env.sim
    pol.reset(sim.arm_q)
    stop_rule.reset()
    substeps = max(1, int(round((1.0 / args.rate_hz) / sim.control_dt)))
    success_ever = False
    infer_ms = []
    t0_err = None
    reason = None
    while reason is None:
        rgb_full, depth_mm = camera_frames(sim, rng, args.visual_dr)
        rgb_p = rgb_to_policy(rgb_full)
        depth_p = depth_to_policy(depth_mm, 0.001)
        grip_width = 2.0 * sim.gripper_pos  # driver reports total width
        q_prev_cmd = pol.q_cmd.copy()
        out = pol.step(rgb_p, depth_p, sim.arm_q, 0.5 * grip_width)
        infer_ms.append(out.infer_ms)
        if t0_err is None:
            t0_err = {
                "tube_xy_mm": float(np.linalg.norm(out.tube_xyz[:2] - sim.tube_pos()[:2]) * 1000),
                "dish_xy_mm": float(np.linalg.norm(out.dish_xy - sim.dish_pos()[:2]) * 1000),
            }
        sim.set_gripper(out.grip_half)
        for k in range(1, substeps + 1):
            sim.set_arm_targets(q_prev_cmd + (k / substeps) * (out.q_target - q_prev_cmd))
            sim.step(1)
        success_ever |= sim.is_task_success()
        reason = stop_rule.update(out)

    rec = {
        "slot": S.SLOTS[slot_idx],
        "seed": seed,
        "stop_reason": reason,
        "steps": pol.steps,
        "success_at_stop": bool(sim.is_task_success()),
        "success_ever": bool(success_ever),
        "poured": float(sim.target_poured_fraction()),
        "spilled": float(sim.spilled_fraction()),
        "holding": bool(sim.is_grasping()),
        "est_poured_at_stop": float(out.poured),
        "t0_tube_xy_err_mm": t0_err["tube_xy_mm"],
        "t0_dish_xy_err_mm": t0_err["dish_xy_mm"],
        "infer_ms_median": float(np.median(infer_ms)),
    }

    if args.return_to_rack:
        rec["returned_to_rack"] = False
        if pol.grasp_pose is None:
            rec["return_error"] = "no grasp commanded"
        else:
            try:
                wps = plan_return_to_rack(pol, pol.q_cmd, pol.grasp_pose, pol.cmd_grip, 1.0 / sim.control_dt)
                for q, g in wps:
                    sim.set_gripper(g)
                    sim.set_arm_targets(q)
                    sim.step(1)
                for _ in range(25):
                    sim.step(1)
                rec["returned_to_rack"] = bool(sim.is_tube_seated_in_rack(any_slot=False) and not sim.is_grasping())
                rec["return_slot_xy_err_mm"] = float(np.linalg.norm(sim.tube_pos()[:2] - sim.slot_pos()[:2]) * 1000)
                rec["return_tube_tilt_deg"] = float(np.degrees(sim.tube_tilt_rad()))
            except RuntimeError as exc:
                rec["return_error"] = str(exc)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=50000)
    ap.add_argument("--rate-hz", type=float, default=5.0)
    ap.add_argument("--speed-scale", type=float, default=1.0)
    ap.add_argument("--visual-dr", action="store_true", help="Visual/camera randomization + noisy depth (as in training)")
    ap.add_argument("--return-to-rack", action="store_true")
    ap.add_argument("--stop-poured", type=float, default=0.85)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pol = PiperPourPolicy(args.ckpt, device=args.device, speed_scale=args.speed_scale)
    stop_rule = StopRule(poured_thresh=args.stop_poured)
    rand_cfg = PourRandomizationConfig(
        labware_xy=0.04,
        labware_yaw_deg=10.0,
        wrist_cam_pos=0.008 if args.visual_dr else 0.0,
        wrist_cam_rot_deg=2.0 if args.visual_dr else 0.0,
        fovy_jitter_deg=2.0 if args.visual_dr else 0.0,
        visual=args.visual_dr,
    )
    env = PourEnv(rand_cfg=rand_cfg, randomize=True, render_rgb=False, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)

    tag = f"{args.rate_hz:g}hz_{'dr' if args.visual_dr else 'clean'}{'_return' if args.return_to_rack else ''}"
    out_path = args.out or (ROOT / "outputs" / "deploy_sim_test" / f"report_{tag}.json")
    trials = []
    t_start = time.time()
    try:
        for ep in range(args.episodes):
            slot = ep % S.N_SLOTS
            rec = run_episode(env, pol, stop_rule, rng, args, slot, args.seed + 31 * ep)
            trials.append(rec)
            ret = ""
            if args.return_to_rack:
                ret = f" returned={rec['returned_to_rack']}" + (f" ({rec['return_error']})" if "return_error" in rec else "")
            print(
                f"ep {ep:2d} {rec['slot']}: success={str(rec['success_at_stop']):5s} stop={rec['stop_reason']:15s} "
                f"steps={rec['steps']:3d} poured={100 * rec['poured']:5.1f}% (est {100 * rec['est_poured_at_stop']:3.0f}%) "
                f"spill={100 * rec['spilled']:4.1f}% t0 tube err={rec['t0_tube_xy_err_mm']:4.1f}mm{ret}",
                flush=True,
            )
    finally:
        env.close()

    def mean(key):
        vals = [float(t[key]) for t in trials if key in t]
        return float(np.mean(vals)) if vals else None

    summary = {
        "ckpt": str(args.ckpt),
        "ckpt_sha256": pol.ckpt_sha256,
        "rate_hz": args.rate_hz,
        "speed_scale": args.speed_scale,
        "visual_dr": args.visual_dr,
        "camera_stream": f"{CAM_W}x{CAM_H} rgb8 + 16UC1 mm",
        "episodes": len(trials),
        "success_at_stop": mean("success_at_stop"),
        "success_ever": mean("success_ever"),
        "per_slot_success_at_stop": {
            s: float(np.mean([t["success_at_stop"] for t in trials if t["slot"] == s])) for s in S.SLOTS
        },
        "stop_reasons": {r: sum(t["stop_reason"] == r for t in trials) for r in {t["stop_reason"] for t in trials}},
        "mean_poured": mean("poured"),
        "mean_spilled": mean("spilled"),
        "mean_steps": mean("steps"),
        "mean_t0_tube_xy_err_mm": mean("t0_tube_xy_err_mm"),
        "mean_t0_dish_xy_err_mm": mean("t0_dish_xy_err_mm"),
        "infer_ms_median": mean("infer_ms_median"),
        "device": str(pol.device),
        "wall_s": time.time() - t_start,
        "trials": trials,
    }
    if args.return_to_rack:
        summary["returned_to_rack"] = mean("returned_to_rack")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(
        f"\nSUMMARY [{tag}]: success at stop {100 * summary['success_at_stop']:.1f}% "
        f"(ever {100 * summary['success_ever']:.1f}%), poured {100 * summary['mean_poured']:.1f}%, "
        f"spill {100 * summary['mean_spilled']:.1f}%, steps {summary['mean_steps']:.0f}, stops {summary['stop_reasons']}"
        + (f", returned {100 * summary['returned_to_rack']:.0f}%" if args.return_to_rack else "")
        + f", inference {summary['infer_ms_median']:.1f} ms on {summary['device']}"
    )
    print(f"Report: {out_path}")


if __name__ == "__main__":
    main()
