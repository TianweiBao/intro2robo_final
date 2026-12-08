"""Train Stage 2 (RGB-D Visual DAgger) + Stage 3 (Asymmetric Visual PPO) for PiperX wrist pouring."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from rl.asym_ppo import AsymmetricPPOConfig, train_asymmetric_visual_ppo  # noqa: E402
from rl.dagger import DAggerConfig, train_visual_dagger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, default=ROOT / "outputs" / "pour_rl_piperx_wrist" / "teacher_best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "pour_rl_piperx_wrist")
    ap.add_argument("--dagger-rounds", type=int, default=10)
    ap.add_argument("--episodes-per-round", type=int, default=32)
    ap.add_argument("--ppo-updates", type=int, default=24)
    ap.add_argument("--lr-encoder", type=float, default=1.0e-5)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--skip-dagger", action="store_true")
    ap.add_argument("--skip-ppo", action="store_true")
    args = ap.parse_args()

    _ = torch.load(args.teacher, map_location="cpu", weights_only=False)

    dagger_ckpt = args.out_dir / "visual_dagger_best.pt"
    if not args.skip_dagger:
        print("=== Stage 2: On-Policy Wrist RGB-D Visual DAgger (PiperX + Gemini 305) ===", flush=True)
        dcfg = DAggerConfig(
            grasp_mode="side",
            layout="shared",
            num_envs=args.num_envs,
            rounds=args.dagger_rounds,
            episodes_per_round=args.episodes_per_round,
            seed=args.seed,
        )
        dagger_ckpt = train_visual_dagger(args.teacher, dcfg, args.out_dir)
        print(f"Stage 2 best checkpoint: {dagger_ckpt}", flush=True)

    if not args.skip_ppo:
        print("\n=== Stage 3: Asymmetric Visual PPO Fine-Tuning (PiperX + Gemini 305) ===", flush=True)
        pcfg = AsymmetricPPOConfig(
            grasp_mode="side",
            layout="shared",
            num_envs=args.num_envs,
            total_updates=args.ppo_updates,
            lr_encoder=args.lr_encoder,
            seed=args.seed + 101,
        )
        ppo_ckpt = train_asymmetric_visual_ppo(dagger_ckpt, args.teacher, pcfg, args.out_dir)
        print(f"Stage 3 best checkpoint: {ppo_ckpt}", flush=True)


if __name__ == "__main__":
    main()
