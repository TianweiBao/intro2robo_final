"""Train Stage 1 privileged PPO teacher for PiperX single-tube #FC9A32 water pick-and-pour."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.ppo import TeacherPPOConfig, train_teacher_ppo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasp-mode", choices=["side", "top_down"], default="side")
    ap.add_argument("--layout", choices=["shared", "compact"], default="shared")
    ap.add_argument("--total-steps", type=int, default=600_000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--bc-episodes", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "pour_rl_piperx_wrist")
    args = ap.parse_args()

    cfg = TeacherPPOConfig(
        grasp_mode="side",
        layout="shared",
        num_envs=args.num_envs,
        total_timesteps=args.total_steps,
        bc_warmstart_episodes=args.bc_episodes,
        lr=args.lr,
        seed=args.seed,
    )
    best = train_teacher_ppo(cfg, args.out_dir)
    print(f"Stage 1 PiperX RL Teacher saved to {best}")


if __name__ == "__main__":
    main()
