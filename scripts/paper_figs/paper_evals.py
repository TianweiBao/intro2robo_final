"""Extra held-out evaluations for the report (no retraining).

Suites (60 episodes each, same seeds/slots as scripts/eval_pour_policy.py):
  student_dr / student_clean      -- re-run of the two held-out suites with extra per-step logging
  teacher_dr / teacher_clean      -- privileged-state teacher on the same scenes (upper bound)
  depth_{ideal,tube_all,none}     -- student under full DR with a different depth-sensor model
  mount_x{0,2,3}                  -- student under full DR with wrist-mount/FOV jitter scaled k x training range

Usage:  MUJOCO_GL=egl python scripts/paper_figs/paper_evals.py [suite ...]
Writes outputs/pour_rl_piperx_wrist/paper_evals/<suite>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import pour_sim.env as env_mod  # noqa: E402
from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, AUX_DIM, PROPRIO_DIM, VIS_AUX_DIM, PourEnv  # noqa: E402
from pour_sim.randomization import PourRandomizationConfig, simulate_gemini305_depth  # noqa: E402
from rl.networks import TeacherActorCritic, VisualStudentPolicy  # noqa: E402

CKPT_DIR = ROOT / "outputs" / "pour_rl_piperx_wrist"
OUT_DIR = CKPT_DIR / "paper_evals"
EPISODES = 60
SEED = 30000
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- depth-sensor variants
def _depth_ideal(depth_m, translucent_mask, rng, randomize=True):
    """Perfect metric depth inside the sensor range (no noise, no dropout)."""
    z = depth_m.astype(np.float32)
    valid = np.isfinite(z) & (z >= S.GEMINI305_DEPTH_MIN_M) & (z <= S.GEMINI305_DEPTH_MAX_M)
    out = np.zeros(z.shape, dtype=np.uint16)
    out[valid] = np.clip(np.rint(z[valid] * S.GEMINI305_DEPTH_SCALE), 1, 65535).astype(np.uint16)
    return out


def _depth_tube_all(depth_m, translucent_mask, rng, randomize=True):
    """Training corruption model, plus every tube/water pixel invalid."""
    out = simulate_gemini305_depth(depth_m, translucent_mask, rng, randomize=randomize)
    if translucent_mask is not None:
        out[translucent_mask] = 0
    return out


def _depth_none(depth_m, translucent_mask, rng, randomize=True):
    """Depth stream lost entirely (all pixels invalid): RGB + proprioception only."""
    return np.zeros(depth_m.shape, dtype=np.uint16)


DEPTH_MODELS = {"ideal": _depth_ideal, "tube_all": _depth_tube_all, "none": _depth_none}


# ---------------------------------------------------------------- helpers
def rand_cfg(visual: bool, mount_scale: float = 1.0) -> PourRandomizationConfig:
    return PourRandomizationConfig(
        labware_xy=0.04,
        labware_yaw_deg=10.0,
        wrist_cam_pos=0.008 * mount_scale if visual else 0.0,
        wrist_cam_rot_deg=2.0 * mount_scale if visual else 0.0,
        fovy_jitter_deg=2.0 * mount_scale if visual else 0.0,
        visual=visual,
    )


def load_student() -> VisualStudentPolicy:
    ck = torch.load(CKPT_DIR / "visual_ppo_best.pt", map_location=DEV, weights_only=False)
    pol = VisualStudentPolicy(
        proprio_dim=ck.get("proprio_dim", PROPRIO_DIM),
        act_dim=ACT_DIM,
        vis_aux_dim=ck.get("vis_aux_dim", VIS_AUX_DIM),
        aux_dim=ck.get("aux_dim", AUX_DIM),
        vis_dim=128,
        gru_dim=256,
        pretrained_backbone=False,
        freeze_stem=False,
    ).to(DEV)
    pol.load_state_dict(ck["student_state"])
    pol.eval()
    return pol


def load_teacher() -> TeacherActorCritic:
    ck = torch.load(CKPT_DIR / "teacher_best.pt", map_location=DEV, weights_only=False)
    t = TeacherActorCritic(state_dim=ck["state_dim"], act_dim=ck["act_dim"]).to(DEV)
    t.load_state_dict(ck["model_state"])
    t.eval()
    return t


@torch.no_grad()
def run_suite(name: str, kind: str, visual: bool, mount_scale: float = 1.0, depth: str | None = None) -> dict:
    orig_depth = env_mod.simulate_gemini305_depth
    if depth is not None:
        env_mod.simulate_gemini305_depth = DEPTH_MODELS[depth]
    is_student = kind == "student"
    pol = load_student() if is_student else load_teacher()
    env = PourEnv(
        grasp_mode="side",
        layout="shared",
        rand_cfg=rand_cfg(visual, mount_scale),
        randomize=True,
        render_rgb=is_student,
        rgb_size=tuple(S.GEMINI305_RGB_SIZE) if hasattr(S, "GEMINI305_RGB_SIZE") else (256, 160),
        augment_images=visual,
        action_delay_prob=0.10,
        proprio_noise_std=0.5,
        seed=SEED,
    )
    ws = env.ws_half[:2] * 1000.0
    trials = []
    t_start = time.time()
    try:
        for ep in range(EPISODES):
            s_idx = ep % S.N_SLOTS
            obs, _ = env.reset(seed=SEED + ep * 29, options={"slot_idx": s_idx})
            h = pol.init_hidden(1, DEV) if is_student else None
            prev = torch.zeros((1, ACT_DIM), device=DEV)
            dish_err, stage_seq, min_margin = [], [], 1e9
            for step in range(env.max_steps):
                if is_student:
                    mean, _, aux_pred, h = pol.forward_step(
                        torch.from_numpy(obs["rgb"]).unsqueeze(0).to(DEV),
                        torch.from_numpy(obs["depth"]).unsqueeze(0).to(DEV),
                        torch.from_numpy(obs["proprio"]).unsqueeze(0).to(DEV),
                        prev,
                        h,
                    )
                    a = aux_pred.squeeze(0).cpu().numpy()
                    d = (a[3:5] - obs["aux"][3:5]) * ws
                    dish_err.append(float(np.hypot(*d)))
                else:
                    mean, _, _ = pol(torch.from_numpy(obs["state"]).unsqueeze(0).to(DEV))
                stage_seq.append(int(round(float(obs["aux"][11]) * 3.0)))
                act = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
                obs, _, term, trunc, info = env.step(act)
                q = env.sim.arm_q
                min_margin = min(min_margin, float(np.min(np.minimum(q - env.ik.lo, env.ik.hi - q))))
                prev = torch.from_numpy(act).unsqueeze(0).to(DEV)
                if term or trunc:
                    break
            rec = {
                "episode": ep,
                "active_slot": info["active_slot"],
                "task_success": bool(info["task_success"]),
                "poured_fraction": float(info["poured_fraction"]),
                "spilled_fraction": float(info["spilled_fraction"]),
                "grasping_end": bool(info["grasping_end"]),
                "env_collisions": int(info["env_collisions"]),
                "min_joint_margin_deg": float(np.degrees(min_margin)),
                "end_stage": int(info["stage"]),
                "steps": step + 1,
                "fail_reason": info["fail_reason"] or ("" if info["task_success"] else f"timeout_stage_{info['stage']}"),
                "stage_seq": stage_seq,
            }
            if is_student:
                rec["dish_err_mm"] = dish_err
                rec["t0_dish_xy_err_mm"] = dish_err[0]
                pour_steps = [i for i, s in enumerate(stage_seq) if s >= 3]
                rec["pour_onset_dish_err_mm"] = dish_err[pour_steps[0]] if pour_steps else None
            trials.append(rec)
            print(f"[{name}] ep {ep:2d} {rec['active_slot']} succ={rec['task_success']!s:5} "
                  f"poured={rec['poured_fraction']*100:5.1f} spill={rec['spilled_fraction']*100:4.1f} {rec['fail_reason']}",
                  flush=True)
    finally:
        env.close()
        env_mod.simulate_gemini305_depth = orig_depth

    succ = [t["task_success"] for t in trials]
    summary = {
        "suite": name,
        "policy": kind,
        "visual_dr": visual,
        "mount_scale": mount_scale,
        "depth_model": depth or ("train_randomized" if visual else "train_nominal"),
        "episodes": EPISODES,
        "successes": int(sum(succ)),
        "success_rate": float(np.mean(succ)),
        "per_slot_success": {s: float(np.mean([t["task_success"] for t in trials if t["active_slot"] == s])) for s in S.SLOTS},
        "mean_poured_fraction": float(np.mean([t["poured_fraction"] for t in trials])),
        "mean_spilled_fraction": float(np.mean([t["spilled_fraction"] for t in trials])),
        "hold_rate": float(np.mean([t["grasping_end"] for t in trials])),
        "collisions": int(sum(t["env_collisions"] for t in trials)),
        "mean_steps": float(np.mean([t["steps"] for t in trials])),
        "wall_s": time.time() - t_start,
        "trials": trials,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(summary, indent=1))
    print(f"== {name}: {summary['successes']}/{EPISODES} poured={summary['mean_poured_fraction']*100:.1f} "
          f"spill={summary['mean_spilled_fraction']*100:.1f} ({summary['wall_s']:.0f}s)", flush=True)
    return summary


SUITES = {
    "student_dr": dict(kind="student", visual=True),
    "student_clean": dict(kind="student", visual=False),
    "teacher_dr": dict(kind="teacher", visual=True),
    "teacher_clean": dict(kind="teacher", visual=False),
    "depth_ideal": dict(kind="student", visual=True, depth="ideal"),
    "depth_tube_all": dict(kind="student", visual=True, depth="tube_all"),
    "depth_none": dict(kind="student", visual=True, depth="none"),
    "mount_x0": dict(kind="student", visual=True, mount_scale=0.0),
    "mount_x2": dict(kind="student", visual=True, mount_scale=2.0),
    "mount_x3": dict(kind="student", visual=True, mount_scale=3.0),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(SUITES)
    for n in names:
        run_suite(n, **SUITES[n])
