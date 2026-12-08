"""Stage 1 vectorized PPO trainer for the privileged PiperX single-tube pick-and-pour RL teacher.

Supports brief behavioral-cloning warm-start from closed-loop PourEnv demonstrations so PPO
starts on the 4-stage manifold (approach & side-grasp -> lift -> transfer -> wrist-roll pour)
and refines recovery across all 3 rack slots and ±4 cm / ±10 deg labware perturbations.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pour_sim import specs as S
from pour_sim.env import ACT_DIM, ACTION_SCALE, POUR_TILT_TARGET, STATE_DIM, PourEnv
from pour_sim.randomization import PourRandomizationConfig
from .networks import TeacherActorCritic
from .vec_env import SubprocPourVecEnv


@dataclass
class TeacherPPOConfig:
    grasp_mode: str = "side"
    layout: str = "shared"
    num_envs: int = 16
    rollout_steps: int = 256
    total_timesteps: int = 600_000
    lr: float = 1.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.15
    vf_coef: float = 0.5
    ent_coef: float = 0.0005
    max_grad_norm: float = 0.5
    update_epochs: int = 5
    minibatch_size: int = 512
    bc_warmstart_episodes: int = 120
    bc_epochs: int = 120
    critic_warmup_updates: int = 8
    eval_interval_updates: int = 12
    eval_episodes: int = 24
    seed: int = 42
    labware_xy: float = 0.04
    labware_yaw_deg: float = 10.0


def closed_loop_oracle_action(env: PourEnv) -> np.ndarray:
    """Privileged closed-loop feedback controller in PourEnv's 6-D action space (for BC warmstart)."""
    sim = env.sim
    src = sim.source_tube
    ee_p = sim.ee_pos()
    ee_yaw, _ = sim.ee_yaw_tilt()
    t_grasp = sim.tube_grasp_pos(src)
    slot_p = sim.slot_pos()
    grasp_yaw = env._grasp_yaw_target()
    pour_yaw = env._pour_yaw_target()
    pour_p = env._pour_target_pos()
    st = env._current_stage()

    app_dir = np.array([math.cos(grasp_yaw), math.sin(grasp_yaw), 0.0])
    if st == 0:
        grasp_pt = np.array([t_grasp[0], t_grasp[1], S.SIDE_GRASP_HEIGHT])
        rel = ee_p - grasp_pt
        along = float(np.dot(rel[:2], app_dir[:2]))
        lat = float(np.linalg.norm(rel[:2] - along * app_dir[:2]))
        z_err = abs(float(rel[2]))
        yerr = abs((ee_yaw - grasp_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        aligned = lat < 0.014 and z_err < 0.014 and yerr < 0.14
        tgt_p = grasp_pt if aligned else (grasp_pt - 0.066 * app_dir)
        tgt_y, tgt_t = grasp_yaw, 0.0
        grip = 1.0 if (float(np.linalg.norm(ee_p - grasp_pt)) < 0.015 and aligned) else -1.0
    elif st == 1:
        tgt_p = np.array([slot_p[0], slot_p[1], 0.195])
        tgt_y, tgt_t, grip = grasp_yaw, 0.0, 1.0
    elif st == 2:
        dxy_pour = float(np.linalg.norm(ee_p[:2] - pour_p[:2]))
        cur_th = math.atan2(ee_p[1], ee_p[0])
        dst_th = math.atan2(pour_p[1], pour_p[0])
        dth = dst_th - cur_th
        arc_w = float(np.clip((dxy_pour - 0.045) / 0.10, 0.0, 1.0))
        z_goal = float(pour_p[2]) + (1.0 - math.exp(-((dxy_pour / 0.045) ** 2))) * (0.195 - float(pour_p[2]))
        nxt_th = cur_th + float(np.clip(dth, -0.20, 0.20))
        r_arc = max(float(np.hypot(pour_p[0], pour_p[1])), S.SHARED_RACK_RADIUS)
        arc_p = np.array([r_arc * math.cos(nxt_th), r_arc * math.sin(nxt_th), z_goal])
        dir_p = np.array([pour_p[0], pour_p[1], z_goal])
        tgt_p = arc_w * arc_p + (1.0 - arc_w) * dir_p
        s_y = float(np.clip((ee_p[1] - slot_p[1]) / max(pour_p[1] - slot_p[1], 0.10), 0.0, 1.0))
        tgt_y = grasp_yaw + s_y * (pour_yaw - grasp_yaw)
        tgt_t, grip = 0.0, 1.0
    else:  # stage 3: wrist-roll tilt & pour
        tgt_p, tgt_y, tgt_t, grip = pour_p, pour_yaw, POUR_TILT_TARGET, 1.0

    raw_dp = (tgt_p - env.cmd_pos) / ACTION_SCALE[:3]
    max_dp = float(np.max(np.abs(raw_dp)))
    dp = raw_dp / max_dp if max_dp > 1.0 else raw_dp
    dy = np.clip((tgt_y - env.cmd_yaw) / ACTION_SCALE[3], -1.0, 1.0)
    dt = np.clip((tgt_t - env.cmd_tilt) / ACTION_SCALE[4], -1.0, 1.0)
    return np.array([dp[0], dp[1], dp[2], dy, dt, grip], dtype=np.float32)


def bc_warmstart_teacher(
    model: TeacherActorCritic,
    device: torch.device,
    n_episodes: int,
    epochs: int,
    rand_cfg: PourRandomizationConfig,
    seed: int = 0,
    grasp_mode: str = "side",
    layout: str = "shared",
) -> dict:
    """Collect successful randomized episodes across all 3 slots and warm-start actor+obs_norm."""
    env = PourEnv(
        grasp_mode=grasp_mode,
        layout=layout,
        rand_cfg=rand_cfg,
        randomize=True,
        render_rgb=False,
        seed=seed,
    )
    states_list, acts_list = [], []
    collected = 0
    attempts = 0
    while collected < n_episodes and attempts < n_episodes * 3:
        obs, _ = env.reset(seed=seed + attempts * 37, options={"slot_idx": attempts % S.N_SLOTS})
        attempts += 1
        ep_s, ep_a = [], []
        noisy_ep = (attempts % 3 == 0)
        for _ in range(env.max_steps):
            act = closed_loop_oracle_action(env)
            ep_s.append(obs["state"].copy())
            ep_a.append(act.copy())
            exec_a = act.copy()
            if noisy_ep:
                exec_a[:5] = np.clip(exec_a[:5] + env.rng.normal(0.0, 0.15, size=5), -1.0, 1.0)
            obs, _, term, trunc, info = env.step(exec_a)
            if term or trunc:
                break
        if info["task_success"]:
            states_list.extend(ep_s)
            acts_list.extend(ep_a)
            collected += 1
    env.close()

    S_t = torch.tensor(np.asarray(states_list, dtype=np.float32), device=device)
    A_t = torch.tensor(np.asarray(acts_list, dtype=np.float32), device=device)
    model.obs_norm.update(S_t)

    opt = torch.optim.AdamW(model.actor_mean.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bs = 256
    n = S_t.shape[0]
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            mean, _, _ = model(S_t[idx])
            loss = ((mean - A_t[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        sched.step()
    return {"collected_episodes": collected, "attempts": attempts, "transitions": n, "bc_mse": last_loss}


@torch.no_grad()
def evaluate_teacher(
    model: TeacherActorCritic,
    device: torch.device,
    rand_cfg: PourRandomizationConfig,
    n_episodes: int = 24,
    seed_base: int = 9000,
    grasp_mode: str = "side",
    layout: str = "shared",
) -> dict:
    model.eval()
    env = PourEnv(
        grasp_mode=grasp_mode,
        layout=layout,
        rand_cfg=rand_cfg,
        randomize=True,
        render_rgb=False,
        action_delay_prob=0.10,
        proprio_noise_std=0.5,
        seed=seed_base,
    )
    successes, poured_fracs, spill_fracs, hold_list, returns, lengths, max_stages = [], [], [], [], [], [], []
    for ep in range(n_episodes):
        s_idx = ep % S.N_SLOTS
        obs, _ = env.reset(seed=seed_base + ep * 13, options={"slot_idx": s_idx})
        ep_ret = 0.0
        ms = 0
        for step in range(env.max_steps):
            s_t = torch.from_numpy(obs["state"]).unsqueeze(0).to(device)
            act, _, _, _ = model.get_action_and_value(s_t, deterministic=True)
            obs, r, term, trunc, info = env.step(act.squeeze(0).cpu().numpy())
            ep_ret += r
            ms = max(ms, int(info["stage"]))
            if term or trunc:
                break
        successes.append(float(info["task_success"]))
        poured_fracs.append(float(info["poured_fraction"]))
        spill_fracs.append(float(info["spilled_fraction"]))
        hold_list.append(float(info["grasping_end"]))
        returns.append(ep_ret)
        lengths.append(step + 1)
        max_stages.append(ms)
    env.close()
    model.train()
    return {
        "success_rate": float(np.mean(successes)),
        "mean_poured": float(np.mean(poured_fracs)),
        "mean_spill": float(np.mean(spill_fracs)),
        "hold_rate": float(np.mean(hold_list)),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_max_stage": float(np.mean(max_stages)),
    }


def train_teacher_ppo(cfg: TeacherPPOConfig, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    rand_cfg = PourRandomizationConfig(
        labware_xy=cfg.labware_xy,
        labware_yaw_deg=cfg.labware_yaw_deg,
        visual=False,
    )
    env_kwargs = {
        "grasp_mode": cfg.grasp_mode,
        "layout": cfg.layout,
        "rand_cfg": rand_cfg,
        "randomize": True,
        "render_rgb": False,
        "action_delay_prob": 0.10,
        "proprio_noise_std": 0.5,
    }

    model = TeacherActorCritic(state_dim=STATE_DIM, act_dim=ACT_DIM, hidden=256).to(device)

    freeze_obs_norm = False
    if cfg.bc_warmstart_episodes > 0:
        t_bc = time.time()
        bc_stats = bc_warmstart_teacher(
            model,
            device,
            cfg.bc_warmstart_episodes,
            cfg.bc_epochs,
            rand_cfg,
            seed=cfg.seed + 500,
            grasp_mode=cfg.grasp_mode,
            layout=cfg.layout,
        )
        with torch.no_grad():
            model.actor_logstd.fill_(-2.4)
        freeze_obs_norm = True
        init_ev = evaluate_teacher(
            model,
            device,
            rand_cfg,
            n_episodes=cfg.eval_episodes,
            seed_base=9000,
            grasp_mode=cfg.grasp_mode,
            layout=cfg.layout,
        )
        print(
            f"[BC warmstart] {bc_stats} ({time.time() - t_bc:.1f}s) | "
            f"INIT EVAL: succ={init_ev['success_rate']*100:.1f}% poured={init_ev['mean_poured']*100:.1f}% "
            f"spill={init_ev['mean_spill']*100:.1f}% hold={init_ev['hold_rate']*100:.1f}% ret={init_ev['mean_return']:.1f}",
            flush=True,
        )

    vec_env = SubprocPourVecEnv(cfg.num_envs, env_kwargs, base_seed=cfg.seed)
    optimizer = torch.optim.Adam(
        [
            {"params": list(model.actor_mean.parameters()) + [model.actor_logstd], "lr": cfg.lr},
            {"params": list(model.critic.parameters()), "lr": cfg.lr * 3.0},
        ],
        eps=1e-5,
    )

    batch_size = cfg.num_envs * cfg.rollout_steps
    num_updates = max(1, cfg.total_timesteps // batch_size)

    obs_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, STATE_DIM), device=device)
    act_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs, ACT_DIM), device=device)
    logp_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    rew_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    done_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)
    val_buf = torch.zeros((cfg.rollout_steps, cfg.num_envs), device=device)

    obs_dict, _ = vec_env.reset()
    next_obs = torch.from_numpy(obs_dict["state"]).to(device)
    next_done = torch.zeros(cfg.num_envs, device=device)

    best_score = -1e9
    best_path = out_dir / "teacher_best.pt"
    latest_path = out_dir / "teacher_latest.pt"
    history = []
    start_time = time.time()
    global_step = 0

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1) / float(num_updates)
            optimizer.param_groups[0]["lr"] = cfg.lr * (0.15 + 0.85 * frac)
            optimizer.param_groups[1]["lr"] = cfg.lr * 3.0 * (0.15 + 0.85 * frac)

            ep_succs, ep_poured, ep_stages = [], [], []
            for step in range(cfg.rollout_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    if not freeze_obs_norm:
                        model.obs_norm.update(next_obs)
                    action, logp, _, value = model.get_action_and_value(next_obs)
                act_buf[step] = action
                logp_buf[step] = logp
                val_buf[step] = value

                obs_dict, rews, terms, truncs, infos = vec_env.step(action.cpu().numpy())
                rew_buf[step] = torch.from_numpy(rews).to(device)
                dones = np.logical_or(terms, truncs)
                next_obs = torch.from_numpy(obs_dict["state"]).to(device)
                next_done = torch.from_numpy(dones.astype(np.float32)).to(device)

                for i, d in enumerate(dones):
                    if d:
                        ep_succs.append(float(infos[i]["task_success"]))
                        ep_poured.append(float(infos[i]["poured_fraction"]))
                        ep_stages.append(float(infos[i]["stage"]))

            with torch.no_grad():
                _, _, next_val = model(next_obs)
                adv = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(cfg.num_envs, device=device)
                for t in reversed(range(cfg.rollout_steps)):
                    if t == cfg.rollout_steps - 1:
                        nonterm = 1.0 - next_done
                        next_v = next_val
                    else:
                        nonterm = 1.0 - done_buf[t + 1]
                        next_v = val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * next_v * nonterm - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * last_gae
                    adv[t] = last_gae
                ret = adv + val_buf

            b_obs = obs_buf.reshape(-1, STATE_DIM)
            b_act = act_buf.reshape(-1, ACT_DIM)
            b_logp = logp_buf.reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = ret.reshape(-1)
            b_val = val_buf.reshape(-1)

            inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, cfg.minibatch_size):
                    mb = inds[start : start + cfg.minibatch_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(log_ratio)

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()

                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()

                    optimizer.zero_grad()
                    if cfg.bc_warmstart_episodes > 0 and update <= cfg.critic_warmup_updates:
                        (cfg.vf_coef * v_loss).backward()
                        nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.max_grad_norm)
                    else:
                        (pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss).backward()
                        nn.utils.clip_grad_norm_(
                            list(model.actor_mean.parameters()) + [model.actor_logstd], cfg.max_grad_norm
                        )
                        nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            if update % 5 == 0 or update == 1:
                fps = int(global_step / max(time.time() - start_time, 1e-6))
                tr_succ = float(np.mean(ep_succs)) if ep_succs else 0.0
                tr_pour = float(np.mean(ep_poured)) if ep_poured else 0.0
                tr_st = float(np.mean(ep_stages)) if ep_stages else 0.0
                std_mean = float(torch.exp(model.actor_logstd).mean().item())
                print(
                    f"[PPO upd {update:4d}/{num_updates}] steps={global_step:7d} fps={fps:4d} "
                    f"tr_succ={tr_succ*100:5.1f}% tr_pour={tr_pour*100:5.1f}% tr_stage={tr_st:.2f} "
                    f"std={std_mean:.3f} v_loss={v_loss.item():.2f}",
                    flush=True,
                )

            if update % cfg.eval_interval_updates == 0 or update == num_updates:
                ev = evaluate_teacher(
                    model,
                    device,
                    rand_cfg,
                    n_episodes=cfg.eval_episodes,
                    seed_base=9000,
                    grasp_mode=cfg.grasp_mode,
                    layout=cfg.layout,
                )
                ev["update"] = update
                ev["global_step"] = global_step
                history.append(ev)
                print(
                    f"  >>> EVAL @ {global_step}: succ={ev['success_rate']*100:.1f}% "
                    f"poured={ev['mean_poured']*100:.1f}% spill={ev['mean_spill']*100:.1f}% "
                    f"hold={ev['hold_rate']*100:.1f}% len={ev['mean_length']:.1f} "
                    f"ret={ev['mean_return']:.1f}",
                    flush=True,
                )
                ckpt = {
                    "model_state": model.state_dict(),
                    "config": asdict(cfg),
                    "robot": "piper_x",
                    "grasp_mode": cfg.grasp_mode,
                    "layout": cfg.layout,
                    "state_dim": STATE_DIM,
                    "act_dim": ACT_DIM,
                    "eval": ev,
                    "global_step": global_step,
                }
                torch.save(ckpt, latest_path)
                score = ev["success_rate"] * 1000.0 + ev["mean_return"]
                if score > best_score:
                    best_score = score
                    torch.save(ckpt, best_path)
                if ev["success_rate"] >= 0.99 and update >= cfg.eval_interval_updates * 3:
                    print(f"Reached {ev['success_rate']*100:.1f}% held-out success; stopping Stage 1 early!", flush=True)
                    break
    finally:
        vec_env.close()

    (out_dir / "teacher_history.json").write_text(json.dumps(history, indent=2))
    return best_path
