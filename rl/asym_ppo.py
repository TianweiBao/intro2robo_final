"""Stage 3: Asymmetric Visual PPO fine-tuning for PiperX + wrist Gemini 305 RGB-D pouring.

Initializes:
  - Deployable RGB-D Visual GRU Actor from Stage 2 Visual DAgger (`visual_dagger_best.pt`)
  - Privileged 48-D MLP Critic from Stage 1 RL Teacher (`teacher_best.pt`)

Runs recurrent PPO end-to-end on the visual actor using exact privileged value estimates,
optionally fine-tuning the FPN + Spatial Softmax head alongside the GRU policy for optimal
closed-loop wrist-camera servoing and pouring precision.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from pour_sim import specs as S
from pour_sim.env import ACT_DIM, AUX_DIM, PROPRIO_DIM, STATE_DIM, VIS_AUX_DIM
from pour_sim.randomization import PourRandomizationConfig
from .dagger import evaluate_visual_policy
from .networks import AsymmetricVisualActorCritic, TeacherActorCritic, VisualStudentPolicy, compute_vis_aux_loss
from .vec_env import SubprocPourVecEnv


@dataclass
class AsymmetricPPOConfig:
    grasp_mode: str = "side"
    layout: str = "shared"
    num_envs: int = 8
    rollout_steps: int = 160
    total_updates: int = 32
    chunk_len: int = 80
    update_epochs: int = 3
    minibatch_seqs: int = 8
    lr_actor: float = 1.0e-5
    lr_encoder: float = 0.0
    lr_critic: float = 1.5e-4
    critic_warmup_updates: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.10
    vf_coef: float = 0.5
    ent_coef: float = 0.0001
    aux_coef: float = 0.50
    max_grad_norm: float = 0.5
    init_logstd: float = -2.85
    rgb_w: int = S.GEMINI305_RGB_SIZE[0]
    rgb_h: int = S.GEMINI305_RGB_SIZE[1]
    labware_xy: float = 0.04
    labware_yaw_deg: float = 10.0
    cam_pos_jitter: float = 0.008
    cam_rot_jitter_deg: float = 2.0
    cam_fovy_jitter_deg: float = 2.0
    eval_interval: int = 4
    eval_episodes: int = 24
    seed: int = 202


def train_asymmetric_visual_ppo(
    dagger_ckpt_path: Path,
    teacher_ckpt_path: Path,
    cfg: AsymmetricPPOConfig,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    d_ckpt = torch.load(dagger_ckpt_path, map_location=device, weights_only=False)
    t_ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)

    student = VisualStudentPolicy(
        proprio_dim=PROPRIO_DIM,
        act_dim=ACT_DIM,
        vis_aux_dim=VIS_AUX_DIM,
        aux_dim=AUX_DIM,
        vis_dim=128,
        gru_dim=256,
        pretrained_backbone=False,
        freeze_stem=False,
    ).to(device)
    student.load_state_dict(d_ckpt["student_state"])
    with torch.no_grad():
        student.actor_logstd.fill_(cfg.init_logstd)

    teacher = TeacherActorCritic(state_dim=STATE_DIM, act_dim=ACT_DIM, hidden=256).to(device)
    teacher.load_state_dict(t_ckpt["model_state"])

    ac = AsymmetricVisualActorCritic(student, state_dim=STATE_DIM, hidden=256).to(device)
    ac.load_critic_from_teacher(teacher)
    del teacher

    if cfg.lr_encoder <= 0.0:
        for p in ac.actor.encoder.parameters():
            p.requires_grad = False
        for p in ac.actor.aux_head.parameters():
            p.requires_grad = False
        enc_params = []
    else:
        frozen_prefixes = ("encoder.conv_stem", "encoder.layer1", "encoder.layer2")
        for n, p in ac.actor.named_parameters():
            if n.startswith(frozen_prefixes):
                p.requires_grad = False
        enc_params = [
            p for n, p in ac.actor.named_parameters() if p.requires_grad and n.startswith(("encoder.", "aux_head."))
        ]
    actor_params = [
        p for n, p in ac.actor.named_parameters() if p.requires_grad and not n.startswith(("encoder.", "aux_head."))
    ]
    critic_params = list(ac.critic.parameters())

    param_groups = [
        {"params": actor_params, "lr": cfg.lr_actor, "weight_decay": 1e-4},
        {"params": critic_params, "lr": cfg.lr_critic, "weight_decay": 1e-4},
    ]
    if enc_params:
        param_groups.insert(0, {"params": enc_params, "lr": cfg.lr_encoder, "weight_decay": 1e-4})
    optimizer = torch.optim.AdamW(param_groups)

    rand_cfg = PourRandomizationConfig(
        labware_xy=cfg.labware_xy,
        labware_yaw_deg=cfg.labware_yaw_deg,
        wrist_cam_pos=cfg.cam_pos_jitter,
        wrist_cam_rot_deg=cfg.cam_rot_jitter_deg,
        fovy_jitter_deg=cfg.cam_fovy_jitter_deg,
        visual=True,
    )
    env_kwargs = {
        "grasp_mode": cfg.grasp_mode,
        "layout": cfg.layout,
        "rand_cfg": rand_cfg,
        "randomize": True,
        "render_rgb": True,
        "rgb_size": (cfg.rgb_w, cfg.rgb_h),
        "augment_images": True,
        "action_delay_prob": 0.10,
        "proprio_noise_std": 0.5,
    }
    vec_env = SubprocPourVecEnv(cfg.num_envs, env_kwargs, base_seed=cfg.seed + 5000)

    T, N = cfg.rollout_steps, cfg.num_envs
    rgb_buf = np.zeros((T, N, cfg.rgb_h, cfg.rgb_w, 3), dtype=np.uint8)
    dep_buf = np.zeros((T, N, cfg.rgb_h, cfg.rgb_w), dtype=np.uint16)
    prop_buf = torch.zeros((T, N, PROPRIO_DIM), device=device)
    pact_buf = torch.zeros((T, N, ACT_DIM), device=device)
    state_buf = torch.zeros((T, N, STATE_DIM), device=device)
    vaux_buf = torch.zeros((T, N, VIS_AUX_DIM), device=device)
    aux_buf = torch.zeros((T, N, AUX_DIM), device=device)
    act_buf = torch.zeros((T, N, ACT_DIM), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    h_buf = torch.zeros((T, N, ac.actor.gru_dim), device=device)

    obs, _ = vec_env.reset()
    h = ac.actor.init_hidden(N, device)
    prev_act = torch.zeros((N, ACT_DIM), device=device)
    next_done = torch.zeros(N, device=device)

    init_ev = evaluate_visual_policy(
        ac.actor,
        device,
        rand_cfg,
        rgb_size=(cfg.rgb_w, cfg.rgb_h),
        n_episodes=cfg.eval_episodes,
        seed_base=12000,
        grasp_mode=cfg.grasp_mode,
        layout=cfg.layout,
    )
    print(
        f"[AsymPPO init] succ={init_ev['success_rate']*100:.1f}% pour={init_ev['mean_poured']*100:.1f}% "
        f"spill={init_ev['mean_spill']*100:.1f}% hold={init_ev['hold_rate']*100:.1f}% "
        f"ret={init_ev['mean_return']:.1f}",
        flush=True,
    )

    best_score = init_ev["success_rate"] * 1000.0 + init_ev["mean_return"]
    best_path = out_dir / "visual_ppo_best.pt"
    torch.save(
        {
            "student_state": ac.actor.state_dict(),
            "config": asdict(cfg),
            "robot": "piper_x",
            "camera": "gemini305_wrist_rgbd",
            "grasp_mode": cfg.grasp_mode,
            "layout": cfg.layout,
            "proprio_dim": PROPRIO_DIM,
            "vis_aux_dim": VIS_AUX_DIM,
            "aux_dim": AUX_DIM,
            "eval": init_ev,
            "update": 0,
            "rgb_size": [cfg.rgb_w, cfg.rgb_h],
        },
        best_path,
    )

    history = [{"update": 0, **init_ev}]
    t0 = time.time()
    n_chunks_per_env = T // cfg.chunk_len

    try:
        for upd in range(1, cfg.total_updates + 1):
            ac.eval()
            ep_succs, ep_poured = [], []
            for t in range(T):
                rgb_buf[t] = obs["rgb"]
                dep_buf[t] = obs["depth"]
                prop_t = torch.from_numpy(obs["proprio"]).to(device)
                state_t = torch.from_numpy(obs["state"]).to(device)
                vaux_t = torch.from_numpy(obs["vis_aux"]).to(device)
                aux_t = torch.from_numpy(obs["aux"]).to(device)

                prop_buf[t] = prop_t
                pact_buf[t] = prev_act
                state_buf[t] = state_t
                vaux_buf[t] = vaux_t
                aux_buf[t] = aux_t
                done_buf[t] = next_done
                h_buf[t] = h.squeeze(0)

                with torch.no_grad():
                    rgb_t = torch.from_numpy(obs["rgb"]).to(device)
                    dep_t = torch.from_numpy(obs["depth"]).to(device)
                    mean_f, std_f, _, next_h = ac.actor.forward_step(rgb_t, dep_t, prop_t, prev_act, h)
                    dist = Normal(mean_f, std_f)
                    action = dist.sample()
                    logp = dist.log_prob(action).sum(dim=-1)
                    val = ac.value(state_t)

                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = val

                act_exec = np.clip(action.cpu().numpy(), -1.0, 1.0).astype(np.float32)
                obs, rews, terms, truncs, infos = vec_env.step(act_exec)
                rew_buf[t] = torch.from_numpy(rews).to(device)
                dones = np.logical_or(terms, truncs)
                next_done = torch.from_numpy(dones.astype(np.float32)).to(device)
                h = next_h
                prev_act = torch.from_numpy(act_exec).to(device)

                for i, d in enumerate(dones):
                    if d:
                        ep_succs.append(float(infos[i]["task_success"]))
                        ep_poured.append(float(infos[i]["poured_fraction"]))
                        h[:, i, :] = 0.0
                        prev_act[i] = 0.0

            with torch.no_grad():
                next_val = ac.value(torch.from_numpy(obs["state"]).to(device))
                adv = torch.zeros_like(rew_buf)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(T)):
                    nonterm = 1.0 - (next_done if t == T - 1 else done_buf[t + 1])
                    nv = next_val if t == T - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * nv * nonterm - val_buf[t]
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * last_gae
                    adv[t] = last_gae
                ret = adv + val_buf

            ac.train()
            if cfg.lr_encoder <= 0.0:
                ac.actor.encoder.eval()
                ac.actor.aux_head.eval()
            chunks = [(e, c * cfg.chunk_len) for e in range(N) for c in range(n_chunks_per_env)]
            n_total_chunks = len(chunks)

            last_pg = last_vf = last_aux = 0.0
            for _ in range(cfg.update_epochs):
                perm = np.random.permutation(n_total_chunks)
                for s in range(0, n_total_chunks, cfg.minibatch_seqs):
                    sel = [chunks[i] for i in perm[s : s + cfg.minibatch_seqs]]
                    B = len(sel)
                    L = cfg.chunk_len

                    c_rgb = np.stack([rgb_buf[t0_c : t0_c + L, e] for e, t0_c in sel], axis=0)
                    c_dep = np.stack([dep_buf[t0_c : t0_c + L, e] for e, t0_c in sel], axis=0)
                    c_prop = torch.stack([prop_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_pact = torch.stack([pact_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_state = torch.stack([state_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_vaux = torch.stack([vaux_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_aux = torch.stack([aux_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_act = torch.stack([act_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_logp = torch.stack([logp_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_adv = torch.stack([adv[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_ret = torch.stack([ret[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_val = torch.stack([val_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_done = torch.stack([done_buf[t0_c : t0_c + L, e] for e, t0_c in sel], dim=0)
                    c_h0 = torch.stack([h_buf[t0_c, e] for e, t0_c in sel], dim=0).unsqueeze(0)

                    c_rgb_t = torch.from_numpy(c_rgb).to(device)
                    c_dep_t = torch.from_numpy(c_dep).to(device)
                    if cfg.lr_encoder <= 0.0:
                        with torch.no_grad():
                            vis = ac.actor.encoder(
                                c_rgb_t.reshape(B * L, cfg.rgb_h, cfg.rgb_w, 3),
                                c_dep_t.reshape(B * L, cfg.rgb_h, cfg.rgb_w),
                            ).reshape(B, L, -1)
                            vis_aux_raw = ac.actor.aux_head(vis)
                            vis_aux_feat = ac.actor._vis_aux_features(vis_aux_raw)
                        fused = ac.actor.fusion(torch.cat([vis, c_prop, c_pact, vis_aux_feat], dim=-1))
                        h_cur = c_h0
                        gru_outs = []
                        for k in range(L):
                            if k > 0:
                                h_cur = h_cur * (1.0 - c_done[:, k].view(1, B, 1))
                            o_k, h_cur = ac.actor.gru(fused[:, k : k + 1, :], h_cur)
                            gru_outs.append(o_k)
                        gru_out = torch.cat(gru_outs, dim=1)
                        mem_aux = ac.actor.mem_aux_head(gru_out)
                        mean = torch.tanh(ac.actor.actor_head(torch.cat([gru_out, mem_aux, c_prop], dim=-1)))
                        std = torch.exp(torch.clamp(ac.actor.actor_logstd, -3.5, -0.5)).expand_as(mean)
                        aux_loss = ((mem_aux.float() - c_aux) ** 2).mean()
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            vis = ac.actor.encoder(
                                c_rgb_t.reshape(B * L, cfg.rgb_h, cfg.rgb_w, 3),
                                c_dep_t.reshape(B * L, cfg.rgb_h, cfg.rgb_w),
                            ).reshape(B, L, -1)
                            vis_aux_raw = ac.actor.aux_head(vis)
                            vis_aux_feat = ac.actor._vis_aux_features(vis_aux_raw)
                            fused = ac.actor.fusion(torch.cat([vis, c_prop, c_pact, vis_aux_feat], dim=-1))
                            h_cur = c_h0
                            gru_outs = []
                            for k in range(L):
                                if k > 0:
                                    h_cur = h_cur * (1.0 - c_done[:, k].view(1, B, 1))
                                o_k, h_cur = ac.actor.gru(fused[:, k : k + 1, :], h_cur)
                                gru_outs.append(o_k)
                            gru_out = torch.cat(gru_outs, dim=1)
                            mem_aux = ac.actor.mem_aux_head(gru_out)
                            mean = torch.tanh(ac.actor.actor_head(torch.cat([gru_out, mem_aux, c_prop], dim=-1)))
                            std = torch.exp(torch.clamp(ac.actor.actor_logstd, -3.5, -0.5)).expand_as(mean)
                        aux_loss = 0.5 * (
                            compute_vis_aux_loss(vis_aux_raw, c_vaux) + ((mem_aux.float() - c_aux) ** 2).mean()
                        )

                    dist = Normal(mean.float(), std.float())
                    new_logp = dist.log_prob(c_act).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1)
                    new_val = ac.value(c_state.reshape(B * L, STATE_DIM)).reshape(B, L)

                    ratio = torch.exp(new_logp - c_logp)
                    norm_adv = (c_adv - c_adv.mean()) / (c_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -norm_adv * ratio,
                        -norm_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                    ).mean()
                    v_clip = c_val + torch.clamp(new_val - c_val, -cfg.clip_coef, cfg.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - c_ret) ** 2, (v_clip - c_ret) ** 2).mean()

                    if upd <= cfg.critic_warmup_updates:
                        loss = cfg.vf_coef * v_loss
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(ac.critic.parameters(), cfg.max_grad_norm)
                        optimizer.step()
                    else:
                        loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy.mean() + cfg.aux_coef * aux_loss
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(actor_params + enc_params, cfg.max_grad_norm)
                        nn.utils.clip_grad_norm_(ac.critic.parameters(), cfg.max_grad_norm)
                        optimizer.step()
                    last_pg, last_vf, last_aux = float(pg_loss.item()), float(v_loss.item()), float(aux_loss.item())

            tr_succ = float(np.mean(ep_succs)) if ep_succs else 0.0
            tr_pour = float(np.mean(ep_poured)) if ep_poured else 0.0
            print(
                f"[AsymPPO upd {upd:2d}/{cfg.total_updates}] tr_succ={tr_succ*100:5.1f}% tr_pour={tr_pour*100:5.1f}% "
                f"pg={last_pg:+.4f} vf={last_vf:.2f} aux={last_aux:.4f} ({time.time()-t0:.0f}s)",
                flush=True,
            )

            if upd % cfg.eval_interval == 0 or upd == cfg.total_updates:
                ev = evaluate_visual_policy(
                    ac.actor,
                    device,
                    rand_cfg,
                    rgb_size=(cfg.rgb_w, cfg.rgb_h),
                    n_episodes=cfg.eval_episodes,
                    seed_base=12000,
                    grasp_mode=cfg.grasp_mode,
                    layout=cfg.layout,
                )
                history.append({"update": upd, **ev})
                print(
                    f"  >>> ASYM-PPO EVAL @ upd {upd}: succ={ev['success_rate']*100:.1f}% "
                    f"pour={ev['mean_poured']*100:.1f}% spill={ev['mean_spill']*100:.1f}% "
                    f"hold={ev['hold_rate']*100:.1f}% ret={ev['mean_return']:.1f}",
                    flush=True,
                )
                score = ev["success_rate"] * 1000.0 + ev["mean_return"]
                if score > best_score:
                    best_score = score
                    torch.save(
                        {
                            "student_state": ac.actor.state_dict(),
                            "config": asdict(cfg),
                            "robot": "piper_x",
                            "camera": "gemini305_wrist_rgbd",
                            "grasp_mode": cfg.grasp_mode,
                            "layout": cfg.layout,
                            "proprio_dim": PROPRIO_DIM,
                            "vis_aux_dim": VIS_AUX_DIM,
                            "aux_dim": AUX_DIM,
                            "eval": ev,
                            "update": upd,
                            "rgb_size": [cfg.rgb_w, cfg.rgb_h],
                        },
                        best_path,
                    )
    finally:
        vec_env.close()

    (out_dir / "asym_ppo_history.json").write_text(json.dumps(history, indent=2))
    return best_path
