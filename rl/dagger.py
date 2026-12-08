"""Stage 2: On-policy RGB-D Visual DAgger distilling the Stage 1 PiperX RL teacher into a wrist-camera GRU policy.

The visual student receives ONLY:
  - Wrist-mounted Orbbec Gemini 305 RGB (256x160 uint8) + aligned Depth (256x160 uint16 w/ realistic stereo noise)
  - Hardware-available proprioception (13-D: EE pose, yaw, roll, gripper pos, joint angles)
  - Previous action (6-D) and its own GRU hidden state

Supervision:
  - Step 2A: Pretrains `WristRGBDEncoder` + visibility-aware `aux_head` (12-D camera-frame 3D positions
    + binary visibility flags for tube/dish/rack) across 2,000 t=0 scenes + dense mid-trajectory frames.
  - Step 2B: Trains `fusion` + `gru` + `mem_aux_head` (12-D world-frame belief & pour progress) + `actor_head`
    via on-policy DAgger labeled by the Stage 1 privileged teacher, with periodic encoder refresh on
    on-policy student wrist viewpoints to eliminate eye-in-hand covariate shift!
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pour_sim import specs as S
from pour_sim.env import ACT_DIM, AUX_DIM, CAM_AUX_SCALE, PROPRIO_DIM, STATE_DIM, VIS_AUX_DIM, PourEnv
from pour_sim.randomization import PourRandomizationConfig
from .networks import TeacherActorCritic, VisualStudentPolicy, compute_vis_aux_loss
from .vec_env import SubprocPourVecEnv


@dataclass
class DAggerConfig:
    grasp_mode: str = "side"
    layout: str = "shared"
    num_envs: int = 8
    rounds: int = 10
    pretrain_scenes: int = 2000
    pretrain_epochs: int = 65
    seed_teacher_episodes: int = 180
    episodes_per_round: int = 32
    seed_epochs: int = 40
    epochs_per_round: int = 22
    encoder_refresh_rounds: tuple[int, ...] = (3, 6)
    encoder_refresh_epochs: int = 12
    chunk_len: int = 135
    batch_size: int = 16
    lr: float = 8e-4
    aux_coef: float = 1.0
    max_buffer_episodes: int = 480
    rgb_w: int = S.GEMINI305_RGB_SIZE[0]
    rgb_h: int = S.GEMINI305_RGB_SIZE[1]
    labware_xy: float = 0.04
    labware_yaw_deg: float = 10.0
    cam_pos_jitter: float = 0.008
    cam_rot_jitter_deg: float = 2.0
    cam_fovy_jitter_deg: float = 2.0
    eval_episodes: int = 24
    seed: int = 101
    pretrained_backbone: bool = True


def _beta_schedule(round_idx: int, total_rounds: int) -> float:
    """Per-step probability of teacher guidance during DAgger rollouts (decays to 0.0)."""
    if round_idx == 0:
        return 1.0
    if round_idx >= total_rounds - 2:
        return 0.0
    return float(max(0.0, 0.55 * (0.65 ** (round_idx - 1))))


@torch.no_grad()
def collect_dagger_episodes(
    vec_env: SubprocPourVecEnv,
    teacher: TeacherActorCritic,
    student: VisualStudentPolicy,
    device: torch.device,
    n_episodes: int,
    beta: float,
    rng: np.random.Generator,
) -> tuple[list[dict[str, np.ndarray]], dict]:
    """Roll out mixed teacher/student episodes in parallel and label every step with teacher action."""
    teacher.eval()
    student.eval()
    n_envs = vec_env.num_envs

    obs, _ = vec_env.reset()
    h = student.init_hidden(n_envs, device)
    prev_act = torch.zeros((n_envs, ACT_DIM), device=device)

    cur = [
        {"rgb": [], "depth": [], "proprio": [], "prev_act": [], "t_act": [], "vis_aux": [], "aux": []}
        for _ in range(n_envs)
    ]
    episodes: list[dict[str, np.ndarray]] = []
    succs, poured, spills, holds = [], [], [], []

    while len(episodes) < n_episodes:
        s_t = torch.from_numpy(obs["state"]).to(device)
        t_act, _, _, _ = teacher.get_action_and_value(s_t, deterministic=True)
        t_act_np = np.clip(t_act.cpu().numpy(), -1.0, 1.0).astype(np.float32)

        rgb_t = torch.from_numpy(obs["rgb"]).to(device)
        dep_t = torch.from_numpy(obs["depth"]).to(device)
        prop_t = torch.from_numpy(obs["proprio"]).to(device)
        s_mean, _, _, next_h = student.forward_step(rgb_t, dep_t, prop_t, prev_act, h)
        s_act_np = np.clip(s_mean.cpu().numpy(), -1.0, 1.0).astype(np.float32)

        for i in range(n_envs):
            cur[i]["rgb"].append(obs["rgb"][i].copy())
            cur[i]["depth"].append(obs["depth"][i].copy())
            cur[i]["proprio"].append(obs["proprio"][i].copy())
            cur[i]["prev_act"].append(prev_act[i].cpu().numpy().copy())
            cur[i]["t_act"].append(t_act_np[i].copy())
            cur[i]["vis_aux"].append(obs["vis_aux"][i].copy())
            cur[i]["aux"].append(obs["aux"][i].copy())

        step_use_teacher = rng.random(n_envs) < beta
        exec_act = np.where(step_use_teacher[:, None], t_act_np, s_act_np)
        next_obs, _, terms, truncs, infos = vec_env.step(exec_act)
        dones = np.logical_or(terms, truncs)

        h = next_h
        prev_act = torch.from_numpy(exec_act).to(device)

        for i in range(n_envs):
            if dones[i]:
                ep_dict = {
                    "rgb": np.asarray(cur[i]["rgb"], dtype=np.uint8),
                    "depth": np.asarray(cur[i]["depth"], dtype=np.uint16),
                    "proprio": np.asarray(cur[i]["proprio"], dtype=np.float32),
                    "prev_act": np.asarray(cur[i]["prev_act"], dtype=np.float32),
                    "t_act": np.asarray(cur[i]["t_act"], dtype=np.float32),
                    "vis_aux": np.asarray(cur[i]["vis_aux"], dtype=np.float32),
                    "aux": np.asarray(cur[i]["aux"], dtype=np.float32),
                }
                if len(ep_dict["t_act"]) >= 10 and len(episodes) < n_episodes:
                    episodes.append(ep_dict)
                    succs.append(float(infos[i]["task_success"]))
                    poured.append(float(infos[i]["poured_fraction"]))
                    spills.append(float(infos[i]["spilled_fraction"]))
                    holds.append(float(infos[i]["grasping_end"]))
                cur[i] = {"rgb": [], "depth": [], "proprio": [], "prev_act": [], "t_act": [], "vis_aux": [], "aux": []}
                h[:, i, :] = 0.0
                prev_act[i] = 0.0

        obs = next_obs

    stats = {
        "rollout_success": float(np.mean(succs)) if succs else 0.0,
        "rollout_poured": float(np.mean(poured)) if poured else 0.0,
        "rollout_spill": float(np.mean(spills)) if spills else 0.0,
        "rollout_hold": float(np.mean(holds)) if holds else 0.0,
    }
    return episodes, stats


@torch.no_grad()
def evaluate_visual_policy(
    student: VisualStudentPolicy,
    device: torch.device,
    rand_cfg: PourRandomizationConfig,
    rgb_size: tuple[int, int] = S.GEMINI305_RGB_SIZE,
    n_episodes: int = 24,
    seed_base: int = 12000,
    augment_images: bool = True,
    grasp_mode: str = "side",
    layout: str = "shared",
) -> dict:
    student.eval()
    env = PourEnv(
        grasp_mode=grasp_mode,
        layout=layout,
        rand_cfg=rand_cfg,
        randomize=True,
        render_rgb=True,
        rgb_size=rgb_size,
        augment_images=augment_images,
        action_delay_prob=0.10,
        proprio_noise_std=0.5,
        seed=seed_base,
    )
    succs, poured, spills, holds, returns, lengths, aux_errs = [], [], [], [], [], [], []
    for ep in range(n_episodes):
        s_idx = ep % S.N_SLOTS
        obs, _ = env.reset(seed=seed_base + ep * 17, options={"slot_idx": s_idx})
        h = student.init_hidden(1, device)
        prev_act = torch.zeros((1, ACT_DIM), device=device)
        ep_ret = 0.0
        for step in range(env.max_steps):
            rgb_t = torch.from_numpy(obs["rgb"]).unsqueeze(0).to(device)
            dep_t = torch.from_numpy(obs["depth"]).unsqueeze(0).to(device)
            prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            mean, _, aux_pred, h = student.forward_step(rgb_t, dep_t, prop_t, prev_act, h)
            act = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0)
            aux_err = float(np.mean((aux_pred.squeeze(0).cpu().numpy()[:5] - obs["aux"][:5]) ** 2))
            aux_errs.append(aux_err)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += r
            prev_act = torch.from_numpy(act.astype(np.float32)).unsqueeze(0).to(device)
            if term or trunc:
                break
        succs.append(float(info["task_success"]))
        poured.append(float(info["poured_fraction"]))
        spills.append(float(info["spilled_fraction"]))
        holds.append(float(info["grasping_end"]))
        returns.append(ep_ret)
        lengths.append(step + 1)
    env.close()
    student.train()
    return {
        "success_rate": float(np.mean(succs)),
        "mean_poured": float(np.mean(poured)),
        "mean_spill": float(np.mean(spills)),
        "hold_rate": float(np.mean(holds)),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "aux_pos_mse": float(np.mean(aux_errs)),
    }


@torch.no_grad()
def encode_episode_visuals(
    student: VisualStudentPolicy,
    ep: dict[str, np.ndarray],
    device: torch.device,
    keep_raw: bool = True,
) -> dict[str, np.ndarray]:
    """Compute frozen visual encoder embeddings + vis_aux features for an episode."""
    student.eval()
    T = len(ep["rgb"])
    vis_chunks, vaux_chunks = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for i in range(0, T, 128):
            rgb_t = torch.from_numpy(ep["rgb"][i : i + 128]).to(device)
            dep_t = torch.from_numpy(ep["depth"][i : i + 128]).to(device)
            v = student.encoder(rgb_t, dep_t)
            va = student._vis_aux_features(student.aux_head(v))
            vis_chunks.append(v.float().cpu().numpy())
            vaux_chunks.append(va.float().cpu().numpy())
    out = {
        "vis": np.concatenate(vis_chunks, axis=0).astype(np.float32),
        "vis_aux_feat": np.concatenate(vaux_chunks, axis=0).astype(np.float32),
        "vis_aux_gt": ep["vis_aux"],
        "proprio": ep["proprio"],
        "prev_act": ep["prev_act"],
        "t_act": ep["t_act"],
        "aux": ep["aux"],
    }
    if keep_raw:
        out["rgb"] = ep["rgb"]
        out["depth"] = ep["depth"]
    return out


def _sample_feature_batch(
    buffer: list[dict[str, np.ndarray]],
    batch_size: int,
    chunk_len: int,
    rng: np.random.Generator,
    device: torch.device,
):
    """Sample full-episode feature sequences from t=0 for accurate recurrent GRU belief tracking."""
    n_buf = len(buffer)
    idxs = rng.integers(0, n_buf, size=batch_size)
    vis_dim = buffer[0]["vis"].shape[-1]

    vis_b = np.zeros((batch_size, chunk_len, vis_dim), dtype=np.float32)
    vaux_b = np.zeros((batch_size, chunk_len, VIS_AUX_DIM), dtype=np.float32)
    prop_b = np.zeros((batch_size, chunk_len, PROPRIO_DIM), dtype=np.float32)
    pact_b = np.zeros((batch_size, chunk_len, ACT_DIM), dtype=np.float32)
    tact_b = np.zeros((batch_size, chunk_len, ACT_DIM), dtype=np.float32)
    aux_b = np.zeros((batch_size, chunk_len, AUX_DIM), dtype=np.float32)
    mask_b = np.zeros((batch_size, chunk_len), dtype=np.float32)

    for b, idx in enumerate(idxs):
        ep = buffer[int(idx)]
        T = len(ep["t_act"])
        if T <= chunk_len:
            s0, L = 0, T
        else:
            s0 = 0 if rng.random() < 0.90 else int(rng.integers(0, T - chunk_len + 1))
            L = chunk_len
        vis_b[b, :L] = ep["vis"][s0 : s0 + L]
        vaux_b[b, :L] = ep["vis_aux_feat"][s0 : s0 + L]
        prop_b[b, :L] = ep["proprio"][s0 : s0 + L]
        pact_b[b, :L] = ep["prev_act"][s0 : s0 + L]
        tact_b[b, :L] = ep["t_act"][s0 : s0 + L]
        aux_b[b, :L] = ep["aux"][s0 : s0 + L]
        mask_b[b, :L] = 1.0

    return (
        torch.from_numpy(vis_b).to(device),
        torch.from_numpy(vaux_b).to(device),
        torch.from_numpy(prop_b).to(device),
        torch.from_numpy(pact_b).to(device),
        torch.from_numpy(tact_b).to(device),
        torch.from_numpy(aux_b).to(device),
        torch.from_numpy(mask_b).to(device),
    )


def _eval_encoder_metrics(
    student: VisualStudentPolicy,
    rgb_va: np.ndarray,
    dep_va: np.ndarray,
    vaux_va: np.ndarray,
    device: torch.device,
) -> dict:
    student.eval()
    preds = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for i in range(0, len(rgb_va), 128):
            r_t = torch.from_numpy(rgb_va[i : i + 128]).to(device)
            d_t = torch.from_numpy(dep_va[i : i + 128]).to(device)
            v = student.encoder(r_t, d_t)
            preds.append(student.aux_head(v).float().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    gt = vaux_va
    vis_gt = gt[:, 9:12] > 0.5
    vis_pred = pred[:, 9:12] > 0.0
    vis_acc = float(np.mean(vis_pred == vis_gt))

    def rmse_mm(slc, mask):
        if not np.any(mask):
            return 0.0
        err_m = (pred[mask, slc] - gt[mask, slc]) * CAM_AUX_SCALE
        return float(np.sqrt(np.mean(np.sum(err_m ** 2, axis=-1))) * 1000.0)

    return {
        "val_tube_3d_mm": rmse_mm(slice(0, 3), vis_gt[:, 0]),
        "val_dish_3d_mm": rmse_mm(slice(3, 6), vis_gt[:, 1]),
        "val_rack_3d_mm": rmse_mm(slice(6, 9), vis_gt[:, 2]),
        "val_vis_acc": vis_acc,
    }


def _train_encoder_epochs(
    student: VisualStudentPolicy,
    rgb_tr: np.ndarray,
    dep_tr: np.ndarray,
    vaux_tr: np.ndarray,
    epochs: int,
    lr: float,
    rng: np.random.Generator,
    device: torch.device,
    bs: int = 64,
) -> None:
    for p in student.encoder.parameters():
        p.requires_grad = True
    for p in student.aux_head.parameters():
        p.requires_grad = True
    params = list(student.encoder.parameters()) + list(student.aux_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    n_tr = len(rgb_tr)
    student.encoder.train()
    student.aux_head.train()
    for _ in range(epochs):
        perm = rng.permutation(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            r_b = torch.from_numpy(rgb_tr[idx]).to(device)
            d_b = torch.from_numpy(dep_tr[idx]).to(device)
            a_b = torch.from_numpy(vaux_tr[idx]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                vis = student.encoder(r_b, d_b)
                pred = student.aux_head(vis)
                loss = compute_vis_aux_loss(pred, a_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()
    for p in student.encoder.parameters():
        p.requires_grad = False
    for p in student.aux_head.parameters():
        p.requires_grad = False
    student.encoder.eval()
    student.aux_head.eval()


def pretrain_visual_encoder(
    vec_env: SubprocPourVecEnv,
    teacher: TeacherActorCritic,
    student: VisualStudentPolicy,
    device: torch.device,
    n_scenes: int,
    n_traj_episodes: int,
    epochs: int,
    rng: np.random.Generator,
) -> tuple[dict, list[dict[str, np.ndarray]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Train WristRGBDEncoder + visibility-aware `aux_head` on t=0 + dense mid-trajectory wrist RGB-D frames."""
    t0 = time.time()
    n_envs = vec_env.num_envs
    rgbs, deps, vauxs = [], [], []
    n_batches = (n_scenes + n_envs - 1) // n_envs
    for _ in range(n_batches):
        obs, _ = vec_env.reset()
        rgbs.append(obs["rgb"])
        deps.append(obs["depth"])
        vauxs.append(obs["vis_aux"])
    rgb_t0 = np.concatenate(rgbs, axis=0)[:n_scenes]
    dep_t0 = np.concatenate(deps, axis=0)[:n_scenes]
    vaux_t0 = np.concatenate(vauxs, axis=0)[:n_scenes]

    # Collect diverse full-horizon teacher episodes & densely subsample wrist viewpoints (every 2nd step)
    raw_eps, _ = collect_dagger_episodes(vec_env, teacher, student, device, n_traj_episodes, beta=1.0, rng=rng)
    n_val_eps = max(8, n_traj_episodes // 12)
    tr_eps = raw_eps[:-n_val_eps]
    va_eps = raw_eps[-n_val_eps:]

    def stack_sub(eps, stride=2):
        rr, dd, vv = [], [], []
        for ep in eps:
            si = np.arange(0, len(ep["t_act"]), stride)
            rr.append(ep["rgb"][si])
            dd.append(ep["depth"][si])
            vv.append(ep["vis_aux"][si])
        return np.concatenate(rr, axis=0), np.concatenate(dd, axis=0), np.concatenate(vv, axis=0)

    rgb_mid_tr, dep_mid_tr, vaux_mid_tr = stack_sub(tr_eps, stride=2)
    rgb_mid_va, dep_mid_va, vaux_mid_va = stack_sub(va_eps, stride=2)

    n_val_t0 = 200
    rgb_va = np.concatenate([rgb_t0[-n_val_t0:], rgb_mid_va], axis=0)
    dep_va = np.concatenate([dep_t0[-n_val_t0:], dep_mid_va], axis=0)
    vaux_va = np.concatenate([vaux_t0[-n_val_t0:], vaux_mid_va], axis=0)

    rgb_tr = np.concatenate([rgb_t0[:-n_val_t0], rgb_mid_tr], axis=0)
    dep_tr = np.concatenate([dep_t0[:-n_val_t0], dep_mid_tr], axis=0)
    vaux_tr = np.concatenate([vaux_t0[:-n_val_t0], vaux_mid_tr], axis=0)

    _train_encoder_epochs(student, rgb_tr, dep_tr, vaux_tr, epochs=epochs, lr=1e-3, rng=rng, device=device, bs=64)
    metrics = _eval_encoder_metrics(student, rgb_va, dep_va, vaux_va, device)
    stats = {
        "n_train_frames": int(len(rgb_tr)),
        "n_val_frames": int(len(rgb_va)),
        **metrics,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return stats, raw_eps, (rgb_va, dep_va, vaux_va)


def train_visual_dagger(
    teacher_ckpt_path: Path,
    cfg: DAggerConfig,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    t_ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    teacher = TeacherActorCritic(state_dim=STATE_DIM, act_dim=ACT_DIM, hidden=256).to(device)
    teacher.load_state_dict(t_ckpt["model_state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = VisualStudentPolicy(
        proprio_dim=PROPRIO_DIM,
        act_dim=ACT_DIM,
        vis_aux_dim=VIS_AUX_DIM,
        aux_dim=AUX_DIM,
        vis_dim=128,
        gru_dim=256,
        pretrained_backbone=cfg.pretrained_backbone,
        freeze_stem=False,
    ).to(device)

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
    vec_env = SubprocPourVecEnv(cfg.num_envs, env_kwargs, base_seed=cfg.seed + 2000)

    # Step 2A: Pretrain RGB-D wrist encoder + visibility-aware camera-frame aux_head
    pt_stats, raw_seed_eps, val_enc_pack = pretrain_visual_encoder(
        vec_env,
        teacher,
        student,
        device,
        cfg.pretrain_scenes,
        cfg.seed_teacher_episodes,
        cfg.pretrain_epochs,
        rng,
    )
    print(
        f"[RGB-D Visual Pretrain] frames={pt_stats['n_train_frames']} "
        f"tube_3d={pt_stats['val_tube_3d_mm']:.1f}mm dish_3d={pt_stats['val_dish_3d_mm']:.1f}mm "
        f"rack_3d={pt_stats['val_rack_3d_mm']:.1f}mm vis_acc={pt_stats['val_vis_acc']*100:.1f}% "
        f"({pt_stats['elapsed_s']}s)",
        flush=True,
    )

    policy_params = (
        list(student.fusion.parameters())
        + list(student.gru.parameters())
        + list(student.mem_aux_head.parameters())
        + list(student.actor_head.parameters())
        + [student.actor_logstd]
    )
    optimizer = torch.optim.AdamW(policy_params, lr=cfg.lr, weight_decay=1e-4)
    round_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.rounds, eta_min=cfg.lr * 0.12)

    seed_buffer: list[dict[str, np.ndarray]] = [
        encode_episode_visuals(student, ep, device, keep_raw=True) for ep in raw_seed_eps
    ]
    del raw_seed_eps
    dagger_buffer: list[dict[str, np.ndarray]] = []
    history = []
    best_score = -1e9
    best_path = out_dir / "visual_dagger_best.pt"
    t0 = time.time()

    try:
        for r_idx in range(cfg.rounds):
            beta = _beta_schedule(r_idx, cfg.rounds)
            n_ep = cfg.seed_epochs if r_idx == 0 else cfg.epochs_per_round
            t_col = time.time()

            if r_idx == 0:
                r_stats = {"rollout_success": 1.0, "rollout_poured": 1.0, "rollout_spill": 0.0, "rollout_hold": 1.0}
            else:
                new_raw, r_stats = collect_dagger_episodes(
                    vec_env, teacher, student, device, cfg.episodes_per_round, beta, rng
                )
                dagger_buffer.extend([encode_episode_visuals(student, ep, device, keep_raw=True) for ep in new_raw])
                max_dag = max(1, cfg.max_buffer_episodes - len(seed_buffer))
                if len(dagger_buffer) > max_dag:
                    dagger_buffer = dagger_buffer[-max_dag:]

            buffer = seed_buffer + dagger_buffer

            # Periodic eye-in-hand encoder refresh on aggregated on-policy student wrist viewpoints
            if r_idx in cfg.encoder_refresh_rounds and len(dagger_buffer) > 0:
                t_ref = time.time()
                rr, dd, vv = [], [], []
                for ep in buffer:
                    si = np.arange(0, len(ep["t_act"]), 3)
                    rr.append(ep["rgb"][si])
                    dd.append(ep["depth"][si])
                    vv.append(ep["vis_aux_gt"][si])
                _train_encoder_epochs(
                    student,
                    np.concatenate(rr, axis=0),
                    np.concatenate(dd, axis=0),
                    np.concatenate(vv, axis=0),
                    epochs=cfg.encoder_refresh_epochs,
                    lr=2.5e-4,
                    rng=rng,
                    device=device,
                    bs=64,
                )
                ref_m = _eval_encoder_metrics(student, *val_enc_pack, device)
                # Re-encode cached features with refreshed encoder
                for ep in buffer:
                    enc_new = encode_episode_visuals(
                        student,
                        {
                            "rgb": ep["rgb"],
                            "depth": ep["depth"],
                            "vis_aux": ep["vis_aux_gt"],
                            "proprio": ep["proprio"],
                            "prev_act": ep["prev_act"],
                            "t_act": ep["t_act"],
                            "aux": ep["aux"],
                        },
                        device,
                        keep_raw=False,
                    )
                    ep["vis"] = enc_new["vis"]
                    ep["vis_aux_feat"] = enc_new["vis_aux_feat"]
                print(
                    f"  [Encoder Refresh r={r_idx+1}] tube_3d={ref_m['val_tube_3d_mm']:.1f}mm "
                    f"dish_3d={ref_m['val_dish_3d_mm']:.1f}mm vis_acc={ref_m['val_vis_acc']*100:.1f}% "
                    f"({time.time()-t_ref:.1f}s)",
                    flush=True,
                )

            student.fusion.train()
            student.gru.train()
            student.mem_aux_head.train()
            student.actor_head.train()
            steps_per_epoch = max(24, len(buffer) // max(1, cfg.batch_size // 2))
            total_act_loss = 0.0
            total_aux_loss = 0.0
            n_grad = 0

            for _ in range(n_ep):
                for _ in range(steps_per_epoch):
                    vis_b, vaux_b, prop_b, pact_b, tact_b, aux_b, mask_b = _sample_feature_batch(
                        buffer, cfg.batch_size, cfg.chunk_len, rng, device
                    )
                    vis_b = vis_b + torch.randn_like(vis_b) * 0.02
                    vaux_b = vaux_b + torch.randn_like(vaux_b) * 0.005
                    fused = student.fusion(torch.cat([vis_b, prop_b, pact_b, vaux_b], dim=-1))
                    out, _ = student.gru(fused, student.init_hidden(vis_b.shape[0], device))
                    mem_aux = student.mem_aux_head(out)
                    mean = torch.tanh(student.actor_head(torch.cat([out, mem_aux, prop_b], dim=-1)))

                    act_err = F.smooth_l1_loss(mean, tact_b, reduction="none").mean(dim=-1)
                    act_loss = (act_err * mask_b).sum() / (mask_b.sum() + 1e-6)
                    m_aux_err = ((mem_aux - aux_b) ** 2).mean(dim=-1)
                    aux_loss = (m_aux_err * mask_b).sum() / (mask_b.sum() + 1e-6)
                    loss = act_loss + cfg.aux_coef * aux_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy_params, 1.0)
                    optimizer.step()
                    total_act_loss += float(act_loss.item())
                    total_aux_loss += float(aux_loss.item())
                    n_grad += 1

            round_sched.step()
            ev = evaluate_visual_policy(
                student,
                device,
                rand_cfg,
                rgb_size=(cfg.rgb_w, cfg.rgb_h),
                n_episodes=cfg.eval_episodes,
                seed_base=12000,
                augment_images=True,
                grasp_mode=cfg.grasp_mode,
                layout=cfg.layout,
            )
            rec = {
                "round": r_idx,
                "beta": beta,
                "buffer_episodes": len(buffer),
                "act_loss": total_act_loss / max(n_grad, 1),
                "aux_loss": total_aux_loss / max(n_grad, 1),
                "elapsed_s": time.time() - t0,
                **r_stats,
                **{f"eval_{k}": v for k, v in ev.items()},
            }
            history.append(rec)
            print(
                f"[DAgger r={r_idx+1:2d}/{cfg.rounds}] beta={beta:.2f} buf={len(buffer):3d} "
                f"act_l={rec['act_loss']:.4f} aux_l={rec['aux_loss']:.4f} "
                f"EVAL: succ={ev['success_rate']*100:5.1f}% pour={ev['mean_poured']*100:5.1f}% "
                f"spill={ev['mean_spill']*100:4.1f}% hold={ev['hold_rate']*100:5.1f}% "
                f"pos_mse={ev['aux_pos_mse']:.4f} ({time.time()-t_col:.1f}s)",
                flush=True,
            )
            score = ev["success_rate"] * 1000.0 + ev["mean_return"]
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "student_state": student.state_dict(),
                        "config": asdict(cfg),
                        "robot": "piper_x",
                        "camera": "gemini305_wrist_rgbd",
                        "grasp_mode": cfg.grasp_mode,
                        "layout": cfg.layout,
                        "proprio_dim": PROPRIO_DIM,
                        "vis_aux_dim": VIS_AUX_DIM,
                        "aux_dim": AUX_DIM,
                        "eval": ev,
                        "round": r_idx,
                        "rgb_size": [cfg.rgb_w, cfg.rgb_h],
                    },
                    best_path,
                )
    finally:
        vec_env.close()

    (out_dir / "dagger_history.json").write_text(json.dumps(history, indent=2))
    return best_path
