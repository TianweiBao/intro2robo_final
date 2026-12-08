"""Neural architectures for PiperX + wrist Gemini 305 RGB-D visual RL pouring.

Key design choices for eye-in-hand RGB-D sim-to-real transfer:
  - 5-channel RGB-D input [R, G, B, depth_norm, depth_valid] at 256x160 (16:10 Gemini 305 native aspect).
  - Stride-4 FPN ResNet-18 (GroupNorm) + CoordConv + Stride-4 Metric Depth injection + 32-keypoint
    2D Spatial Softmax resolving the #FC9A32 rack, translucent 50 mL water tube, and #FC9A32 dish.
  - Visibility-aware single-frame `aux_head` (12-D): predicts camera-frame 3D positions
    [tube_cam(3), dish_cam(3), rack_cam(3)] + binary visibility logits [vis_tube, vis_dish, vis_rack]
    so off-screen objects never corrupt visual encoder gradients!
  - Recurrent GRU policy trunk + `mem_aux_head` (12-D): fuses wrist RGB-D stream with proprioception
    to maintain persistent world-frame belief of the dish while grasping and track wrist-roll pouring.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torchvision.models import ResNet18_Weights, resnet18

from pour_sim import specs as S
from pour_sim.env import ACT_DIM, AUX_DIM, PROPRIO_DIM, STATE_DIM, VIS_AUX_DIM


class RunningNorm(nn.Module):
    """Online mean/variance normalizer stored as module buffers (automatically saved in checkpoints)."""

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = float(clip)
        self.eps = float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_flat = x.reshape(-1, x.shape[-1])
        batch_count = x_flat.shape[0]
        if batch_count == 0:
            return
        batch_mean = x_flat.mean(dim=0)
        batch_var = x_flat.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-6))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(out, -self.clip, self.clip)


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(in_dim: int, hidden: int, out_dim: int, out_gain: float = 0.01) -> nn.Sequential:
    return nn.Sequential(
        _ortho_init(nn.Linear(in_dim, hidden)),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        _ortho_init(nn.Linear(hidden, hidden)),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        _ortho_init(nn.Linear(hidden, hidden)),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        _ortho_init(nn.Linear(hidden, out_dim), gain=out_gain),
    )


class TeacherActorCritic(nn.Module):
    """Stage 1 privileged-state PPO actor-critic."""

    def __init__(self, state_dim: int = STATE_DIM, act_dim: int = ACT_DIM, hidden: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.obs_norm = RunningNorm(state_dim)
        self.actor_mean = _mlp(state_dim, hidden, act_dim, out_gain=0.01)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.8))
        self.critic = _mlp(state_dim, hidden, 1, out_gain=1.0)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.obs_norm(state)
        mean = torch.tanh(self.actor_mean(s))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.5, 0.5)).expand_as(mean)
        value = self.critic(s).squeeze(-1)
        return mean, std, value

    def get_action_and_value(
        self, state: torch.Tensor, action: torch.Tensor | None = None, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, value = self.forward(state)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value


class SpatialSoftmax(nn.Module):
    """Differentiable 2D spatial expectation extracting (u, v) coordinates in [-1, 1] per channel."""

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(math.log(temperature)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = torch.exp(torch.clamp(self.log_temp, -2.0, 2.0))
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = grid_x.reshape(1, 1, h * w)
        grid_y = grid_y.reshape(1, 1, h * w)
        exp_x = (attn * grid_x).sum(dim=-1)
        exp_y = (attn * grid_y).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)  # (B, 2*C)


def _replace_bn_with_gn(module: nn.Module, max_groups: int = 16) -> nn.Module:
    """Replace BatchNorm2d with GroupNorm for stable correlated RL / DAgger rollouts."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = min(max_groups, c)
            while c % g != 0:
                g -= 1
            gn = nn.GroupNorm(g, c)
            with torch.no_grad():
                if child.weight is not None:
                    gn.weight.copy_(child.weight)
                if child.bias is not None:
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _replace_bn_with_gn(child, max_groups=max_groups)
    return module


def compute_vis_aux_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Visibility-masked camera-frame 3D regression + visibility BCE loss.

    pred / target layout (..., 12):
      [0:3]  tube_cam_xyz / 0.5
      [3:6]  dish_cam_xyz / 0.5
      [6:9]  rack_cam_xyz / 0.5
      [9:12] visibility logits (pred) / binary targets in {0, 1} (target) for (tube, dish, rack)
    """
    pred_f = pred.float()
    tgt_f = target.float()
    vis_t = tgt_f[..., 9:12]  # (..., 3)
    vis_logits = pred_f[..., 9:12]
    bce = F.binary_cross_entropy_with_logits(vis_logits, vis_t)

    # Smooth-L1 regression masked strictly to objects visible in the current wrist frame
    pos_losses = []
    for k in range(3):
        m = vis_t[..., k : k + 1]  # (..., 1)
        err = F.smooth_l1_loss(pred_f[..., 3 * k : 3 * (k + 1)], tgt_f[..., 3 * k : 3 * (k + 1)], reduction="none", beta=0.1)
        masked = (err.mean(dim=-1, keepdim=True) * m).sum() / (m.sum() + 1e-5)
        pos_losses.append(masked)
    pos_loss = (pos_losses[0] + pos_losses[1] + 0.5 * pos_losses[2]) / 2.5
    return pos_loss + 0.15 * bce


class WristRGBDEncoder(nn.Module):
    """Stride-4 FPN ResNet-18 (GroupNorm) + CoordConv + Metric Depth Injection + 2D Spatial Softmax.

    Takes aligned Orbbec Gemini 305 RGB (H, W, 3 uint8) + Depth (H, W uint16 in 0.1 mm units, 0=invalid):
      - Converts to 5 channels [R, G, B, depth_norm, depth_valid]
      - Fuses Stride-4 (40x64) and Stride-8 (20x32) features + CoordConv (u, v) + Stride-4 (depth, valid)
      - Extracts 32 sub-pixel Spatial Softmax keypoints + pooled global visual-depth context -> 128-D feature.
    """

    def __init__(
        self,
        num_keypoints: int = 32,
        out_dim: int = 128,
        pretrained: bool = True,
        freeze_stem: bool = False,
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        _replace_bn_with_gn(backbone)

        # Adapt conv1 from 3 -> 5 channels ([R, G, B, depth_norm, depth_valid]) preserving pretrained RGB filters
        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(
            5,
            old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv1.weight[:, :3].copy_(old_conv1.weight)
            nn.init.kaiming_normal_(new_conv1.weight[:, 3:], mode="fan_out", nonlinearity="relu")
            new_conv1.weight[:, 3:].mul_(0.25)
        backbone.conv1 = new_conv1

        self.conv_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 64 ch, stride 4 (40x64 for 160x256)
        self.layer2 = backbone.layer2  # 128 ch, stride 8 (20x32 for 160x256)
        if freeze_stem:
            for p in self.conv_stem.parameters():
                p.requires_grad = False

        self.lat1 = nn.Conv2d(64, 96, kernel_size=1)
        self.lat2 = nn.Conv2d(128, 96, kernel_size=1)
        # 96 FPN + 2 CoordConv (u, v) + 2 Stride-4 metric depth (depth_norm, depth_valid) = 100 ch
        self.fpn_conv = nn.Sequential(
            nn.Conv2d(100, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.kp_conv = nn.Conv2d(128, num_keypoints, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax()
        self.pool_proj = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU())
        self.out_proj = nn.Sequential(
            nn.Linear(num_keypoints * 2 + 64, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb_u8_or_f32: torch.Tensor, depth_u16_or_f32: torch.Tensor) -> torch.Tensor:
        x = rgb_u8_or_f32
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.dtype == torch.uint8 or x.max() > 1.5:
            x = x.float() / 255.0
        else:
            x = x.float()
        x = (x - self.img_mean) / self.img_std

        d = depth_u16_or_f32
        if d.ndim == 3:
            d = d.unsqueeze(1)
        if d.dtype in (torch.uint16, torch.int32, torch.int64):
            d_f = d.float()
            d_valid = (d_f > 0.5).float()
            d_m = d_f / float(S.GEMINI305_DEPTH_SCALE)
        else:
            d_m = d.float()
            d_valid = (d_m > 1e-4).float()
        d_norm = torch.clamp(d_m / float(S.GEMINI305_DEPTH_MAX_M), 0.0, 1.0) * d_valid

        inp = torch.cat([x, d_norm, d_valid], dim=1)
        s = self.conv_stem(inp)
        f1 = self.layer1(s)
        f2 = self.layer2(f1)
        fpn = self.lat1(f1) + F.interpolate(self.lat2(f2), size=f1.shape[-2:], mode="bilinear", align_corners=False)

        b, _, h, w = fpn.shape
        ys = torch.linspace(-1.0, 1.0, h, device=fpn.device, dtype=fpn.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=fpn.device, dtype=fpn.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)

        # Inject Stride-4 valid-weighted metric depth & coverage right beside CoordConv
        d_s4_sum = F.adaptive_avg_pool2d(d_norm, (h, w))
        v_s4 = F.adaptive_avg_pool2d(d_valid, (h, w))
        d_s4 = (d_s4_sum / v_s4.clamp(min=1e-4)) * (v_s4 > 0.05).float()

        feat = self.fpn_conv(torch.cat([fpn, coords, d_s4.to(fpn.dtype), v_s4.to(fpn.dtype)], dim=1))
        kps = self.spatial_softmax(self.kp_conv(feat))
        pooled = self.pool_proj(feat.mean(dim=(2, 3)))
        return self.out_proj(torch.cat([kps, pooled], dim=-1))


# Legacy alias
OverheadVisualEncoder = WristRGBDEncoder


class VisualStudentPolicy(nn.Module):
    """Closed-loop wrist RGB-D + proprioception recurrent (GRU) policy for PiperX water pouring."""

    def __init__(
        self,
        proprio_dim: int = PROPRIO_DIM,
        act_dim: int = ACT_DIM,
        vis_aux_dim: int = VIS_AUX_DIM,
        aux_dim: int = AUX_DIM,
        vis_dim: int = 128,
        gru_dim: int = 256,
        pretrained_backbone: bool = True,
        freeze_stem: bool = False,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.act_dim = act_dim
        self.vis_aux_dim = vis_aux_dim
        self.aux_dim = aux_dim
        self.gru_dim = gru_dim

        self.encoder = WristRGBDEncoder(
            num_keypoints=32,
            out_dim=vis_dim,
            pretrained=pretrained_backbone,
            freeze_stem=freeze_stem,
        )
        # Purely visual single-frame camera-space 3D geometry + visibility head
        self.aux_head = nn.Sequential(
            nn.Linear(vis_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, vis_aux_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(vis_dim + proprio_dim + act_dim + vis_aux_dim, gru_dim),
            nn.LayerNorm(gru_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(gru_dim, gru_dim, batch_first=True)
        # Memory-conditioned world-frame belief & progress head
        self.mem_aux_head = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, aux_dim),
        )
        self.actor_head = nn.Sequential(
            _ortho_init(nn.Linear(gru_dim + aux_dim + proprio_dim, 192)),
            nn.LayerNorm(192),
            nn.SiLU(),
            _ortho_init(nn.Linear(192, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho_init(nn.Linear(128, act_dim), gain=0.05),
        )
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -1.8))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    @staticmethod
    def _vis_aux_features(raw_vis_aux: torch.Tensor) -> torch.Tensor:
        """Convert visibility logits in raw_vis_aux[..., 9:12] to probabilities before feeding GRU."""
        return torch.cat([raw_vis_aux[..., :9], torch.sigmoid(raw_vis_aux[..., 9:12])], dim=-1)

    def forward_step(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        prev_action: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward for rollout and hardware inference.

        Returns (mean_action, std, mem_aux_pred, next_hidden).
        """
        vis = self.encoder(rgb, depth)
        vis_aux_raw = self.aux_head(vis)
        vis_aux_feat = self._vis_aux_features(vis_aux_raw)
        fused = self.fusion(torch.cat([vis, proprio, prev_action, vis_aux_feat], dim=-1))
        out, next_h = self.gru(fused.unsqueeze(1), hidden)
        out = out.squeeze(1)
        mem_aux = self.mem_aux_head(out)
        mean = torch.tanh(self.actor_head(torch.cat([out, mem_aux, proprio], dim=-1)))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.5, -0.3)).expand_as(mean)
        return mean, std, mem_aux, next_h

    def forward_sequence(
        self,
        rgb_seq: torch.Tensor,         # (B, T, H, W, 3)
        depth_seq: torch.Tensor,       # (B, T, H, W)
        proprio_seq: torch.Tensor,     # (B, T, proprio_dim)
        prev_act_seq: torch.Tensor,    # (B, T, act_dim)
        init_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence forward returning (mean, std, vis_aux_raw, mem_aux, final_h)."""
        b, t = rgb_seq.shape[:2]
        vis = self.encoder(
            rgb_seq.reshape(b * t, *rgb_seq.shape[2:]),
            depth_seq.reshape(b * t, *depth_seq.shape[2:]),
        ).reshape(b, t, -1)
        vis_aux_raw = self.aux_head(vis)
        vis_aux_feat = self._vis_aux_features(vis_aux_raw)
        fused = self.fusion(torch.cat([vis, proprio_seq, prev_act_seq, vis_aux_feat], dim=-1))
        if init_h is None:
            init_h = self.init_hidden(b, rgb_seq.device)
        out, final_h = self.gru(fused, init_h)
        mem_aux = self.mem_aux_head(out)
        mean = torch.tanh(self.actor_head(torch.cat([out, mem_aux, proprio_seq], dim=-1)))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.5, -0.3)).expand_as(mean)
        return mean, std, vis_aux_raw, mem_aux, final_h


class AsymmetricVisualActorCritic(nn.Module):
    """Stage 3 Asymmetric PPO: Visual GRU Actor (deployable) + Privileged MLP Critic (sim-only)."""

    def __init__(self, student: VisualStudentPolicy, state_dim: int = STATE_DIM, hidden: int = 256):
        super().__init__()
        self.actor = student
        self.state_norm = RunningNorm(state_dim)
        self.critic = _mlp(state_dim, hidden, 1, out_gain=1.0)

    def load_critic_from_teacher(self, teacher: TeacherActorCritic) -> None:
        self.state_norm.load_state_dict(teacher.obs_norm.state_dict())
        self.critic.load_state_dict(teacher.critic.state_dict())

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(self.state_norm(state)).squeeze(-1)
