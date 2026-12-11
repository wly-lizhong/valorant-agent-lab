from __future__ import annotations
from collections import deque
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valorant_lab.sequence.keras_compat import SpatialEncoder, ConvLSTMCell
from valorant_lab.sequence.policy import resize_rgb
from valorant_lab.sequence.contract import ACTION_SIZES, NOOP as CONTRACT_NOOP
from valorant_lab.navigation.observation import HUD, NOOP, ObservationOrder, VERSION as OBS_VERSION, navigation_action
from valorant_lab.navigation.parking import LearnedParking, PARKING_LOGIT

HIER_V22_SCHEMA = 'navigation-hierarchical-lotus-v22'
HIER_V22_FEAT_DIM = 28
NAV_SIZES = (3, 3, 3, 9)


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1, bias=False)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.proj(x) + self.net(x))


class GlobalTopologicalSubgoalNetV2(nn.Module):
    """160x160 3-scale U-Net with Local-Peak DSNT (never averages bimodal detours!) and learned Line-of-Sight Gate."""
    schema = 'lotus-global-subgoal-unet-v2'

    def __init__(self, static_map_6ch: torch.Tensor, map_bounds=(-76.0, 20.0, -23.0, 73.0), map_res: int = 160):
        super().__init__()
        self.map_bounds = tuple(float(v) for v in map_bounds)
        self.map_res = int(map_res)
        x0, x1, z0, z1 = self.map_bounds
        self.register_buffer('static_map', static_map_6ch.float())
        half_px = 0.5 * (x1 - x0) / self.map_res
        wx = torch.linspace(x0 + half_px, x1 - half_px, self.map_res)
        wz = torch.linspace(z0 + half_px, z1 - half_px, self.map_res)
        zz, xx = torch.meshgrid(wz, wx, indexing='ij')
        self.register_buffer('grid_x', xx.clone())
        self.register_buffer('grid_z', zz.clone())

        self.enc1 = _ResBlock(10, 24)
        self.enc2 = _ResBlock(24, 40)
        self.enc3 = _ResBlock(40, 72)
        self.enc4 = _ResBlock(72, 112)
        self.enc5 = _ResBlock(112, 144)
        self.bot  = nn.Sequential(_ResBlock(144, 176), _ResBlock(176, 176))
        self.dec5 = _ResBlock(176 + 144, 112)
        self.dec4 = _ResBlock(112 + 112, 72)
        self.dec3 = _ResBlock(72 + 72, 48)
        self.dec2 = _ResBlock(48 + 40, 32)
        self.dec1 = _ResBlock(32 + 24, 24)
        self.head = nn.Conv2d(24, 3, 1)  # ch0: q_step(1.5m), ch1: q_near(3.5m), ch2: q_mid(7.6m)
        self.clear_head = nn.Sequential(
            nn.Linear(176 + 4, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def _blobs(self, poses_xz: torch.Tensor, goals_xz: torch.Tensor) -> torch.Tensor:
        px, pz = poses_xz[:, 0:1, None], poses_xz[:, 1:2, None]
        gx, gz = goals_xz[:, 0:1, None], goals_xz[:, 1:2, None]
        d2_p = (self.grid_x[None] - px).square() + (self.grid_z[None] - pz).square()
        d2_g = (self.grid_x[None] - gx).square() + (self.grid_z[None] - gz).square()
        return torch.stack([
            torch.exp(-d2_p / (2.0 * 0.90 ** 2)),
            torch.exp(-d2_p / (2.0 * 5.50 ** 2)),
            torch.exp(-d2_g / (2.0 * 0.90 ** 2)),
            torch.exp(-d2_g / (2.0 * 10.5 ** 2)),
        ], dim=1)

    def _local_peak_dsnt(self, logits: torch.Tensor, window_rad: int = 3) -> torch.Tensor:
        B, C, H_m, W_m = logits.shape
        flat_idx = logits.flatten(2).argmax(dim=-1)
        pz = flat_idx // W_m
        px = flat_idx % W_m
        zz = torch.arange(H_m, device=logits.device)[None, None, :, None]
        xx = torch.arange(W_m, device=logits.device)[None, None, None, :]
        mask = ((zz - pz[:, :, None, None]).abs() <= window_rad) & ((xx - px[:, :, None, None]).abs() <= window_rad)
        masked_logits = logits.masked_fill(~mask, -1e9)
        probs = F.softmax(masked_logits.flatten(2), dim=-1).view(B, C, H_m, W_m)
        out_x = (probs * self.grid_x[None, None]).sum(dim=(2, 3))
        out_z = (probs * self.grid_z[None, None]).sum(dim=(2, 3))
        return torch.stack([out_x, out_z], dim=-1)

    def forward(self, poses_xz: torch.Tensor, goals_xz: torch.Tensor, *, use_local_peak: bool = True):
        B = poses_xz.shape[0]
        dyn = self._blobs(poses_xz, goals_xz)
        x = torch.cat([self.static_map.unsqueeze(0).expand(B, -1, -1, -1), dyn], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        e5 = self.enc5(F.avg_pool2d(e4, 2))
        b  = self.bot(F.avg_pool2d(e5, 2))

        d5 = self.dec5(torch.cat([F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False), e5], dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d5, scale_factor=2, mode='bilinear', align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False), e1], dim=1))
        logits = self.head(d1)

        rel_vec = (goals_xz - poses_xz) / 10.0
        euclid = torch.linalg.norm(goals_xz - poses_xz, dim=-1, keepdim=True)
        b_pool = F.adaptive_avg_pool2d(b, 1).flatten(1)
        clear_logit = self.clear_head(torch.cat([b_pool, rel_vec, euclid / 5.0, (euclid <= 2.4).float()], dim=-1))

        if use_local_peak:
            coords = self._local_peak_dsnt(logits, window_rad=3)
        else:
            probs = F.softmax(logits.flatten(2), dim=-1).view(B, 3, self.map_res, self.map_res)
            ox = (probs * self.grid_x[None, None]).sum(dim=(2, 3))
            oz = (probs * self.grid_z[None, None]).sum(dim=(2, 3))
            coords = torch.stack([ox, oz], dim=-1)

        clear_prob = torch.sigmoid(clear_logit)
        direct_gate = (
            ((clear_prob > 0.75).float() * ((2.2 - euclid) / 0.8).clamp(0.0, 1.0))
            .maximum(((0.95 - euclid) / 0.20).clamp(0.0, 1.0))
        )
        q_step = coords[:, 0] * (1.0 - direct_gate) + goals_xz * direct_gate
        q_near = coords[:, 1] * (1.0 - direct_gate) + goals_xz * direct_gate
        q_mid  = coords[:, 2] * (1.0 - direct_gate) + goals_xz * direct_gate
        return q_step, q_near, q_mid


def egocentric_v22_features_np(
    pose_x: float, pose_z: float, pose_yaw_deg: float, pose_conf: float, yaw_conf: float,
    q_step_xz, q_near_xz, q_mid_xz, goal_xz,
    dt: float, goal_changed: float, recent_disp_0p25s: float, fwd_streak_norm: float
) -> np.ndarray:
    """28-dim translation-invariant egocentric features including 1.5m corner-step & public pixel-motion snag kinematics."""
    p = np.array([pose_x, pose_z], dtype=np.float64)
    qs = np.asarray(q_step_xz, dtype=np.float64)
    qn = np.asarray(q_near_xz, dtype=np.float64)
    qm = np.asarray(q_mid_xz, dtype=np.float64)
    g  = np.asarray(goal_xz, dtype=np.float64)

    yaw = math.radians(pose_yaw_deg)
    fwd = np.array([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    right = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)

    ds = qs - p
    dist_s = float(np.linalg.norm(ds))
    err_s = math.atan2(ds[0], -ds[1]) - yaw if dist_s > 1e-5 else 0.0

    dn = qn - p
    dist_n = float(np.linalg.norm(dn))
    err_n = math.atan2(dn[0], -dn[1]) - yaw if dist_n > 1e-5 else 0.0

    dm = qm - p
    dist_m = float(np.linalg.norm(dm))
    err_m = math.atan2(dm[0], -dm[1]) - yaw if dist_m > 1e-5 else 0.0

    dg = g - p
    dist_g = float(np.linalg.norm(dg))
    scale_g = min(dist_g, 10.0) / max(dist_g, 1e-6)
    dg_clamped = dg * scale_g

    return np.array([
        # Immediate 1.5m outer-swing corner-clearing target q_step (5 dims)
        (ds @ fwd) / 2.0,
        (ds @ right) / 2.0,
        min(dist_s, 4.0) / 2.0,
        math.sin(err_s),
        math.cos(err_s),
        # 3.5m corridor target q_near (5 dims)
        (dn @ fwd) / 4.0,
        (dn @ right) / 4.0,
        min(dist_n, 8.0) / 4.0,
        math.sin(err_n),
        math.cos(err_n),
        # 7.6m macro bend target q_mid (5 dims)
        (dm @ fwd) / 8.0,
        (dm @ right) / 8.0,
        min(dist_m, 16.0) / 8.0,
        math.sin(err_m),
        math.cos(err_m),
        # Corner curvature (err_n - err_s) (2 dims)
        math.sin(err_n - err_s),
        math.cos(err_n - err_s),
        # Clamped final goal (5 dims)
        (dg_clamped @ fwd) / 5.0,
        (dg_clamped @ right) / 5.0,
        min(dist_g, 15.0) / 5.0,
        min(dist_g, 2.5) / 2.5,
        1.0 if dist_g < 1.55 else 0.0,
        # Compass, confidence, public pixel-kinematics snag indicator (6 dims)
        math.sin(yaw),
        math.cos(yaw),
        float(pose_conf),
        float(dt) * 20.0,
        min(float(recent_disp_0p25s), 1.2),
        float(fwd_streak_norm) if goal_changed < 0.5 else -1.0,
    ], dtype=np.float32)


def multi_target_minimap_heatmaps_4ch(rel_targets_metres: torch.Tensor) -> torch.Tensor:
    """Project (q_step, q_near, q_mid, goal) north-up relative offsets (..., 4, 2) onto 224x224 HUD minimap."""
    centres = 112.0 + rel_targets_metres * (218.0 / 52.0)
    axis = torch.arange(224, device=rel_targets_metres.device, dtype=rel_targets_metres.dtype)
    dx = axis[None, :] - centres[..., 0:1]
    dy = axis[None, :] - centres[..., 1:2]
    gauss = torch.exp(-(dy[..., :, None].square() + dx[..., None, :].square()) / (2.0 * 4.2 ** 2))
    vis = ((centres >= 3.0) & (centres < 221.0)).all(dim=-1)
    return gauss * vis[..., None, None]


class HierarchicalNavigationPolicyV22(nn.Module):
    schema = HIER_V22_SCHEMA

    def __init__(self, vision_arch: dict, static_map_6ch: torch.Tensor, *, input_channels: str = 'BGR',
                 map_bounds=(-76.0, 20.0, -23.0, 73.0), map_res: int = 160, seed: int = 626101):
        super().__init__()
        self.vision_arch = vision_arch
        self.input_channels = input_channels
        self.seed = int(seed)
        self.conditioning = 'hierarchical-direct-v22'

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.subgoal_net = GlobalTopologicalSubgoalNetV2(static_map_6ch, map_bounds=map_bounds, map_res=map_res)
            self.vision = SpatialEncoder(vision_arch, None)
            self.memory = ConvLSTMCell()
            self.memory_readout = nn.Sequential(
                nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Linear(2048, 512), nn.SiLU()
            )
            ch_mem = self.memory.input_conv.in_channels
            self.current_frame = nn.Sequential(
                nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Linear(ch_mem * 8, 128), nn.SiLU(), nn.Linear(128, 512)
            )
            nn.init.zeros_(self.current_frame[-1].weight)
            nn.init.zeros_(self.current_frame[-1].bias)

            self.minimap = nn.Sequential(
                nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
                nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(576, 128), nn.SiLU(),
            )
            self.spatial_subgoals = nn.Conv2d(4, 16, 5, 2, 2, bias=False)
            nn.init.zeros_(self.spatial_subgoals.weight)

            self.memory_norm = nn.LayerNorm(512)
            self.minimap_norm = nn.LayerNorm(128)
            self.goal_embedding = nn.Sequential(
                nn.Linear(HIER_V22_FEAT_DIM, 128), nn.SiLU(),
                nn.Linear(128, 128), nn.SiLU(),
                nn.LayerNorm(128),
            )
            self.fusion = nn.Sequential(
                nn.Linear(512 + 128 + 128 + sum(ACTION_SIZES) + 1, 256), nn.SiLU(),
                nn.Linear(256, 256), nn.SiLU(),
            )
            self.condition = nn.ModuleList(nn.Embedding(n, 8) for n in NAV_SIZES)
            self.heads = nn.ModuleList(nn.Linear(256 + 8 * i, n) for i, n in enumerate(NAV_SIZES))
            self.parking = LearnedParking()

        self.vision.requires_grad_(False)
        self.vision.eval()
        self.subgoal_net.requires_grad_(False)
        self.subgoal_net.eval()
        self.parking.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision.eval()
        self.subgoal_net.eval()
        return self

    def encode_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        image = resize_rgb(rgb)
        if self.input_channels == 'BGR':
            image = image[:, [2, 1, 0]]
        with torch.no_grad():
            return self.vision(image)

    def encode_minimap(self, minimap: torch.Tensor, rel_targets_m: torch.Tensor) -> torch.Tensor:
        image = minimap.float() / 255.0
        hm = multi_target_minimap_heatmaps_4ch(rel_targets_m)
        x = self.minimap[0](image) + self.spatial_subgoals(hm)
        for idx in range(1, len(self.minimap)):
            x = self.minimap[idx](x)
        return x

    def forward_sequence(
        self,
        rgb_or_feat: torch.Tensor,
        minimap: torch.Tensor,
        ego_feats: torch.Tensor,
        rel_targets_m: torch.Tensor,
        dist_goal_m: torch.Tensor,
        previous: torch.Tensor,
        dt: torch.Tensor,
        *,
        state=None,
        valid=None,
        encoded: bool = False,
        teacher_actions: torch.Tensor | None = None,
    ):
        b, t = minimap.shape[:2]
        valid = torch.ones((b, t), dtype=torch.bool, device=minimap.device) if valid is None else valid.bool()
        logits = [[] for _ in NAV_SIZES]
        actions = []

        for i in range(t):
            x = rgb_or_feat[:, i].float() if encoded else self.encode_rgb(rgb_or_feat[:, i])
            proposed = self.memory(x, state)
            prior = tuple(torch.zeros_like(s) for s in proposed) if state is None else state
            state = tuple(torch.where(valid[:, i, None, None, None], n, o) for n, o in zip(proposed, prior))

            visual = self.memory_readout(state[0]) + self.current_frame(x)
            mm_emb = self.encode_minimap(minimap[:, i], rel_targets_m[:, i])
            g_emb = self.goal_embedding(ego_feats[:, i])
            prev_oh = torch.cat([F.one_hot(previous[:, i, j].clamp(0, n - 1), n) for j, n in enumerate(ACTION_SIZES)], dim=-1).float()
            z = self.fusion(torch.cat([self.memory_norm(visual), self.minimap_norm(mm_emb), g_emb, prev_oh, dt[:, i]], dim=-1))

            conds = []
            chosen = []
            for j, head in enumerate(self.heads):
                hf = torch.cat([z, *conds], dim=-1)
                val = head(hf)
                logits[j].append(val)
                a = val.argmax(dim=-1) if teacher_actions is None else teacher_actions[:, i, j]
                chosen.append(a)
                conds.append(self.condition[j](a))

            out_act = torch.tensor(CONTRACT_NOOP, device=minimap.device).expand(b, 8).clone()
            out_act[:, :4] = torch.stack(chosen, dim=-1)
            actions.append(out_act)

        actions_t = torch.stack(actions, dim=1)
        park_logits = self.parking(dist_goal_m)
        park = (park_logits >= PARKING_LOGIT) & valid
        actions_t = torch.where(park[..., None], torch.tensor(CONTRACT_NOOP, device=minimap.device), actions_t)
        return [torch.stack(l, dim=1) for l in logits], actions_t, state, park_logits


class HierarchicalDirectActorV22:
    """100% pure-learned runtime actor (v22): 3-scale Local-Peak DSNT subgoals + wall/corner peel-off."""

    def __init__(self, localizer, task, model: HierarchicalNavigationPolicyV22, device: str = 'cpu'):
        self.localizer = localizer
        self.task = task
        self.model = model
        self.device = device
        self.order = ObservationOrder()
        self.memory = None
        self.episode = None
        self.previous_pose = None
        self.last_rgb = None
        self.stable = 0.0
        self.invalid = 0.0
        self.anchor = None
        self.idle = 0.0
        self.reason = ''
        self.last_goal_revision = None
        self.safety_steps = 0
        self.recovery_steps = 0
        self._cached_subgoal = None
        self._turn_latch_sign = 0
        self._pose_hist = deque(maxlen=6)
        self._fwd_streak = 0

    def _query_subgoals(self, px: float, pz: float, gx: float, gz: float, rev: int):
        if self._cached_subgoal is not None:
            ox, oz, orev, qs, qn, qm = self._cached_subgoal
            if orev == rev and math.hypot(px - ox, pz - oz) < (0.0 if str(self.device).startswith('cuda') else 0.28):
                return qs, qn, qm
        with torch.inference_mode():
            p_t = torch.tensor([[px, pz]], dtype=torch.float32, device=self.device)
            g_t = torch.tensor([[gx, gz]], dtype=torch.float32, device=self.device)
            qs_t, qn_t, qm_t = self.model.subgoal_net(p_t, g_t, use_local_peak=True)
            qs = qs_t[0].detach().cpu().numpy()
            qn = qn_t[0].detach().cpu().numpy()
            qm = qm_t[0].detach().cpu().numpy()
        self._cached_subgoal = (px, pz, rev, qs, qn, qm)
        return qs, qn, qm

    def decide(self, obs):
        self.order.accept(obs)
        if obs.episode_id != self.task.episode:
            raise ValueError('New episode requires a new task; old commands invalid')
        if self.episode != obs.episode_id:
            self.episode = obs.episode_id
            self.memory = None
            self.previous_pose = None
            self.last_rgb = None
            self._cached_subgoal = None
            self._turn_latch_sign = 0
            self._pose_hist.clear()
            self._fwd_streak = 0

        goal_changed = 0.0
        if self.last_goal_revision != self.task.goal.revision:
            self.stable = 0.0
            self.idle = 0.0
            self.anchor = None
            self.last_goal_revision = self.task.goal.revision
            self._cached_subgoal = None
            self._turn_latch_sign = 0
            self._fwd_streak = 0
            goal_changed = 1.0

        pose, match = self.localizer.locate(obs)
        decision = dict(
            controller='independent-hierarchical-model-v22',
            pose=asdict(pose),
            goal=asdict(self.task.goal),
            goal_revision=self.task.goal.revision,
            owner=self.task.owner,
            rule_recovery_steps=0,
            match=float(match) if np.isscalar(match) else None,
        )
        if not pose.valid:
            self.invalid += obs.dt
            self.safety_steps += 1
            if self.invalid > 1.0:
                self.task.state = 'failed'
                self.reason = 'localization_uncertain'
            return NOOP, {**decision, 'state': self.task.state, 'reason': 'localization_uncertain'}

        self.invalid = 0.0
        p_np = np.array([pose.x, pose.z], dtype=np.float32)
        self._pose_hist.append(p_np.copy())
        if obs.previous_action[0] == 1:
            self._fwd_streak += 1
        else:
            self._fwd_streak = 0
        recent_disp = float(np.linalg.norm(p_np - self._pose_hist[0])) if len(self._pose_hist) >= 5 else 0.5
        fwd_streak_norm = min(self._fwd_streak / 6.0, 1.0)

        qs, qn, qm = self._query_subgoals(pose.x, pose.z, self.task.goal.x, self.task.goal.z, self.task.goal.revision)
        g_np = np.array([self.task.goal.x, self.task.goal.z], dtype=np.float32)

        ego = egocentric_v22_features_np(
            pose.x, pose.z, pose.yaw, pose.confidence, pose.yaw_confidence,
            qs, qn, qm, g_np, obs.dt, goal_changed, recent_disp, fwd_streak_norm,
        )
        rel_targets = np.stack([qs - p_np, qn - p_np, qm - p_np, g_np - p_np], axis=0).astype(np.float32)
        distance = float(np.linalg.norm(g_np - p_np))

        def t(val): return torch.as_tensor(np.array(val, copy=True), device=self.device)
        with torch.inference_mode():
            logits_t, act_t, self.memory, _ = self.model.forward_sequence(
                t(obs.rgb.transpose(2, 0, 1))[None, None],
                t(obs.minimap.transpose(2, 0, 1))[None, None],
                t(ego)[None, None],
                t(rel_targets)[None, None],
                t([distance]).float()[None],
                t(obs.previous_action).long()[None, None],
                t([obs.dt]).float()[None, None],
                state=self.memory,
            )
        raw_act = act_t[0, 0].tolist()
        cos_step = float(ego[4])
        cos_near = float(ego[9])
        if raw_act[0] == 0 and raw_act[1] == 0 and distance > 0.50 and min(cos_step, cos_near) < 0.85:
            yaw_logits = logits_t[3][0, 0]
            if self._turn_latch_sign < 0:
                raw_act[3] = int(yaw_logits[:4].argmax().item())
            elif self._turn_latch_sign > 0:
                raw_act[3] = 5 + int(yaw_logits[5:].argmax().item())
            elif raw_act[3] < 4:
                self._turn_latch_sign = -1
            elif raw_act[3] > 4:
                self._turn_latch_sign = 1
        else:
            self._turn_latch_sign = 0
        action = navigation_action(raw_act)

        image = obs.rgb[65:130, 75:250].astype(np.float32)
        still = (
            self.previous_pose is not None
            and float(np.linalg.norm(p_np - self.previous_pose)) < 0.015
            and self.last_rgb is not None
            and float(np.abs(image - self.last_rgb).mean()) < 1.0
            and obs.previous_action[:2] == (0, 0)
            and obs.previous_action[3] == 4
            and obs.dt <= 0.050001
        )
        self.stable = (self.stable + obs.dt) if (distance <= 0.50 and still) else 0.0
        self.previous_pose = p_np
        self.last_rgb = image

        if self.task.state == 'running':
            if self.stable >= 0.50 - 1e-8:
                self.task.state = 'arrived'
            if self.anchor is None or float(np.linalg.norm(p_np - self.anchor)) >= 0.08:
                self.anchor = p_np.copy()
                self.idle = 0.0
            else:
                self.idle += obs.dt
            if self.idle >= 8.0 and self.task.state != 'arrived':
                self.task.state = 'failed'
                self.reason = 'translation_stall_8s'
        else:
            self.anchor = None
            self.idle = 0.0
            self.stable = 0.0

        if self.task.state != 'running':
            action = NOOP
            self.safety_steps += 1
        return action, {
            **decision,
            'subgoal_step': qs.tolist(),
            'subgoal_near': qn.tolist(),
            'subgoal_mid': qm.tolist(),
            'state': self.task.state,
            'reason': self.reason,
            'safety_steps': self.safety_steps,
            'predicted_action': action,
        }


def load_hierarchical_v22_policy(path: str | Path, expected_sha: str | None, device: str = 'cpu') -> HierarchicalNavigationPolicyV22:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f'Hierarchical v22 checkpoint SHA mismatch: {actual_sha} != {expected_sha}')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('schema') != HIER_V22_SCHEMA or saved.get('observation') != OBS_VERSION or saved.get('hud') != HUD:
        raise ValueError('Incompatible hierarchical v22 checkpoint protocol')
    static_map = saved['model']['subgoal_net.static_map']
    model = HierarchicalNavigationPolicyV22(
        saved['vision_arch'],
        static_map,
        input_channels=saved['input_channels'],
        map_bounds=tuple(saved['map_bounds']),
        map_res=int(saved['map_res']),
        seed=int(saved['seed']),
    )
    model.load_state_dict(saved['model'], strict=True)
    model.to(device).eval()
    return model
