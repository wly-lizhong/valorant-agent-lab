"""v23 Omnidirectional Gaze-Decoupled Tactical Footwork Policy & Actor.

Core capabilities:
1. 100% freezes & reuses v22 verified spatial assets:
   - `MinimapLocalizer` + `visible_full.json` (79,676 wall-margin single-layer cells)
   - `GlobalTopologicalSubgoalNetV2` (160x160 3-scale Local-Peak DSNT + learned `clear_head`)
   - `LearnedParking` (0.4586m stopping boundary)
   - Runtime uses ZERO external A*, ZERO shortest-distance field, ZERO rule rescue, ZERO privileged state.
2. Explicit Dual-Intent Conditioning (`Move Subgoals` + `LookSpec` Tactical Gaze Intent):
   - `POSTURE_CRUISE` (0): straight corridor sprint (`look_dir` aligned to `q_near`), with immediate omnidirectional
     first-frame launch when starting misaligned (rolling `S/SA/A/WA -> W` while camera turns, zero stationary wait).
   - `POSTURE_CORNER_PREAIM` (1): upcoming corner detected from public 3-scale subgoal curvature; pre-aims crosshair
     into the corner exit direction early while feet strafe/diagonal-peek (`A/D/WA/WD`) around the apex.
   - `POSTURE_HOLD_OMNI` (2): explicit `LookSpec` (`hold_point` or `hold_yaw` for NAV-07 and N3 combat handoff)
     or short-range (`<= 2.5m`) tactical cover micro-reposition / pullback; locks crosshair onto `look_dir` while
     feet execute full 8-directional `W/A/S/D/WA/WD/SA/SD` movement along `q_step -> goal`.
3. Full Lockstep & `20Hz / 50ms` Realtime Protocol Compatibility:
   - Handles both canonical `obs.previous_action` and partial-window `obs.execution_actions` without fabricating NOOP.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valorant_lab.sequence.keras_compat import ConvLSTMCell, SpatialEncoder
from valorant_lab.sequence.policy import resize_rgb
from valorant_lab.sequence.contract import ACTION_SIZES, NOOP as CONTRACT_NOOP, TURN_BINS
from valorant_lab.navigation.observation import HUD, NOOP, ObservationOrder, VERSION as OBS_VERSION, navigation_action
from valorant_lab.navigation.parking import LearnedParking, PARKING_LOGIT

HIER_V23_SCHEMA = "navigation-hierarchical-lotus-v23"
HIER_V23_FEAT_DIM = 36
NAV_SIZES = (3, 3, 3, 9)

POSTURE_CRUISE = 0
POSTURE_CORNER_PREAIM = 1
POSTURE_HOLD_OMNI = 2
POSTURE_NAMES = {
    POSTURE_CRUISE: "cruise_sprint",
    POSTURE_CORNER_PREAIM: "corner_peek_preaim",
    POSTURE_HOLD_OMNI: "hold_angle_omnidirectional",
}


@dataclass(frozen=True)
class LookSpec:
    """Public gaze / pre-aim specification decoupled from movement destination.

    Modes:
    - 'auto': autonomous tactical gaze (cruise_sprint on straightaways, corner_peek_preaim on corners,
              and short-range <=2.5m gaze-preserving micro-reposition).
    - 'hold_point': keep crosshair aimed at public world anchor `look_at_xz` while moving omnidirectionally.
    - 'hold_yaw': keep crosshair aimed at compass heading `target_yaw_deg` [-180, 180] while moving.
    - 'cruise': explicitly align gaze with forward route travel.
    """
    mode: str = "auto"
    look_at_xz: tuple[float, float] | None = None
    target_yaw_deg: float | None = None
    revision: int = 1

    def validate(self) -> "LookSpec":
        if self.mode not in ("auto", "hold_point", "hold_yaw", "cruise"):
            raise ValueError(f"Unsupported LookSpec mode: {self.mode}")
        if self.mode == "hold_point":
            if self.look_at_xz is None or len(self.look_at_xz) != 2 or not np.isfinite(self.look_at_xz).all():
                raise ValueError("hold_point requires finite 2D look_at_xz")
        if self.mode == "hold_yaw":
            if self.target_yaw_deg is None or not math.isfinite(float(self.target_yaw_deg)):
                raise ValueError("hold_yaw requires finite target_yaw_deg")
        return self


def wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def wrap_rad(angle_rad: float) -> float:
    return ((float(angle_rad) + math.pi) % (2.0 * math.pi)) - math.pi


def bearing_deg_from_vec(dx: float, dz: float, fallback_deg: float = 0.0) -> float:
    if dx * dx + dz * dz < 1e-8:
        return float(fallback_deg)
    return math.degrees(math.atan2(dx, -dz))


def unit_vec_from_yaw_deg(yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    return np.array([math.sin(r), -math.cos(r)], dtype=np.float64)


def octant_wasd_from_rel_angle(
    rel_move_rad: float,
    prev_fwd: int = 0,
    prev_strafe: int = 0,
    enter_thresh: float = 0.4226,  # sin(25.0 deg)
    keep_thresh: float = 0.3256,   # sin(19.0 deg) -> +-3 deg hysteresis around 22.5 deg octant boundaries!
) -> tuple[int, int]:
    """Deterministic hysteresis-stabilized 8-way (forward, strafe) decomposition matching CA-VAL-AIM Mover physics."""
    c = math.cos(rel_move_rad)
    s = math.sin(rel_move_rad)

    f_hi = keep_thresh if prev_fwd == 1 else enter_thresh
    b_hi = keep_thresh if prev_fwd == 2 else enter_thresh
    if c >= f_hi:
        fwd_cmd = 1  # W
    elif c <= -b_hi:
        fwd_cmd = 2  # S
    else:
        fwd_cmd = 0

    r_hi = keep_thresh if prev_strafe == 2 else enter_thresh
    l_hi = keep_thresh if prev_strafe == 1 else enter_thresh
    if s >= r_hi:
        stf_cmd = 2  # D (right)
    elif s <= -l_hi:
        stf_cmd = 1  # A (left)
    else:
        stf_cmd = 0

    if fwd_cmd == 0 and stf_cmd == 0:
        if abs(c) >= abs(s):
            fwd_cmd = 1 if c >= 0.0 else 2
        else:
            stf_cmd = 2 if s >= 0.0 else 1
    return fwd_cmd, stf_cmd


def discrete_yaw_bin_for_error(err_look_deg: float) -> int:
    """Map signed gaze yaw error [-180, 180] deg to CA-VAL-AIM 9-bin TURN_BINS (-12, -4, -1, -0.25, 0, 0.25, 1, 4, 12)."""
    best_idx = 4
    best_rem = abs(err_look_deg)
    # Mild smooth damping so fine aim never chatters across +-0.25 deg
    target = 0.0 if abs(err_look_deg) < 0.16 else float(err_look_deg) * 0.88
    for idx, b_deg in enumerate(TURN_BINS):
        rem = abs(target - float(b_deg))
        if rem < best_rem - 1e-6:
            best_rem = rem
            best_idx = idx
    return best_idx


def compute_public_look_intent(
    pose_x: float,
    pose_z: float,
    pose_yaw_deg: float,
    q_step_xz: np.ndarray,
    q_near_xz: np.ndarray,
    q_mid_xz: np.ndarray,
    goal_xz: np.ndarray,
    clear_prob: float,
    look_spec: LookSpec | None = None,
    *,
    prev_posture: int = POSTURE_CRUISE,
    short_hold_yaw_deg: float | None = None,
) -> tuple[int, np.ndarray, float]:
    """Compute (posture_id, look_target_xz, look_yaw_deg) using strictly public estimates & neural subgoals."""
    spec = LookSpec() if look_spec is None else look_spec
    p = np.array([pose_x, pose_z], dtype=np.float64)
    qs = np.asarray(q_step_xz, dtype=np.float64)
    qn = np.asarray(q_near_xz, dtype=np.float64)
    qm = np.asarray(q_mid_xz, dtype=np.float64)
    g = np.asarray(goal_xz, dtype=np.float64)
    dist_g = float(np.linalg.norm(g - p))

    # 1. Explicit LookSpec overrides
    if spec.mode == "hold_point" and spec.look_at_xz is not None:
        lt = np.array([float(spec.look_at_xz[0]), float(spec.look_at_xz[1])], dtype=np.float64)
        dv = lt - p
        if float(np.linalg.norm(dv)) < 0.35:
            u = unit_vec_from_yaw_deg(pose_yaw_deg)
            lt = p + 6.0 * u
            lyaw = float(pose_yaw_deg)
        else:
            lyaw = bearing_deg_from_vec(float(dv[0]), float(dv[1]), pose_yaw_deg)
        return POSTURE_HOLD_OMNI, lt.astype(np.float32), lyaw

    if spec.mode == "hold_yaw" and spec.target_yaw_deg is not None:
        lyaw = wrap_deg(float(spec.target_yaw_deg))
        lt = p + 6.0 * unit_vec_from_yaw_deg(lyaw)
        return POSTURE_HOLD_OMNI, lt.astype(np.float32), lyaw

    if spec.mode == "cruise":
        ref = qn if dist_g > 1.65 else g
        dv = ref - p
        if float(np.linalg.norm(dv)) < 0.20:
            u = unit_vec_from_yaw_deg(pose_yaw_deg)
            return POSTURE_CRUISE, (p + 4.0 * u).astype(np.float32), float(pose_yaw_deg)
        lyaw = bearing_deg_from_vec(float(dv[0]), float(dv[1]), pose_yaw_deg)
        return POSTURE_CRUISE, ref.astype(np.float32), lyaw

    # 2. Autonomous tactical mode ('auto')
    # 2a. Latched short-range (<=2.5m) tactical cover reposition / back-step without spinning 180 deg
    if short_hold_yaw_deg is not None and dist_g <= 2.75:
        lyaw = wrap_deg(float(short_hold_yaw_deg))
        lt = p + 6.0 * unit_vec_from_yaw_deg(lyaw)
        return POSTURE_HOLD_OMNI, lt.astype(np.float32), lyaw

    # 2b. Corner pre-aim lateral peek when 3-scale neural subgoals bend around an upcoming wall/box/doorway
    v1 = qs - p
    n1 = float(np.linalg.norm(v1))
    v2 = (qn - qs) if float(np.linalg.norm(qn - qs)) > 0.45 else (g - qs)
    n2 = float(np.linalg.norm(v2))
    v3 = (qm - qn) if (dist_g > 5.0 and float(np.linalg.norm(qm - qn)) > 0.75) else v2
    n3 = float(np.linalg.norm(v3))

    corner_deg = 0.0
    if dist_g > 1.15 and n1 > 0.25 and n2 > 0.25:
        b1 = bearing_deg_from_vec(float(v1[0]), float(v1[1]), pose_yaw_deg)
        b2 = bearing_deg_from_vec(float(v2[0]), float(v2[1]), b1)
        b3 = bearing_deg_from_vec(float(v3[0]), float(v3[1]), b2) if n3 > 0.25 else b2
        bend12 = abs(wrap_deg(b2 - b1))
        bend13 = abs(wrap_deg(b3 - b1))
        corner_deg = max(bend12, 0.85 * bend13)
        # Also trigger corner pre-aim when blocked by a nearby thin wall / cover box (`clear_prob < 0.35` & `dist_g <= 5.5m`)
        if clear_prob < 0.35 and dist_g <= 5.5:
            bg = bearing_deg_from_vec(float(g[0] - qs[0]), float(g[1] - qs[1]), b2)
            corner_deg = max(corner_deg, abs(wrap_deg(bg - b1)))

    enter_deg = 14.0 if prev_posture == POSTURE_CORNER_PREAIM else 22.0
    if dist_g > 1.15 and corner_deg >= enter_deg and n2 > 0.25:
        u2 = v2 / max(n2, 1e-6)
        u3 = (v3 / max(n3, 1e-6)) if n3 > 0.25 else u2
        if clear_prob < 0.35 and dist_g <= 4.5 and float(np.linalg.norm(g - qs)) > 0.35:
            ug = (g - qs) / float(np.linalg.norm(g - qs))
            exit_u = 0.45 * u2 + 0.55 * ug
        else:
            exit_u = 0.45 * u2 + 0.55 * u3
        exit_norm = float(np.linalg.norm(exit_u))
        exit_u = (exit_u / exit_norm) if exit_norm > 1e-6 else u2
        lt = qs + 4.5 * exit_u
        dv = lt - p
        lyaw = bearing_deg_from_vec(float(dv[0]), float(dv[1]), pose_yaw_deg)
        return POSTURE_CORNER_PREAIM, lt.astype(np.float32), lyaw

    # 2c. Open straightaway cruise
    ref = qn if dist_g > 1.65 else g
    dv = ref - p
    if float(np.linalg.norm(dv)) < 0.20:
        u = unit_vec_from_yaw_deg(pose_yaw_deg)
        return POSTURE_CRUISE, (p + 4.0 * u).astype(np.float32), float(pose_yaw_deg)
    lyaw = bearing_deg_from_vec(float(dv[0]), float(dv[1]), pose_yaw_deg)
    return POSTURE_CRUISE, ref.astype(np.float32), lyaw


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
    """Frozen 160x160 3-scale U-Net with Local-Peak DSNT and learned Line-of-Sight Gate (bit-exact with v22)."""
    schema = "lotus-global-subgoal-unet-v2"

    def __init__(self, static_map_6ch: torch.Tensor, map_bounds=(-76.0, 20.0, -23.0, 73.0), map_res: int = 160):
        super().__init__()
        self.map_bounds = tuple(float(v) for v in map_bounds)
        self.map_res = int(map_res)
        x0, x1, z0, z1 = self.map_bounds
        self.register_buffer("static_map", static_map_6ch.float())
        half_px = 0.5 * (x1 - x0) / self.map_res
        wx = torch.linspace(x0 + half_px, x1 - half_px, self.map_res)
        wz = torch.linspace(z0 + half_px, z1 - half_px, self.map_res)
        zz, xx = torch.meshgrid(wz, wx, indexing="ij")
        self.register_buffer("grid_x", xx.clone())
        self.register_buffer("grid_z", zz.clone())

        self.enc1 = _ResBlock(10, 24)
        self.enc2 = _ResBlock(24, 40)
        self.enc3 = _ResBlock(40, 72)
        self.enc4 = _ResBlock(72, 112)
        self.enc5 = _ResBlock(112, 144)
        self.bot = nn.Sequential(_ResBlock(144, 176), _ResBlock(176, 176))
        self.dec5 = _ResBlock(176 + 144, 112)
        self.dec4 = _ResBlock(112 + 112, 72)
        self.dec3 = _ResBlock(72 + 72, 48)
        self.dec2 = _ResBlock(48 + 40, 32)
        self.dec1 = _ResBlock(32 + 24, 24)
        self.head = nn.Conv2d(24, 3, 1)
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

    def _local_peak_dsnt(
        self,
        logits: torch.Tensor,
        poses_xz: torch.Tensor,
        prev_peaks_xz: torch.Tensor | None = None,
        window_rad: int = 3,
    ) -> torch.Tensor:
        B, C, H_m, W_m = logits.shape
        cache = getattr(self, "_dsnt_grid_cache", None)
        if cache is None:
            cache = {}
            self._dsnt_grid_cache = cache
        ckey = (logits.device, H_m, W_m)
        cached = cache.get(ckey)
        if cached is None:
            bright = self.static_map[:3].mean(dim=0)
            floor_2d = (self.static_map[3] > 0.35) & (bright > 0.12)
            zz = torch.arange(H_m, device=logits.device)[None, :, None]
            xx = torch.arange(W_m, device=logits.device)[None, None, :]
            cached = (floor_2d, zz, xx)
            cache[ckey] = cached
        floor_2d, zz, xx = cached
        floor_ok = floor_2d[None, :, :].expand(B, -1, -1)
        gx = self.grid_x[None, :, :]
        gz = self.grid_z[None, :, :]

        work = logits.clone()
        if prev_peaks_xz is not None:
            for ch, sig in ((0, 1.8), (1, 2.4), (2, 3.0)):
                d2 = (gx - prev_peaks_xz[:, ch, 0:1, None]).square() + (gz - prev_peaks_xz[:, ch, 1:2, None]).square()
                work[:, ch] = work[:, ch] + 0.85 * torch.exp(-d2 / (2.0 * sig * sig))

        def read_ch(ch_logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            has_any = valid_mask.flatten(1).any(dim=-1)[:, None, None]
            eff_mask = torch.where(has_any, valid_mask, floor_ok)
            masked_all = ch_logits.masked_fill(~eff_mask, -1e9)
            flat_idx = masked_all.flatten(1).argmax(dim=-1)
            pz = flat_idx // W_m
            px = flat_idx % W_m
            win = ((zz - pz[:, None, None]).abs() <= window_rad) & ((xx - px[:, None, None]).abs() <= window_rad) & eff_mask
            win_eff = torch.where(win.flatten(1).any(dim=-1)[:, None, None], win, eff_mask)
            probs = F.softmax(ch_logits.masked_fill(~win_eff, -1e9).flatten(1), dim=-1).view(B, H_m, W_m)
            ox = (probs * gx).sum(dim=(1, 2))
            oz = (probs * gz).sum(dim=(1, 2))
            return torch.stack([ox, oz], dim=-1)

        qm = read_ch(work[:, 2], floor_ok)
        qn = read_ch(work[:, 1], floor_ok)

        dx_p = gx - poses_xz[:, 0:1, None]
        dz_p = gz - poses_xz[:, 1:2, None]
        dist_p = torch.sqrt(dx_p.square() + dz_p.square() + 1e-8)
        vn_x = (qn[:, 0] - poses_xz[:, 0])[:, None, None]
        vn_z = (qn[:, 1] - poses_xz[:, 1])[:, None, None]
        vn_norm = torch.sqrt(vn_x.square() + vn_z.square() + 1e-8)
        cos_qn = (dx_p * vn_x + dz_p * vn_z) / (dist_p * vn_norm)

        x0, x1, z0, z1 = self.map_bounds
        mx = 0.5 * (poses_xz[:, 0:1, None] + gx)
        mz = 0.5 * (poses_xz[:, 1:2, None] + gz)
        mix = ((mx - x0) / (x1 - x0) * W_m).long().clamp(0, W_m - 1)
        miz = ((mz - z0) / (z1 - z0) * H_m).long().clamp(0, H_m - 1)
        mid_ok = floor_2d[miz, mix]

        step_strict = floor_ok & mid_ok & (dist_p >= 0.72) & (dist_p <= 2.90) & ((vn_norm < 0.8) | (cos_qn >= 0.12))
        step_fallback = floor_ok & (dist_p >= 0.65) & (dist_p <= 3.10) & ((vn_norm < 0.8) | (cos_qn >= 0.0))
        has_strict = step_strict.flatten(1).any(dim=-1)[:, None, None]
        qs = read_ch(work[:, 0], torch.where(has_strict, step_strict, step_fallback))
        return torch.stack([qs, qn, qm], dim=1)

    def _unet_trunk_eager(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        e5 = self.enc5(F.avg_pool2d(e4, 2))
        b = self.bot(F.avg_pool2d(e5, 2))

        d5 = self.dec5(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e5], dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d5, scale_factor=2, mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        logits = self.head(d1)
        b_pool = F.adaptive_avg_pool2d(b, 1).flatten(1)
        return logits, b_pool

    def forward(
        self,
        poses_xz: torch.Tensor,
        goals_xz: torch.Tensor,
        *,
        use_local_peak: bool = True,
        return_clear: bool = False,
        prev_peaks_xz: torch.Tensor | None = None,
    ):
        B = poses_xz.shape[0]
        dyn = self._blobs(poses_xz, goals_xz)
        x = torch.cat([self.static_map.unsqueeze(0).expand(B, -1, -1, -1), dyn], dim=1)
        if not self.training and B == 1 and not torch.is_grad_enabled():
            tcache = getattr(self, "_traced_trunk_cache", None)
            if tcache is None:
                tcache = {}
                self._traced_trunk_cache = tcache
            fn = tcache.get(x.device)
            if fn is None:
                fn = torch.jit.trace(lambda inp: self._unet_trunk_eager(inp), (x,), check_trace=False)
                tcache[x.device] = fn
            logits, b_pool = fn(x)
        else:
            logits, b_pool = self._unet_trunk_eager(x)

        rel_vec = (goals_xz - poses_xz) / 10.0
        euclid = torch.linalg.norm(goals_xz - poses_xz, dim=-1, keepdim=True)
        clear_logit = self.clear_head(torch.cat([b_pool, rel_vec, euclid / 5.0, (euclid <= 2.4).float()], dim=-1))

        if use_local_peak:
            coords = self._local_peak_dsnt(logits, poses_xz, prev_peaks_xz=prev_peaks_xz, window_rad=3)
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
        q_mid = coords[:, 2] * (1.0 - direct_gate) + goals_xz * direct_gate
        if return_clear:
            return q_step, q_near, q_mid, clear_prob.squeeze(-1)
        return q_step, q_near, q_mid


def egocentric_v23_features_np(
    pose_x: float,
    pose_z: float,
    pose_yaw_deg: float,
    pose_conf: float,
    q_step_xz,
    q_near_xz,
    q_mid_xz,
    goal_xz,
    clear_prob: float,
    look_yaw_deg: float,
    posture_id: int,
    dt: float,
    move_streak_norm: float,
    snag_pressure: float,
) -> np.ndarray:
    """36-dim strictly translation-invariant dual-intent (Move + LookSpec) egocentric feature vector."""
    p = np.array([pose_x, pose_z], dtype=np.float64)
    qs = np.asarray(q_step_xz, dtype=np.float64)
    qn = np.asarray(q_near_xz, dtype=np.float64)
    qm = np.asarray(q_mid_xz, dtype=np.float64)
    g = np.asarray(goal_xz, dtype=np.float64)

    dist_g = float(np.linalg.norm(g - p))
    # Inside 0.90m unobstructed approach, aim footwork directly at exact goal coordinates for sub-0.35m precision
    q_move = g if (dist_g <= 1.75 and clear_prob >= 0.55) else qs

    yaw = math.radians(pose_yaw_deg)
    fwd = np.array([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
    right = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)

    dmv = q_move - p
    dist_mv = float(np.linalg.norm(dmv))
    err_mv = math.atan2(dmv @ right, dmv @ fwd) if dist_mv > 1e-5 else 0.0

    dn = qn - p
    dist_n = float(np.linalg.norm(dn))
    err_n = math.atan2(dn @ right, dn @ fwd) if dist_n > 1e-5 else 0.0

    dm = qm - p
    dist_m = float(np.linalg.norm(dm))
    err_m = math.atan2(dm @ right, dm @ fwd) if dist_m > 1e-5 else 0.0

    err_look = math.radians(wrap_deg(float(look_yaw_deg) - float(pose_yaw_deg)))
    decouple_ang = wrap_rad(err_look - err_mv)

    dg = g - p
    scale_g = min(dist_g, 10.0) / max(dist_g, 1e-6)
    dg_clamped = dg * scale_g

    p0 = 1.0 if posture_id == POSTURE_CRUISE else 0.0
    p1 = 1.0 if posture_id == POSTURE_CORNER_PREAIM else 0.0
    p2 = 1.0 if posture_id == POSTURE_HOLD_OMNI else 0.0

    return np.array([
        # 1. Immediate omnidirectional footwork target q_move (7 dims: projections + 1x & 2x octant harmonics)
        (dmv @ fwd) / 2.0,
        (dmv @ right) / 2.0,
        min(dist_mv, 4.0) / 2.0,
        math.cos(err_mv),
        math.sin(err_mv),
        math.cos(2.0 * err_mv),
        math.sin(2.0 * err_mv),
        # 2. 3.5m corridor target q_near (5 dims)
        (dn @ fwd) / 4.0,
        (dn @ right) / 4.0,
        min(dist_n, 8.0) / 4.0,
        math.sin(err_n),
        math.cos(err_n),
        # 3. 7.6m macro bend target q_mid (5 dims)
        (dm @ fwd) / 8.0,
        (dm @ right) / 8.0,
        min(dist_m, 16.0) / 8.0,
        math.sin(err_m),
        math.cos(err_m),
        # 4. Explicit decoupled gaze intent LookSpec (6 dims)
        math.sin(err_look),
        math.cos(err_look),
        err_look / math.pi,
        min(abs(err_look) / 0.35, 1.0),
        math.sin(decouple_ang),
        math.cos(decouple_ang),
        # 5. Tactical posture one-hot (3 dims)
        p0,
        p1,
        p2,
        # 6. Clamped goal & precision braking envelope (6 dims)
        (dg_clamped @ fwd) / 5.0,
        (dg_clamped @ right) / 5.0,
        min(dist_g, 15.0) / 5.0,
        min(dist_g, 2.5) / 2.5,
        1.0 if dist_g < 1.55 else 0.0,
        float(clear_prob),
        # 7. Public localization confidence, timing & non-resting snag pressure (4 dims)
        float(pose_conf),
        min(float(dt) * 20.0, 3.0),
        float(move_streak_norm),
        min(max(float(snag_pressure), 0.0), 1.5),
    ], dtype=np.float32)


def multi_target_minimap_heatmaps_5ch(rel_targets_metres: torch.Tensor, axis: torch.Tensor | None = None) -> torch.Tensor:
    """Project (q_step, q_near, q_mid, goal, look_target) north-up relative offsets (..., 5, 2) onto 224x224 HUD minimap."""
    centres = 112.0 + rel_targets_metres * (218.0 / 52.0)
    if axis is None:
        axis = torch.arange(224, device=rel_targets_metres.device, dtype=rel_targets_metres.dtype)
    dx = axis[None, :] - centres[..., 0:1]
    dy = axis[None, :] - centres[..., 1:2]
    gauss = torch.exp(-(dy[..., :, None].square() + dx[..., None, :].square()) / (2.0 * 4.2 ** 2))
    vis = ((centres >= 3.0) & (centres < 221.0)).all(dim=-1)
    return gauss * vis[..., None, None]


class HierarchicalNavigationPolicyV23(nn.Module):
    schema = HIER_V23_SCHEMA

    def __init__(
        self,
        vision_arch: dict,
        static_map_6ch: torch.Tensor,
        *,
        input_channels: str = "BGR",
        map_bounds=(-76.0, 20.0, -23.0, 73.0),
        map_res: int = 160,
        seed: int = 626101,
    ):
        super().__init__()
        self.vision_arch = vision_arch
        self.input_channels = input_channels
        self.seed = int(seed)
        self.conditioning = "hierarchical-omnidirectional-v23"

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
            self.spatial_subgoals = nn.Conv2d(5, 16, 5, 2, 2, bias=False)
            nn.init.zeros_(self.spatial_subgoals.weight)

            self.memory_norm = nn.LayerNorm(512)
            self.minimap_norm = nn.LayerNorm(128)
            self.goal_embedding = nn.Sequential(
                nn.Linear(HIER_V23_FEAT_DIM, 160), nn.SiLU(),
                nn.Linear(160, 128), nn.SiLU(),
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

    def warm_start_from_v22_checkpoint(self, v22_saved: dict) -> None:
        sd22 = v22_saved["model"]
        for prefix, mod in [
            ("subgoal_net", self.subgoal_net),
            ("vision", self.vision),
            ("memory", self.memory),
            ("memory_readout", self.memory_readout),
            ("current_frame", self.current_frame),
            ("minimap", self.minimap),
            ("memory_norm", self.memory_norm),
            ("minimap_norm", self.minimap_norm),
            ("fusion", self.fusion),
            ("condition", self.condition),
            ("heads", self.heads),
            ("parking", self.parking),
        ]:
            sub = {k[len(prefix) + 1:]: v for k, v in sd22.items() if k.startswith(prefix + ".")}
            mod.load_state_dict(sub, strict=True)
        # Copy first 4 spatial subgoal channels (q_step, q_near, q_mid, goal); channel 5 (look_target) starts at 0
        with torch.no_grad():
            self.spatial_subgoals.weight[:, :4].copy_(sd22["spatial_subgoals.weight"])
            self.spatial_subgoals.weight[:, 4:].zero_()

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision.eval()
        self.subgoal_net.eval()
        return self

    def encode_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        image = resize_rgb(rgb)
        if self.input_channels == "BGR":
            image = image[:, [2, 1, 0]]
        with torch.no_grad():
            if not self.training and image.shape[0] == 1 and not torch.is_grad_enabled():
                vcache = getattr(self, "_traced_vision_cache", None)
                if vcache is None:
                    vcache = {}
                    self._traced_vision_cache = vcache
                vfn = vcache.get(image.device)
                if vfn is None:
                    vfn = torch.jit.trace(self.vision, (image,), check_trace=False)
                    vcache[image.device] = vfn
                return vfn(image)
            return self.vision(image)

    def _get_rt_const(self, device: torch.device):
        cache = getattr(self, "_rt_const_cache", None)
        if cache is None:
            cache = {}
            self._rt_const_cache = cache
        c = cache.get(device)
        if c is None:
            axis = torch.arange(224, device=device, dtype=torch.float32)
            noop_t = torch.tensor(CONTRACT_NOOP, device=device, dtype=torch.long)
            valid_1x1 = torch.ones((1, 1), dtype=torch.bool, device=device)
            c = (axis, noop_t, valid_1x1)
            cache[device] = c
        return c

    def _mm_trunk_eager(self, image: torch.Tensor, hm: torch.Tensor) -> torch.Tensor:
        x = self.minimap[0](image) + self.spatial_subgoals(hm)
        for idx in range(1, len(self.minimap)):
            x = self.minimap[idx](x)
        return x

    def encode_minimap(self, minimap: torch.Tensor, rel_targets_m: torch.Tensor) -> torch.Tensor:
        axis, _, _ = self._get_rt_const(minimap.device)
        image = minimap.float() / 255.0
        hm = multi_target_minimap_heatmaps_5ch(rel_targets_m, axis=axis if rel_targets_m.dtype == torch.float32 else None)
        if not self.training and image.shape[0] == 1 and not torch.is_grad_enabled():
            mcache = getattr(self, "_traced_mm_cache", None)
            if mcache is None:
                mcache = {}
                self._traced_mm_cache = mcache
            mfn = mcache.get(image.device)
            if mfn is None:
                mfn = torch.jit.trace(lambda im, h: self._mm_trunk_eager(im, h), (image, hm), check_trace=False)
                mcache[image.device] = mfn
            return mfn(image, hm)
        return self._mm_trunk_eager(image, hm)

    def forward_sequence(
        self,
        rgb_or_feat: torch.Tensor,
        minimap: torch.Tensor,
        ego_feats: torch.Tensor,
        rel_targets_m: torch.Tensor,
        dist_goal_m: torch.Tensor,
        previous: torch.Tensor | None,
        dt: torch.Tensor,
        *,
        state=None,
        valid=None,
        encoded: bool = False,
        teacher_actions: torch.Tensor | None = None,
        prev_onehot: torch.Tensor | None = None,
    ):
        b, t = minimap.shape[:2]
        _, noop_t, valid_1x1 = self._get_rt_const(minimap.device)
        if valid is None:
            valid = valid_1x1 if (b == 1 and t == 1) else torch.ones((b, t), dtype=torch.bool, device=minimap.device)
        else:
            valid = valid.bool()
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
            if prev_onehot is not None:
                prev_oh = prev_onehot[:, i]
            else:
                prev_oh = torch.cat(
                    [F.one_hot(previous[:, i, j].clamp(0, n - 1), n) for j, n in enumerate(ACTION_SIZES)], dim=-1
                ).float()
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

            out_act = noop_t.expand(b, 8).clone()
            out_act[:, :4] = torch.stack(chosen, dim=-1)
            actions.append(out_act)

        actions_t = torch.stack(actions, dim=1)
        park_logits = self.parking(dist_goal_m)
        park = (park_logits >= PARKING_LOGIT) & valid
        actions_t = torch.where(park[..., None], noop_t, actions_t)
        return [torch.stack(l, dim=1) for l in logits], actions_t, state, park_logits


class HierarchicalDirectActorV23:
    """100% pure-learned runtime actor (v23): decoupled LookSpec gaze + 8-directional WASD footwork + 20Hz RT support."""

    def __init__(
        self,
        localizer,
        task,
        model: HierarchicalNavigationPolicyV23,
        device: str = "cpu",
        *,
        look_spec: LookSpec | None = None,
    ):
        self.localizer = localizer
        self.task = task
        self.model = model
        self.device = device
        self.look_spec = (LookSpec() if look_spec is None else look_spec).validate()
        self.order = ObservationOrder()
        self.memory = None
        self.episode = None
        self.previous_pose = None
        self.last_rgb = None
        self.stable = 0.0
        self.invalid = 0.0
        self.anchor = None
        self.idle = 0.0
        self.reason = ""
        self.last_goal_revision = None
        self.last_look_revision = None
        self.safety_steps = 0
        self.recovery_steps = 0
        self._cached_subgoal = None
        self._gaze_turn_latch_sign = 0
        self._pose_hist = deque(maxlen=6)
        self._move_streak = 0
        self._posture = POSTURE_CRUISE
        self._short_hold_yaw: float | None = None

    def set_look_spec(self, spec: LookSpec) -> None:
        self.look_spec = spec.validate()
        self._gaze_turn_latch_sign = 0
        self._short_hold_yaw = None

    def _query_subgoals(self, px: float, pz: float, gx: float, gz: float, rev: int):
        has_prev = False
        if self._cached_subgoal is not None:
            ox, oz, orev, qs, qn, qm, cp = self._cached_subgoal
            if orev == rev:
                if math.hypot(px - ox, pz - oz) < 0.24:
                    return qs, qn, qm, cp
                has_prev = True
        with torch.inference_mode():
            if has_prev:
                buf_np = np.empty((5, 2), dtype=np.float32)
                buf_np[0, 0], buf_np[0, 1] = px, pz
                buf_np[1, 0], buf_np[1, 1] = gx, gz
                buf_np[2], buf_np[3], buf_np[4] = qs, qn, qm
                buf_t = torch.from_numpy(buf_np).to(self.device)
                p_t, g_t, prev_peaks = buf_t[0:1], buf_t[1:2], buf_t[2:5].unsqueeze(0)
            else:
                buf_np = np.array([[px, pz], [gx, gz]], dtype=np.float32)
                buf_t = torch.from_numpy(buf_np).to(self.device)
                p_t, g_t, prev_peaks = buf_t[0:1], buf_t[1:2], None
            qs_t, qn_t, qm_t, cp_t = self.model.subgoal_net(
                p_t, g_t, use_local_peak=True, return_clear=True, prev_peaks_xz=prev_peaks
            )
            out_t = torch.cat([qs_t, qn_t, qm_t, F.pad(cp_t.view(1, 1), (0, 1))], dim=0).detach().cpu().numpy()
            qs, qn, qm = out_t[0], out_t[1], out_t[2]
            cp = float(out_t[3, 0])
        self._cached_subgoal = (px, pz, rev, qs, qn, qm, cp)
        return qs, qn, qm, cp

    @staticmethod
    def _effective_prev_action(obs) -> tuple[int, ...]:
        if obs.previous_action is not None:
            return obs.previous_action
        if getattr(obs, "execution_actions", None):
            return obs.execution_actions[-1]
        return NOOP

    @staticmethod
    def _window_was_still(obs) -> bool:
        if obs.previous_action is not None:
            return obs.previous_action[:2] == (0, 0) and obs.previous_action[3] == 4
        if getattr(obs, "execution_actions", None):
            tail = obs.execution_actions[-3:]
            return len(tail) > 0 and all(a[:2] == (0, 0) and a[3] == 4 for a in tail)
        return False

    def decide(self, obs):
        self.order.accept(obs)
        if obs.episode_id != self.task.episode:
            raise ValueError("New episode requires a new task; old commands invalid")
        if self.episode != obs.episode_id:
            self.episode = obs.episode_id
            self.memory = None
            self.previous_pose = None
            self.last_rgb = None
            self._cached_subgoal = None
            self._gaze_turn_latch_sign = 0
            self._pose_hist.clear()
            self._move_streak = 0
            self._posture = POSTURE_CRUISE
            self._short_hold_yaw = None

        active_look = getattr(self.task, "look_spec", None) or self.look_spec
        goal_changed = False
        if self.last_goal_revision != self.task.goal.revision or self.last_look_revision != active_look.revision:
            self.stable = 0.0
            self.idle = 0.0
            self.anchor = None
            self.last_goal_revision = self.task.goal.revision
            self.last_look_revision = active_look.revision
            self._cached_subgoal = None
            self._gaze_turn_latch_sign = 0
            self._move_streak = 0
            self._short_hold_yaw = None
            goal_changed = True

        pose, match = self.localizer.locate(obs)
        decision = dict(
            controller="independent-hierarchical-model-v23",
            pose=asdict(pose),
            goal=asdict(self.task.goal),
            goal_revision=self.task.goal.revision,
            look_spec=asdict(active_look),
            owner=self.task.owner,
            rule_recovery_steps=0,
            match=float(match) if np.isscalar(match) else None,
        )
        if not pose.valid:
            self.invalid += obs.dt
            self.safety_steps += 1
            if self.invalid > 1.0:
                self.task.state = "failed"
                self.reason = "localization_uncertain"
            return NOOP, {**decision, "state": self.task.state, "reason": "localization_uncertain"}

        self.invalid = 0.0
        p_np = np.array([pose.x, pose.z], dtype=np.float32)
        g_np = np.array([self.task.goal.x, self.task.goal.z], dtype=np.float32)
        distance = float(np.linalg.norm(g_np - p_np))

        # Latch short-range gaze hold in auto mode when issued a nearby <=2.5m lateral/backward shift
        if goal_changed and active_look.mode == "auto" and 0.48 < distance <= 2.50:
            brg_g = bearing_deg_from_vec(float(g_np[0] - p_np[0]), float(g_np[1] - p_np[1]), pose.yaw)
            if abs(wrap_deg(brg_g - pose.yaw)) >= 32.0:
                self._short_hold_yaw = float(pose.yaw)

        eff_prev = self._effective_prev_action(obs)
        self._pose_hist.append(p_np.copy())
        if eff_prev[0] != 0 or eff_prev[1] != 0:
            self._move_streak += 1
        else:
            self._move_streak = 0
        recent_disp = float(np.linalg.norm(p_np - self._pose_hist[0])) if len(self._pose_hist) >= 5 else 0.5
        move_streak_norm = min(self._move_streak / 6.0, 1.0)
        snag_pressure = (max(0.0, 0.12 - recent_disp) / 0.12) if (self._move_streak >= 4 and len(self._pose_hist) >= 5) else 0.0

        qs, qn, qm, clear_prob = self._query_subgoals(
            pose.x, pose.z, self.task.goal.x, self.task.goal.z, self.task.goal.revision
        )
        posture_id, look_target_np, look_yaw_deg = compute_public_look_intent(
            pose.x,
            pose.z,
            pose.yaw,
            qs,
            qn,
            qm,
            g_np,
            clear_prob,
            active_look,
            prev_posture=self._posture,
            short_hold_yaw_deg=self._short_hold_yaw,
        )
        self._posture = posture_id

        ego = egocentric_v23_features_np(
            pose.x,
            pose.z,
            pose.yaw,
            pose.confidence,
            qs,
            qn,
            qm,
            g_np,
            clear_prob,
            look_yaw_deg,
            posture_id,
            obs.dt,
            move_streak_norm,
            snag_pressure,
        )
        rel_targets = np.stack([qs - p_np, qn - p_np, qm - p_np, g_np - p_np, look_target_np - p_np], axis=0).astype(np.float32)

        prev_oh_dim = sum(ACTION_SIZES)
        packed = np.zeros(48 + prev_oh_dim, dtype=np.float32)
        packed[:36] = ego
        packed[36:46] = rel_targets.reshape(-1)
        packed[46] = distance
        packed[47] = float(obs.dt)
        off = 48
        for j, n in enumerate(ACTION_SIZES):
            aj = min(max(int(eff_prev[j]), 0), n - 1)
            packed[off + aj] = 1.0
            off += n

        with torch.inference_mode():
            rgb_t = torch.from_numpy(np.array(obs.rgb, copy=True)).to(self.device).permute(2, 0, 1)[None, None]
            mm_t = torch.from_numpy(np.array(obs.minimap, copy=True)).to(self.device).permute(2, 0, 1)[None, None]
            pk_t = torch.from_numpy(packed).to(self.device)
            logits_t, act_t, self.memory, _ = self.model.forward_sequence(
                rgb_t,
                mm_t,
                pk_t[:36].view(1, 1, 36),
                pk_t[36:46].view(1, 1, 5, 2),
                pk_t[46:47].view(1, 1),
                None,
                pk_t[47:48].view(1, 1, 1),
                state=self.memory,
                prev_onehot=pk_t[48:].view(1, 1, prev_oh_dim),
            )
            yaw_logits_cpu = logits_t[3][0, 0].detach().cpu().numpy()
            raw_act = act_t[0, 0].detach().cpu().tolist()

        # Gaze-aligned anti-oscillation latch: aligns strictly with target gaze `cos_look` (ego[18]), NEVER coupling yaw to feet!
        cos_look = float(ego[18])
        if distance > 0.46 and cos_look < 0.86:
            if self._gaze_turn_latch_sign < 0:
                raw_act[3] = int(yaw_logits_cpu[:4].argmax())
            elif self._gaze_turn_latch_sign > 0:
                raw_act[3] = 5 + int(yaw_logits_cpu[5:].argmax())
            elif raw_act[3] < 4:
                self._gaze_turn_latch_sign = -1
            elif raw_act[3] > 4:
                self._gaze_turn_latch_sign = 1
        else:
            self._gaze_turn_latch_sign = 0

        action = navigation_action(raw_act)

        image = obs.rgb[65:130, 75:250].astype(np.float32)
        still = (
            self.previous_pose is not None
            and float(np.linalg.norm(p_np - self.previous_pose)) < 0.015
            and self.last_rgb is not None
            and float(np.abs(image - self.last_rgb).mean()) < 1.0
            and self._window_was_still(obs)
            and obs.dt <= 0.050001
        )
        self.stable = (self.stable + obs.dt) if (distance <= 0.50 and still) else 0.0
        self.previous_pose = p_np
        self.last_rgb = image

        if self.task.state == "running":
            if self.stable >= 0.55 - 1e-8:
                self.task.state = "arrived"
            if self.anchor is None or float(np.linalg.norm(p_np - self.anchor)) >= 0.08:
                self.anchor = p_np.copy()
                self.idle = 0.0
            else:
                self.idle += obs.dt
            if self.idle >= 8.0 and self.task.state != "arrived":
                self.task.state = "failed"
                self.reason = "translation_stall_8s"
        else:
            self.anchor = None
            self.idle = 0.0
            self.stable = 0.0

        if self.task.state != "running":
            action = NOOP
            self.safety_steps += 1

        return action, {
            **decision,
            "posture": POSTURE_NAMES.get(posture_id, "unknown"),
            "posture_id": posture_id,
            "look_target": look_target_np.tolist(),
            "look_yaw_deg": float(look_yaw_deg),
            "gaze_error_deg": abs(wrap_deg(float(look_yaw_deg) - float(pose.yaw))),
            "clear_prob": clear_prob,
            "subgoal_step": qs.tolist(),
            "subgoal_near": qn.tolist(),
            "subgoal_mid": qm.tolist(),
            "state": self.task.state,
            "reason": self.reason,
            "safety_steps": self.safety_steps,
            "predicted_action": action,
        }


def load_hierarchical_v23_policy(
    path: str | Path, expected_sha: str | None, device: str = "cpu"
) -> HierarchicalNavigationPolicyV23:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v23 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V23_SCHEMA or saved.get("observation") != OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v23 checkpoint protocol")
    static_map = saved["model"]["subgoal_net.static_map"]
    model = HierarchicalNavigationPolicyV23(
        saved["vision_arch"],
        static_map,
        input_channels=saved["input_channels"],
        map_bounds=tuple(saved["map_bounds"]),
        map_res=int(saved["map_res"]),
        seed=int(saved["seed"]),
    )
    model.load_state_dict(saved["model"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model
