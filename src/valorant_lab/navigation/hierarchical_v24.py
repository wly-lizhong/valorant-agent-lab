"""Stage N3 (v24): Pure-Visual Enemy Lock, Counter-Strafe Stop-Shoot & Seamless v23 Navigation Continuation.

Strict Zero-Privilege Contract (`tactical-combat-v1` / `navigation-public-v1`):
- Runtime actor consumes ONLY:
  1. `obs.rgb` (150x280x3 uint8 first-person image + standard player HUD)
  2. `obs.minimap` (224x224x3 uint8 north-up clean player minimap, `spotted=null`)
  3. `obs.previous_action` / `obs.execution_actions` (own executed 8D actions) and `obs.dt`
- NEVER consumes `ViewDiagnostics`, `ReplayEnemyStates`, `Kills`, privileged pose/speed/pitch, external A*, or rule recovery.
- 100% preserves frozen `HierarchicalNavigationPolicyV23` (`v23`, 160/160 regression) when clear, and seamlessly
  resumes navigation from the exact post-combat position and orientation after visual target elimination.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valorant_lab.navigation.observation import ACTION_SIZES, EXECUTION_VERSION, HUD, NOOP, ObservationOrder, PublicObservation, ROI, VERSION, pixels
try:
    from valorant_lab.navigation.hierarchical_v23 import (
        CONTRACT_NOOP,
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        OBS_VERSION,
        POSTURE_NAMES,
        TURN_BINS,
        compute_public_look_intent,
        discrete_yaw_bin_for_error,
        egocentric_v23_features_np,
        load_hierarchical_v23_policy,
        wrap_deg,
    )
except ImportError:
    from hierarchical_v23 import (
        CONTRACT_NOOP,
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        OBS_VERSION,
        POSTURE_NAMES,
        TURN_BINS,
        compute_public_look_intent,
        discrete_yaw_bin_for_error,
        egocentric_v23_features_np,
        load_hierarchical_v23_policy,
        wrap_deg,
    )

HIER_V24_SCHEMA = "navigation-tactical-lotus-v24"
PITCH_BINS = TURN_BINS  # (-12.0, -4.0, -1.0, -0.25, 0.0, 0.25, 1.0, 4.0, 12.0)
COMBAT_ACTION_SIZES = (3, 3, 3, 9, 9, 2, 2)  # (fwd, strafe, mode, yaw, pitch, fire, reload); jump=0
PROPRIO_DIM = 24


def tactical_combat_action_8d(values) -> tuple[int, ...]:
    """Validate full 8D combat-navigation action `(fwd, strafe, mode, yaw, pitch, jump, fire, reload)`."""
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in values):
        raise ValueError("Tactical 8D actions must be integer categories")
    act = tuple(int(v) for v in values)
    if len(act) != 8 or any(v < 0 or v >= lim for v, lim in zip(act, ACTION_SIZES)):
        raise ValueError(f"Out-of-range 8D tactical action: {act}")
    return act


@dataclass(frozen=True, slots=True)
class PublicCombatObservation:
    """Versioned Stage N3 8D public observation unlocking pitch, jump, fire, and reload (`tactical-combat-public-v1`)."""
    rgb: np.ndarray
    minimap: np.ndarray
    episode_id: str
    frame_id: int
    capture_time: float
    previous_action: tuple[int, ...] | None
    dt: float
    hud: str = HUD
    execution_actions: tuple[tuple[int, ...], ...] = ()
    execution_version: str | None = None

    def __post_init__(self):
        if (
            self.rgb.dtype != np.uint8
            or self.rgb.shape != (150, 280, 3)
            or self.minimap.dtype != np.uint8
            or self.minimap.shape != (224, 224, 3)
            or self.hud != HUD
            or not self.episode_id
            or self.frame_id < 0
            or not math.isfinite(self.capture_time)
            or not (0.0 < self.dt <= 0.5)
        ):
            raise ValueError("Invalid PublicCombatObservation image/timing fields")
        if self.previous_action is not None:
            tactical_combat_action_8d(self.previous_action)
        if self.execution_actions:
            if len(self.execution_actions) % 3 != 0:
                raise ValueError("execution_actions must cover 3-tick multiples")
            for a in self.execution_actions:
                tactical_combat_action_8d(a)
        if self.previous_action is None and not self.execution_actions:
            raise ValueError("Partial combat window requires per-tick execution_actions")

    def to_nav_v23_obs(self) -> PublicObservation:
        """Explicit versioned adapter projecting 8D combat history to 4D horizontal movement/yaw for frozen `v23` chassis."""
        def proj(a: tuple[int, ...]) -> tuple[int, ...]:
            return (int(a[0]), int(a[1]), int(a[2]), int(a[3]), 4, 0, 0, 0)

        p_nav = proj(self.previous_action) if self.previous_action is not None else None
        if self.execution_actions:
            e_nav = tuple(proj(a) for a in self.execution_actions)
            tail = e_nav[-3:]
            if p_nav is None and len(set(tail)) == 1:
                p_nav = tail[0]
            elif p_nav is not None and any(a != p_nav for a in tail):
                p_nav = None
            return PublicObservation(
                self.rgb, self.minimap, self.episode_id, self.frame_id, self.capture_time,
                p_nav, self.dt, self.hud, e_nav, EXECUTION_VERSION,
            )
        return PublicObservation(
            self.rgb, self.minimap, self.episode_id, self.frame_id, self.capture_time,
            p_nav if p_nav is not None else NOOP, self.dt, self.hud,
        )


def public_combat_from_response(response: dict, previous_action: tuple[int, ...] = NOOP, dt: float = 0.05) -> PublicCombatObservation:
    nav = response["nav"]
    if (
        nav["version"] != VERSION or nav["hud"] != HUD or tuple(nav["roi"]) != ROI
        or nav["width"] != 224 or nav["height"] != 224
        or response["width"] != 280 or response["height"] != 150
    ):
        raise ValueError("Observation/HUD version mismatch")
    return PublicCombatObservation(
        pixels(response["rgb"], 280, 150),
        pixels(nav["rgb"], 224, 224),
        str(nav["episode_id"]),
        int(nav["frame_id"]),
        float(nav["capture_time"]),
        tactical_combat_action_8d(previous_action),
        float(dt),
        nav["hud"],
    )


def lockstep_combat_execution(response: dict, previous_response: dict, requested: tuple[int, ...]) -> tuple[int, ...]:
    record = response.get("nav_execution", {})
    old = previous_response.get("nav_execution", {})
    begin, end = record.get("from_tick"), record.get("to_tick")
    events = record.get("ticks", [])
    if (
        record.get("schema") != "navigation-lockstep-execution-v1"
        or record.get("physics_hz") != 60
        or record.get("episode_id") != response["nav"]["episode_id"]
        or record.get("episode_id") != previous_response["nav"]["episode_id"]
        or type(begin) is not int or type(end) is not int or end - begin != 3
        or begin != old.get("to_tick")
        or [e["tick"] for e in events] != list(range(begin, end))
    ):
        raise ValueError("Missing/reordered/cross-reset combat execution window")
    actual = [tactical_combat_action_8d(e["action"]) for e in events]
    req = tactical_combat_action_8d(requested)
    # Note: reload bit (idx 7) is only latched on tick 0 if C# clears reload trigger, or held across all 3 ticks in AgentLastTickAction
    if actual[0] != req:
        raise ValueError(f"Planned combat action {req} differs from actual tick 0 execution {actual[0]}")
    return actual[0]


def public_combat_from_realtime(frame: dict, previous: dict | None = None) -> PublicCombatObservation:
    from valorant_lab.navigation.realtime import factual_actions
    from valorant_lab.sequence.realtime_client import observed_execution_windows
    nav = frame["nav"]
    if (
        nav["version"] != VERSION or nav["hud"] != HUD or tuple(nav["roi"]) != ROI
        or nav["width"] != 224 or nav["height"] != 224 or nav["episode_id"] != frame["episode"]
        or nav["frame_id"] != frame["observation"] or nav["capture_time"] != frame["capture_wall"]
    ):
        raise ValueError("RGB/minimap are not one identified realtime render")
    windows = 1 if previous is None else observed_execution_windows(previous, frame)
    action, actions = factual_actions(frame)
    return PublicCombatObservation(
        frame["rgb_array"],
        pixels(nav["rgb"], 224, 224),
        frame["episode"],
        frame["epoch"] * 1_000_000 + frame["observation"],
        frame["capture_wall"],
        action,
        0.05 * windows,
        HUD,
        actions,
        EXECUTION_VERSION,
    )


class ProprioCombatTracker:
    """100% public proprioceptive kinematics & weapon rhythm estimator driven solely by own executed actions + HUD pixels."""

    RUN_MAX = 5.40
    WALK_MAX = 5.40 * 0.55
    CROUCH_MAX = 5.40 * 0.45
    ACCURATE_MAX = 5.40 * 0.275  # 1.485 m/s
    ACCEL = 18.0
    BRAKE_HIGH = 38.0
    BRAKE_LOW = 24.0
    COUNTER_BONUS = 1.06

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.vel_body = np.zeros(2, dtype=np.float32)  # [right_vx, fwd_vz] in body frame (m/s)
        self.pitch_deg = 0.0
        self.recoil_heat = 0.0
        self.burst_shots = 0
        self.steps_since_fire = 50
        self.shots_since_reload = 0
        self.reload_timer = 0.0
        self.stop_streak = 0

    def step_action(self, act8: tuple[int, ...], dt: float = 0.05, sub_ticks: tuple[tuple[int, ...], ...] = ()) -> None:
        if len(sub_ticks) > 0:
            ticks = sub_ticks
        else:
            tk_hold = (act8[0], act8[1], act8[2], act8[3], act8[4], act8[5], act8[6], 0)
            ticks = (act8, tk_hold, tk_hold)
        sub_dt = max(float(dt) / max(1, len(ticks)), 1.0 / 120.0)

        for idx, tk in enumerate(ticks):
            dyaw = float(TURN_BINS[tk[3]]) / 3.0
            dpitch = float(PITCH_BINS[tk[4]]) / 3.0
            self.pitch_deg = float(np.clip(self.pitch_deg + dpitch, -89.0, 89.0))

            # Rotate body-frame horizontal velocity when camera yaws
            if abs(dyaw) > 1e-5:
                rad = math.radians(dyaw)
                c, s = math.cos(rad), math.sin(rad)
                vx, vz = float(self.vel_body[0]), float(self.vel_body[1])
                self.vel_body[0] = vx * c - vz * s
                self.vel_body[1] = vx * s + vz * c

            wx = (1.0 if tk[1] == 2 else 0.0) - (1.0 if tk[1] == 1 else 0.0)
            wz = (1.0 if tk[0] == 1 else 0.0) - (1.0 if tk[0] == 2 else 0.0)
            wnorm = math.hypot(wx, wz)
            wants = wnorm > 1e-3
            if wants:
                wx /= wnorm
                wz /= wnorm

            vmax = self.CROUCH_MAX if tk[2] == 2 else (self.WALK_MAX if tk[2] == 1 else self.RUN_MAX)
            spd = float(np.linalg.norm(self.vel_body))
            brake = self.BRAKE_HIGH if spd > self.RUN_MAX * 0.25 else self.BRAKE_LOW

            if not wants:
                if spd > 1e-5:
                    new_spd = max(0.0, spd - brake * sub_dt)
                    self.vel_body *= new_spd / spd
                else:
                    self.vel_body[:] = 0.0
            else:
                wish = np.array([wx, wz], dtype=np.float32)
                along = float(np.dot(self.vel_body, wish))
                lat_vec = self.vel_body - wish * along
                lat = float(np.linalg.norm(lat_vec))
                if lat > 1e-5:
                    lat_vec *= max(0.0, lat - brake * sub_dt) / lat
                else:
                    lat_vec[:] = 0.0
                if along < 0.0:
                    along = min(0.0, along + brake * self.COUNTER_BONUS * sub_dt)
                else:
                    if along > vmax:
                        along = max(vmax, along - brake * sub_dt)
                    else:
                        along = min(vmax, along + self.ACCEL * sub_dt)
                self.vel_body = wish * along + lat_vec

            if tk[7] == 1 and idx == 0 and self.reload_timer <= 0.0 and self.shots_since_reload > 0:
                self.reload_timer = 2.50

            if self.reload_timer > 0.0:
                self.reload_timer = max(0.0, self.reload_timer - sub_dt)
                if self.reload_timer == 0.0:
                    self.shots_since_reload = 0

        if act8[0] == 0 and act8[1] == 0:
            self.stop_streak = min(self.stop_streak + 1, 20)
        else:
            self.stop_streak = 0

        if act8[6] == 1 and self.reload_timer <= 0.0 and self.shots_since_reload < 25:
            # Vandal fires ~1 bullet every 2 steps (9.75 rps @ 20Hz)
            fired_now = 1 if (self.burst_shots == 0 or self.steps_since_fire >= 2) else 0
            self.burst_shots = min(self.burst_shots + 1, 15)
            self.steps_since_fire = 0
            self.shots_since_reload = min(25, self.shots_since_reload + fired_now)
            self.recoil_heat = min(6.0, self.recoil_heat + 0.55)
        else:
            self.burst_shots = 0
            self.steps_since_fire = min(self.steps_since_fire + 1, 50)
            root = max(0.0, math.sqrt(max(0.0, self.recoil_heat)) - float(dt) / 0.37)
            self.recoil_heat = root * root

    def RecommendedCounterStrafe(self) -> tuple[int, int]:
        """Pure proprioceptive counter-strafe key suggestion to brake body velocity below AccurateMax."""
        vx, vz = float(self.vel_body[0]), float(self.vel_body[1])
        spd = math.hypot(vx, vz)
        if spd <= self.ACCURATE_MAX * 0.92:
            return 0, 0
        fwd_cmd = 2 if vz > 1.15 else (1 if vz < -1.15 else 0)
        stf_cmd = 1 if vx > 1.15 else (2 if vx < -1.15 else 0)
        return fwd_cmd, stf_cmd

    def features(self, last_act8: tuple[int, ...], rgb_u8: np.ndarray) -> np.ndarray:
        vx, vz = float(self.vel_body[0]), float(self.vel_body[1])
        spd = math.hypot(vx, vz)
        is_acc = 1.0 if spd <= self.ACCURATE_MAX else 0.0
        cf, cs = self.RecommendedCounterStrafe()

        # Public visual HUD brightness check on bottom-right ammo/reloading text strip [136:149, 175:276]
        hud_ammo_patch = rgb_u8[136:149, 175:230].astype(np.float32) / 255.0
        hud_reload_bright = float((hud_ammo_patch > 0.78).mean())  # "RELOADING" shifts white text left into [175:230]
        hud_hp_red = float((rgb_u8[136:149, 5:65, 0].astype(np.float32) - rgb_u8[136:149, 5:65, 1].astype(np.float32)).clip(0, 255).mean() / 255.0)

        return np.array([
            vx / self.RUN_MAX,
            vz / self.RUN_MAX,
            min(spd / self.RUN_MAX, 1.5),
            is_acc,
            float(self.stop_streak) / 10.0,
            self.pitch_deg / 45.0,
            min(self.recoil_heat / 4.0, 1.5),
            min(self.burst_shots / 6.0, 1.5),
            min(self.steps_since_fire / 10.0, 1.5),
            max(0.0, 25.0 - self.shots_since_reload) / 25.0,
            1.0 if self.reload_timer > 0.0 else 0.0,
            1.0 if cf == 1 else (-1.0 if cf == 2 else 0.0),
            1.0 if cs == 2 else (-1.0 if cs == 1 else 0.0),
            1.0 if last_act8[0] == 1 else (-1.0 if last_act8[0] == 2 else 0.0),
            1.0 if last_act8[1] == 2 else (-1.0 if last_act8[1] == 1 else 0.0),
            float(last_act8[2]) / 2.0,
            float(TURN_BINS[last_act8[3]]) / 12.0,
            float(PITCH_BINS[last_act8[4]]) / 12.0,
            float(last_act8[6]),
            float(last_act8[7]),
            hud_reload_bright * 10.0,
            hud_hp_red * 10.0,
            1.0 if (is_acc > 0.5 and self.recoil_heat < 1.35) else 0.0,
            1.0,
        ], dtype=np.float32)


def build_combat_visual_inputs_torch(rgb_curr_u8: torch.Tensor, rgb_prev_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (full_7ch_150x280, foveal_7ch_64x64) strictly from public uint8 RGB frames `(N, 3, 150, 280)`."""
    curr = rgb_curr_u8.float() / 255.0
    prev = rgb_prev_u8.float() / 255.0
    diff = curr - prev
    # Enemy outline chromatic contrast (VALORANT enemy highlight rim is high R - G/B)
    rim = (curr[:, 0:1] - 0.52 * curr[:, 1:2] - 0.38 * curr[:, 2:3]).clamp(0.0, 1.0)
    full7 = torch.cat([curr, diff, rim], dim=1)  # (N, 7, 150, 280)

    # Extract 1:1 native-pixel foveal 64x64 crop around crosshair center (cy=75, cx=140) BEFORE HUD mask
    fov7 = full7[:, :, 43:107, 108:172].clone()
    # Mask tiny 3x3 crosshair center dot in rim channel so static crosshair never biases rim
    fov7[:, 6:7, 30:34, 30:34] = 0.0

    # Mask non-3D HUD overlays on full-frame detector: top-left minimap [0:68, 0:72] & bottom HUD bar [135:150, :]
    full7 = full7.clone()
    full7[:, :, :68, :72] = 0.0
    full7[:, :, 135:, :] = 0.0
    full7[:, 6:7, 73:77, 138:142] = 0.0
    return full7, fov7


class _ConvResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.proj = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False)
        )
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.proj(x) + self.net(x))


class VisualCombatControllerNet(nn.Module):
    """Dual-scale (150x280 FPN + 64x64 1:1 Foveal) pure-visual enemy detector, sub-degree aim & counter-strafe head."""

    def __init__(self, proprio_dim: int = PROPRIO_DIM):
        super().__init__()
        # Stride-2 grid coordinates [-1, 1] for 75x140 target DSNT heatmap
        gy = torch.linspace(-1.0 + 1.0 / 75.0, 1.0 - 1.0 / 75.0, 75)
        gx = torch.linspace(-1.0 + 1.0 / 140.0, 1.0 - 1.0 / 140.0, 140)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("hm_x", xx.clone())
        self.register_buffer("hm_y", yy.clone())

        # Full-frame 150x280 encoder -> 75x140 -> 38x70 -> 19x35
        self.s1 = _ConvResBlock(7, 24, stride=2)   # 75x140
        self.s1b = _ConvResBlock(24, 24, stride=1)
        self.s2 = _ConvResBlock(24, 48, stride=2)  # 38x70
        self.s2b = _ConvResBlock(48, 48, stride=1)
        self.s3 = _ConvResBlock(48, 64, stride=2)  # 19x35
        self.s3b = _ConvResBlock(64, 64, stride=1)

        # Top-down FPN back to 75x140 (2px resolution!)
        self.up2 = _ConvResBlock(64 + 48, 48)
        self.up1 = _ConvResBlock(48 + 24, 32)
        self.heatmap_head = nn.Conv2d(32, 1, 1)

        # 1:1 Native Foveal 64x64 crosshair stream
        self.fov_net = nn.Sequential(
            _ConvResBlock(7, 24, stride=2),   # 32x32
            _ConvResBlock(24, 40, stride=2),  # 16x16
            _ConvResBlock(40, 64, stride=2),  # 8x8
            _ConvResBlock(64, 64, stride=2),  # 4x4
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
        )

        # Fusion + temporal GRU memory (tracks jiggling targets & distinguishes live crouch vs death collapse!)
        fusion_in = 64 + 64 + 32 + 128 + 4 + proprio_dim
        self.pre_gru = nn.Sequential(
            nn.Linear(fusion_in, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
        )
        self.gru = nn.GRUCell(192, 160)
        self.post_norm = nn.LayerNorm(160)

        # Multi-task visual combat perception heads
        self.presence_head = nn.Sequential(nn.Linear(160, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.on_target_head = nn.Sequential(nn.Linear(160 + 128, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.aim_deg_head = nn.Sequential(nn.Linear(160 + 128 + 2, 96), nn.SiLU(inplace=True), nn.Linear(96, 2))

        # Autoregressive / conditioned combat control heads: (fwd[3], strafe[3], mode[3], yaw[9], pitch[9], fire[2], reload[2])
        ctrl_in = 160 + 128 + 6 + proprio_dim
        self.ctrl_trunk = nn.Sequential(
            nn.Linear(ctrl_in, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
        )
        self.head_fwd = nn.Linear(192, 3)
        self.head_strafe = nn.Linear(192 + 3, 3)
        self.head_mode = nn.Linear(192 + 6, 3)
        self.head_yaw = nn.Linear(192 + 9, 9)
        self.head_pitch = nn.Linear(192 + 18, 9)
        self.head_fire = nn.Linear(192 + 27, 2)
        self.head_reload = nn.Linear(192 + 29, 2)

    def _decode_heatmap_peak(self, hm_logits: torch.Tensor, window_rad: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Local-window soft-argmax on `(N, 1, 75, 140)` heatmap + peak feature sampling."""
        N, _, H, W = hm_logits.shape
        ch = hm_logits[:, 0]
        flat = ch.flatten(1)
        peak_val, flat_idx = flat.max(dim=-1)
        py = flat_idx // W
        px = flat_idx % W

        if not self.training:
            yy = torch.arange(H, device=hm_logits.device)[None, :, None]
            xx = torch.arange(W, device=hm_logits.device)[None, None, :]
            win = ((yy - py[:, None, None]).abs() <= window_rad) & ((xx - px[:, None, None]).abs() <= window_rad)
            probs = F.softmax(ch.masked_fill(~win, -1e9).flatten(1), dim=-1).view(N, H, W)
        else:
            probs = F.softmax(flat, dim=-1).view(N, H, W)

        u_norm = (probs * self.hm_x[None]).sum(dim=(1, 2))
        v_norm = (probs * self.hm_y[None]).sum(dim=(1, 2))
        return torch.stack([u_norm, v_norm], dim=-1), peak_val, torch.stack([py, px], dim=-1)

    def _visual_trunks_eager(self, full7: torch.Tensor, fov7: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.s1b(self.s1(full7))
        f2 = self.s2b(self.s2(f1))
        f3 = self.s3b(self.s3(f2))
        u2 = self.up2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        hm_logits = self.heatmap_head(u1)
        g_avg = f3.mean(dim=(2, 3))
        g_max = f3.amax(dim=(2, 3))
        fov_emb = self.fov_net(fov7)
        return u1, hm_logits, g_avg, g_max, fov_emb

    def _encode_visual_trunks(self, full7: torch.Tensor, fov7: torch.Tensor):
        if not self.training and full7.shape[0] == 1 and not torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
            tcache = getattr(self, "_traced_vis_cache", None)
            if tcache is None:
                tcache = {}
                self._traced_vis_cache = tcache
            tfn = tcache.get(full7.device)
            if tfn is None:
                tfn = torch.jit.trace(lambda a, b: self._visual_trunks_eager(a, b), (full7, fov7), check_trace=False)
                tcache[full7.device] = tfn
            return tfn(full7, fov7)
        return self._visual_trunks_eager(full7, fov7)

    def forward_sequence(
        self,
        rgb_curr_u8: torch.Tensor,   # (B, T, 3, 150, 280)
        rgb_prev_u8: torch.Tensor,   # (B, T, 3, 150, 280)
        proprio: torch.Tensor,       # (B, T, PROPRIO_DIM)
        *,
        h_state: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        teacher_combat_actions: torch.Tensor | None = None,  # (B, T, 7) for (fwd, strafe, mode, yaw, pitch, fire, reload)
    ) -> dict[str, torch.Tensor]:
        B, T = rgb_curr_u8.shape[:2]
        dev = rgb_curr_u8.device
        if valid is None:
            valid = torch.ones((B, T), dtype=torch.bool, device=dev)
        else:
            valid = valid.bool()

        # Batch all B*T visual frames through the 2D CNN trunks in parallel for maximum V100 GPU utilization!
        N = B * T
        full7, fov7 = build_combat_visual_inputs_torch(
            rgb_curr_u8.reshape(N, 3, 150, 280),
            rgb_prev_u8.reshape(N, 3, 150, 280),
        )
        u1, hm_logits, g_avg, g_max, fov_emb = self._encode_visual_trunks(full7, fov7)

        uv_norm, peak_val, pyx = self._decode_heatmap_peak(hm_logits)
        ar_n = torch.arange(N, device=dev)
        peak_feat = u1[ar_n, :, pyx[:, 0], pyx[:, 1]]  # (N, 32)

        hm_sig = torch.stack([uv_norm[:, 0], uv_norm[:, 1], torch.sigmoid(peak_val), peak_val.clamp(-8.0, 8.0) / 8.0], dim=-1)
        prop_flat = proprio.reshape(N, -1)
        gru_in = self.pre_gru(torch.cat([g_avg, g_max, peak_feat, fov_emb, hm_sig, prop_flat], dim=-1)).view(B, T, 192)

        if h_state is None:
            h = torch.zeros((B, 160), dtype=gru_in.dtype, device=dev)
        else:
            h = h_state

        h_list = []
        for t_i in range(T):
            h_prop = self.gru(gru_in[:, t_i], h)
            h = torch.where(valid[:, t_i, None], h_prop, h)
            h_list.append(h)

        h_seq = self.post_norm(torch.stack(h_list, dim=1)).reshape(N, 160)
        pres_logit = self.presence_head(h_seq)  # (N, 1)
        ontgt_logit = self.on_target_head(torch.cat([h_seq, fov_emb], dim=-1))  # (N, 1)
        aim_deg = self.aim_deg_head(torch.cat([h_seq, fov_emb, uv_norm], dim=-1))  # (N, 2) [dyaw_deg, dpitch_deg]

        aux_sig = torch.cat([
            uv_norm,
            torch.sigmoid(pres_logit.detach()),
            torch.sigmoid(ontgt_logit.detach()),
            (aim_deg.detach() / 15.0).clamp(-2.0, 2.0),
        ], dim=-1)
        ct = self.ctrl_trunk(torch.cat([h_seq, fov_emb, aux_sig, prop_flat], dim=-1))

        l_fwd = self.head_fwd(ct)
        a_fwd = l_fwd.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 0]
        oh_fwd = F.one_hot(a_fwd.clamp(0, 2), 3).float()

        l_stf = self.head_strafe(torch.cat([ct, oh_fwd], dim=-1))
        a_stf = l_stf.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 1]
        oh_stf = F.one_hot(a_stf.clamp(0, 2), 3).float()

        l_mod = self.head_mode(torch.cat([ct, oh_fwd, oh_stf], dim=-1))
        a_mod = l_mod.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 2]
        oh_mod = F.one_hot(a_mod.clamp(0, 2), 3).float()

        l_yaw = self.head_yaw(torch.cat([ct, oh_fwd, oh_stf, oh_mod], dim=-1))
        a_yaw = l_yaw.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 3]
        oh_yaw = F.one_hot(a_yaw.clamp(0, 8), 9).float()

        l_pit = self.head_pitch(torch.cat([ct, oh_fwd, oh_stf, oh_mod, oh_yaw], dim=-1))
        a_pit = l_pit.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 4]
        oh_pit = F.one_hot(a_pit.clamp(0, 8), 9).float()

        l_fir = self.head_fire(torch.cat([ct, oh_fwd, oh_stf, oh_mod, oh_yaw, oh_pit], dim=-1))
        a_fir = l_fir.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 5]
        oh_fir = F.one_hot(a_fir.clamp(0, 1), 2).float()

        l_rel = self.head_reload(torch.cat([ct, oh_fwd, oh_stf, oh_mod, oh_yaw, oh_pit, oh_fir], dim=-1))
        a_rel = l_rel.argmax(-1) if teacher_combat_actions is None else teacher_combat_actions.reshape(N, 7)[:, 6]

        chosen7 = torch.stack([a_fwd, a_stf, a_mod, a_yaw, a_pit, a_fir, a_rel], dim=-1).view(B, T, 7)

        return {
            "presence_logit": pres_logit.view(B, T),
            "on_target_logit": ontgt_logit.view(B, T),
            "aim_deg": aim_deg.view(B, T, 2),
            "uv_norm": uv_norm.view(B, T, 2),
            "heatmap_logits": hm_logits.view(B, T, 75, 140),
            "logits": [
                l_fwd.view(B, T, 3),
                l_stf.view(B, T, 3),
                l_mod.view(B, T, 3),
                l_yaw.view(B, T, 9),
                l_pit.view(B, T, 9),
                l_fir.view(B, T, 2),
                l_rel.view(B, T, 2),
            ],
            "chosen7": chosen7,
            "h_state": h,
        }


class HierarchicalTacticalPolicyV24(nn.Module):
    """Unified Stage N3 policy: Frozen v23 full-Lotus omnidirectional chassis + learned VisualCombatControllerNet."""

    schema = HIER_V24_SCHEMA

    def __init__(self, nav_v23: HierarchicalNavigationPolicyV23, seed: int = 629101):
        super().__init__()
        self.seed = int(seed)
        self.nav_v23 = nav_v23
        self.nav_v23.eval()
        self.nav_v23.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.combat_net = VisualCombatControllerNet(PROPRIO_DIM)

    def train(self, mode: bool = True):
        super().train(mode)
        self.nav_v23.eval()
        return self


class HierarchicalTacticalActorV24:
    """100% pure-learned zero-privilege Stage N3 actor: clear-route navigation -> visual lock & stop-shoot -> seamless continue."""

    ENGAGE_ENTER_THRESH = 0.68
    ENGAGE_KEEP_THRESH = 0.34
    CLEAR_CONFIRM_FRAMES = 4  # 0.20s post-kill visual clear confirmation before resuming full sprint

    def __init__(
        self,
        localizer,
        task,
        model: HierarchicalTacticalPolicyV24,
        device: str = "cpu",
        *,
        look_spec: LookSpec | None = None,
    ):
        self.model = model
        self.device = device
        self.task = task
        self.nav_actor = HierarchicalDirectActorV23(localizer, task, model.nav_v23, device=device, look_spec=look_spec)
        self.proprio = ProprioCombatTracker()
        self.combat_h: torch.Tensor | None = None
        self.prev_rgb_u8: np.ndarray | None = None
        self.episode: str | None = None
        self.in_combat: bool = False
        self.detect_streak: int = 0
        self.clear_streak: int = 0
        self.combat_steps: int = 0
        self.combat_engagements: int = 0
        self.post_combat_reload_done: bool = False

    def set_look_spec(self, spec: LookSpec) -> None:
        self.nav_actor.set_look_spec(spec)

    @property
    def reason(self) -> str:
        return self.nav_actor.reason

    def decide(self, obs) -> tuple[tuple[int, ...], dict]:
        if obs.episode_id != self.episode:
            self.episode = obs.episode_id
            self.proprio.reset()
            self.combat_h = None
            self.prev_rgb_u8 = None
            self.in_combat = False
            self.detect_streak = 0
            self.clear_streak = 0
            self.combat_steps = 0
            self.combat_engagements = 0
            self.post_combat_reload_done = False

        eff_prev = self.nav_actor._effective_prev_action(obs)
        exec_ticks = getattr(obs, "execution_actions", ()) or ()
        if self.prev_rgb_u8 is not None:
            self.proprio.step_action(eff_prev, dt=obs.dt, sub_ticks=exec_ticks[-3:] if len(exec_ticks) >= 3 else ())

        rgb_curr = np.array(obs.rgb, copy=True)
        rgb_prev = rgb_curr if self.prev_rgb_u8 is None else self.prev_rgb_u8
        prop_vec = self.proprio.features(eff_prev, rgb_curr)

        # 1. Run pure-visual combat perception & control network (torch.no_grad enables lazy TorchScript fusion + single GPU->CPU sync!)
        with torch.no_grad():
            pair_t = torch.from_numpy(np.stack([rgb_curr, rgb_prev], axis=0)).to(self.device).permute(0, 3, 1, 2)
            pr_t = torch.from_numpy(prop_vec).to(self.device)[None, None]
            cout = self.model.combat_net.forward_sequence(pair_t[0:1, None], pair_t[1:2, None], pr_t, h_state=self.combat_h)
            self.combat_h = cout["h_state"]
            packed = torch.cat([
                torch.sigmoid(cout["presence_logit"][0]),
                torch.sigmoid(cout["on_target_logit"][0]),
                F.softmax(cout["logits"][5][0, 0], dim=-1)[1:2],
                cout["aim_deg"][0, 0],
                cout["chosen7"][0, 0].float(),
            ], dim=0).cpu().tolist()
            pres_prob, ontgt_prob, fire_prob = float(packed[0]), float(packed[1]), float(packed[2])
            aim_deg_np = (float(packed[3]), float(packed[4]))
            c_chosen7 = [int(x) for x in packed[5:12]]

        self.prev_rgb_u8 = rgb_curr

        # 2. Hysteresis visual engagement state machine (NAV <-> COMBAT <-> POST_KILL_CONTINUE)
        was_in_combat = self.in_combat
        if pres_prob >= self.ENGAGE_ENTER_THRESH:
            self.detect_streak += 1
        else:
            self.detect_streak = 0

        if not self.in_combat:
            if pres_prob >= 0.84 or self.detect_streak >= 2:
                self.in_combat = True
                self.clear_streak = 0
                self.combat_steps = 0
                self.combat_engagements += 1
                self.post_combat_reload_done = False
        else:
            if pres_prob < self.ENGAGE_KEEP_THRESH:
                self.clear_streak += 1
                if self.clear_streak >= self.CLEAR_CONFIRM_FRAMES:
                    self.in_combat = False
                    # Flush stale pre-combat subgoal cache & turn latch so v23 seamlessly replans from post-combat pose!
                    self.nav_actor._cached_subgoal = None
                    self.nav_actor._gaze_turn_latch_sign = 0
            else:
                self.clear_streak = 0

        # 3. Always keep v23 spatial localization & ConvLSTM visual memory warm on current observation
        # While actively fighting a visible enemy, reset nav_actor's translation-stall idle timer (fighting != stuck!)
        if self.in_combat:
            self.nav_actor.idle = 0.0
            self.nav_actor.stable = 0.0
        nav_obs = obs.to_nav_v23_obs() if isinstance(obs, PublicCombatObservation) else obs
        nav_act, nav_dec = self.nav_actor.decide(nav_obs)

        if self.task.state != "running":
            return NOOP, {
                **nav_dec,
                "controller": "independent-tactical-model-v24",
                "control_owner": "terminal_noop",
                "enemy_prob": round(pres_prob, 4),
                "on_target_prob": round(ontgt_prob, 4),
                "in_combat": False,
                "combat_engagements": self.combat_engagements,
                "proprio_pitch_deg": round(self.proprio.pitch_deg, 2),
            }

        if self.in_combat:
            self.combat_steps += 1
            # Zero-privilege corner-lip peel-out: if stationary duel lasts >10 steps (bot shoulder-peeking behind wall lip), step 2 frames along nav route!
            if (self.combat_steps % 12) in (10, 11) and (nav_act[0] != 0 or nav_act[1] != 0):
                action = tactical_combat_action_8d((
                    nav_act[0],
                    nav_act[1],
                    0,
                    int(c_chosen7[3]),
                    int(c_chosen7[4]),
                    0,
                    0,
                    0,
                ))
                owner = "combat_engage"
            else:
                # Require 2-frame visual lock confirmation (`combat_steps >= 2`) + high confidence & on-target alignment before pulling trigger
                want_fire = 1 if (self.combat_steps >= 2 and pres_prob >= 0.82 and ontgt_prob >= 0.54 and (c_chosen7[5] == 1 or (ontgt_prob >= 0.74 and fire_prob >= 0.45))) else 0
                # Strict counter-strafe discipline: if proprioceptive speed is still above AccurateMax, brake first before firing!
                est_spd = float(np.linalg.norm(self.proprio.vel_body))
                fwd_c, stf_c, mod_c = int(c_chosen7[0]), int(c_chosen7[1]), int(c_chosen7[2])
                if est_spd > ProprioCombatTracker.ACCURATE_MAX * 1.02:
                    want_fire = 0
                    cf, cs = self.proprio.RecommendedCounterStrafe()
                    if fwd_c == eff_prev[0] and eff_prev[0] != 0:
                        fwd_c = cf
                    if stf_c == eff_prev[1] and eff_prev[1] != 0:
                        stf_c = cs
                # Controlled burst cadence: prevent wild 10-bullet runaway spray when recoil heat climbs too high
                if self.proprio.recoil_heat >= 2.35 and self.proprio.burst_shots >= 4:
                    want_fire = 0

                action = tactical_combat_action_8d((
                    fwd_c,
                    stf_c,
                    mod_c,
                    int(c_chosen7[3]),
                    int(c_chosen7[4]),
                    0,
                    want_fire,
                    int(c_chosen7[6]) if want_fire == 0 else 0,
                ))
                owner = "combat_engage"
        else:
            # Pure navigation / post-combat seamless continuation!
            # Smoothly return proprioceptive pitch back to 0.0 deg horizon so v23 vision & minimap operate on level gaze
            pitch_return_bin = discrete_yaw_bin_for_error(-self.proprio.pitch_deg) if abs(self.proprio.pitch_deg) > 0.20 else 4
            # Tactical reload right after clearing an engagement if >= 14 rounds were expended
            want_reload = 0
            if was_in_combat or (not self.post_combat_reload_done and self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0):
                if self.proprio.shots_since_reload >= 10:
                    want_reload = 1
                self.post_combat_reload_done = True

            action = tactical_combat_action_8d((
                nav_act[0],
                nav_act[1],
                nav_act[2],
                nav_act[3],
                pitch_return_bin,
                0,
                0,  # Hard 0% false-fire in non-combat navigation!
                want_reload,
            ))
            owner = "navigation_v23"

        return action, {
            **nav_dec,
            "controller": "independent-tactical-model-v24",
            "control_owner": owner,
            "enemy_prob": round(pres_prob, 4),
            "on_target_prob": round(ontgt_prob, 4),
            "aim_delta_deg": [round(float(aim_deg_np[0]), 2), round(float(aim_deg_np[1]), 2)],
            "in_combat": self.in_combat,
            "combat_steps": self.combat_steps,
            "combat_engagements": self.combat_engagements,
            "proprio_speed_mps": round(float(np.linalg.norm(self.proprio.vel_body)), 2),
            "proprio_pitch_deg": round(self.proprio.pitch_deg, 2),
            "predicted_action": action,
        }


def save_hierarchical_v24_checkpoint(
    path: str | Path,
    model: HierarchicalTacticalPolicyV24,
    v23_ckpt_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V24_SCHEMA,
        "observation": OBS_VERSION,
        "hud": HUD,
        "seed": int(model.seed),
        "v23_base": {
            "vision_arch": v23_ckpt_dict["vision_arch"],
            "input_channels": v23_ckpt_dict["input_channels"],
            "map_bounds": list(v23_ckpt_dict["map_bounds"]),
            "map_res": int(v23_ckpt_dict["map_res"]),
            "seed": int(v23_ckpt_dict["seed"]),
            "model": {k: v.detach().cpu() for k, v in model.nav_v23.state_dict().items()},
        },
        "combat_net": {k: v.detach().cpu() for k, v in model.combat_net.state_dict().items()},
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_hierarchical_v24_policy(
    path: str | Path, expected_sha: str | None = None, device: str = "cpu"
) -> HierarchicalTacticalPolicyV24:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v24 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V24_SCHEMA or saved.get("observation") != OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v24 checkpoint protocol")
    vb = saved["v23_base"]
    nav_v23 = HierarchicalNavigationPolicyV23(
        vb["vision_arch"],
        vb["model"]["subgoal_net.static_map"],
        input_channels=vb["input_channels"],
        map_bounds=tuple(vb["map_bounds"]),
        map_res=int(vb["map_res"]),
        seed=int(vb["seed"]),
    )
    nav_v23.load_state_dict(vb["model"], strict=True)
    model = HierarchicalTacticalPolicyV24(nav_v23, seed=int(saved["seed"]))
    model.combat_net.load_state_dict(saved["combat_net"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model
