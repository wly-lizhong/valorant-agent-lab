"""Stage N4 (v25): Full Tactical Round Closed Loop — 9D `interact` Spike Plant, Post-Plant Cover Hold,
Defender Site Hold, and Cross-Map Retake + Pure-Visual Spike Localization & Mid-Defuse Interrupt/Resume.

Strict Zero-Privilege 9D Contract (`tactical-round-public-v1` / `navigation-tactical-round-lotus-v25`):
- 9D Action Tuple: `(forward[3], strafe[3], mode[3], yaw[9], pitch[9], jump[2], fire[2], reload[2], interact[2])`
  where `action[8] == 1` holds Spike Plant / Spike Defuse without hijacking `reload` (`action[7]`).
- Runtime Actor ONLY consumes:
  1. `obs.rgb` (150x280x3 uint8 first-person image + visible player HUD: round clock / armed Spike banner / plant-defuse prompt & progress bar)
  2. `obs.minimap` (224x224x3 uint8 clean north-up player minimap, `spotted=null`)
  3. `obs.previous_action` / `obs.execution_actions` (own executed 9D actions) and `obs.dt`
  4. Public `RoundTaskIntent` (role: `attacker | defender_hold | defender_retake`, site: `A | B`, public cover anchor & watch choke — NEVER exact planted Spike coordinates or enemy positions!).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from valorant_lab.navigation.observation import EXECUTION_VERSION, HUD, ROI, VERSION, pixels
try:
    from valorant_lab.navigation.hierarchical_v23 import (
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        OBS_VERSION,
        TURN_BINS,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    from valorant_lab.navigation.hierarchical_v24 import (
        HierarchicalTacticalPolicyV24,
        PITCH_BINS,
        ProprioCombatTracker,
        VisualCombatControllerNet,
        _ConvResBlock,
    )
except ImportError:
    from hierarchical_v23 import (
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        OBS_VERSION,
        TURN_BINS,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    from hierarchical_v24 import (
        HierarchicalTacticalPolicyV24,
        PITCH_BINS,
        ProprioCombatTracker,
        VisualCombatControllerNet,
        _ConvResBlock,
    )

HIER_V25_SCHEMA = "navigation-tactical-round-lotus-v25"
ROUND_OBS_VERSION = "tactical-round-public-v1"
ROUND_ACTION_SIZES = (3, 3, 3, 9, 9, 2, 2, 2, 2)
ROUND_NOOP = (0, 0, 0, 4, 4, 0, 0, 0, 0)

# Static public map geometry knowledge: verified high-clearance walkable site centers & 4-quadrant visual search rings
PUBLIC_SITE_CENTERS = {
    "A": (1.40, 3.80),
    "B": (-45.00, 18.60),
}
PUBLIC_SITE_SEARCH_RING = {
    "A": [(1.40, 4.60), (-1.40, 4.20), (3.80, 4.60), (2.40, 2.40)],
    "B": [(-44.60, 18.40), (-46.80, 19.00), (-50.80, 19.00), (-44.00, 17.00)],
}
PUBLIC_DEFAULT_COVER = {
    "A": (5.80, 4.80),      # A East cover overlooking A-Main & A-Tree/Site
    "B": (-44.20, 17.20),   # B East cover overlooking B-Main & B-Site
}
PUBLIC_DEFAULT_CHOKE = {
    "A": (-3.00, 12.60),    # A-Main / Site approach choke
    "B": (-48.50, 24.50),   # B-Main approach choke
}


def tactical_round_action_9d(values) -> tuple[int, ...]:
    act = tuple(int(v) for v in values)
    if len(act) != 9 or any(v < 0 or v >= lim for v, lim in zip(act, ROUND_ACTION_SIZES)):
        raise ValueError(f"Out-of-range 9D tactical round action: {act}")
    return act


@dataclass(frozen=True, slots=True)
class RoundTaskIntent:
    """Strictly public round mission briefing (never contains hidden enemy or planted Spike coordinates)."""
    role: str = "attacker"              # attacker | defender_hold | defender_retake
    site: str = "A"                     # A | B
    plant_spot_xz: tuple[float, float] | None = None
    cover_anchor_xz: tuple[float, float] | None = None
    watch_choke_xz: tuple[float, float] | None = None

    def validate(self) -> "RoundTaskIntent":
        if self.role not in ("attacker", "defender_hold", "defender_retake"):
            raise ValueError(f"Unsupported round role: {self.role}")
        if self.site not in ("A", "B"):
            raise ValueError(f"Unsupported site: {self.site}")
        return self


@dataclass(frozen=True, slots=True)
class PublicRoundObservation:
    """Versioned 9D public observation (`tactical-round-public-v1`)."""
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
            raise ValueError("Invalid PublicRoundObservation image/timing fields")
        if self.previous_action is not None:
            if len(self.previous_action) != 9 or any(
                type(x) is not int or not (0 <= x < lim) for x, lim in zip(self.previous_action, ROUND_ACTION_SIZES)
            ):
                raise ValueError(f"Invalid 9D previous_action: {self.previous_action}")
        if self.execution_actions:
            if len(self.execution_actions) % 3 != 0:
                raise ValueError("execution_actions must be multiples of 3 physics ticks")
            for tk in self.execution_actions:
                if len(tk) != 9 or any(not (0 <= int(x) < lim) for x, lim in zip(tk, ROUND_ACTION_SIZES)):
                    raise ValueError(f"Invalid 9D tick execution action: {tk}")

    def to_8d_public_obs(self):
        """Explicit versioned adapter projecting 9D round history to 4D horizontal movement/yaw for frozen `v23` chassis."""
        from valorant_lab.navigation.observation import NOOP, PublicObservation
        def proj(a: tuple[int, ...]) -> tuple[int, ...]:
            return (int(a[0]), int(a[1]), int(a[2]), int(a[3]), 4, 0, 0, 0)

        p_nav = proj(self.previous_action) if self.previous_action is not None else None
        if self.execution_actions:
            e_nav = tuple(proj(tk) for tk in self.execution_actions)
            tail = e_nav[-3:]
            if p_nav is None and len(set(tail)) == 1:
                p_nav = tail[0]
            elif p_nav is not None and any(a != p_nav for a in tail):
                p_nav = None
            return PublicObservation(
                rgb=self.rgb, minimap=self.minimap, episode_id=self.episode_id, frame_id=self.frame_id,
                capture_time=self.capture_time, previous_action=p_nav, dt=self.dt, hud=self.hud,
                execution_actions=e_nav, execution_version=EXECUTION_VERSION,
            )
        return PublicObservation(
            rgb=self.rgb, minimap=self.minimap, episode_id=self.episode_id, frame_id=self.frame_id,
            capture_time=self.capture_time, previous_action=p_nav if p_nav is not None else NOOP, dt=self.dt, hud=self.hud,
        )


def public_round_from_response(response: dict, previous_exec: dict | None = None) -> PublicRoundObservation:
    nav = response["nav"]
    rgb = pixels(response["rgb"], 280, 150)
    mm = pixels(nav["rgb"], 224, 224)
    if previous_exec is None:
        return PublicRoundObservation(
            rgb=rgb,
            minimap=mm,
            episode_id=nav["episode_id"],
            frame_id=int(nav["frame_id"]),
            capture_time=float(nav["capture_time"]),
            previous_action=ROUND_NOOP,
            dt=0.05,
        )
    ticks = tuple(
        tactical_round_action_9d(t["action"] if isinstance(t, dict) else t)
        for t in previous_exec["ticks"]
    )
    return PublicRoundObservation(
        rgb=rgb,
        minimap=mm,
        episode_id=nav["episode_id"],
        frame_id=int(nav["frame_id"]),
        capture_time=float(nav["capture_time"]),
        previous_action=previous_exec["canonical"],
        dt=0.05 * max(1, len(ticks) // 3),
        execution_actions=ticks,
        execution_version=EXECUTION_VERSION,
    )


def lockstep_round_execution(response: dict, before_response: dict, submitted_9d: tuple[int, ...]) -> dict:
    ne = response["nav_execution"]
    old = before_response.get("nav_execution", {})
    begin, end = ne.get("from_tick"), ne.get("to_tick")
    events = ne.get("ticks", [])
    if (
        ne.get("schema") != "navigation-lockstep-execution-v1"
        or ne.get("physics_hz") != 60
        or ne.get("episode_id") != response["nav"]["episode_id"]
        or ne.get("episode_id") != before_response["nav"]["episode_id"]
        or type(begin) is not int or type(end) is not int or end - begin != 3
        or begin != old.get("to_tick")
        or [e["tick"] for e in events] != list(range(begin, end))
    ):
        raise ValueError("Missing/reordered/cross-reset 9D round execution window")
    ticks = [tactical_round_action_9d(row["action"]) for row in events]
    req = tactical_round_action_9d(submitted_9d)
    if ticks[0] != req:
        raise ValueError(f"Planned 9D round action {req} differs from actual tick 0 execution {ticks[0]}")
    return {
        "canonical": req,
        "ticks": ticks,
        "from_tick": begin,
        "to_tick": end,
    }


def factual_round_actions_9d(frame: dict) -> tuple[tuple[int, ...] | None, tuple[tuple[int, ...], ...]]:
    """9D audited realtime factual action extractor (`ROUND_ACTION_SIZES = (3,3,3,9,9,2,2,2,2)`)."""
    from valorant_lab.sequence.realtime_client import IncompleteExecutionHistory

    actions = tuple(tactical_round_action_9d(e["action"]) for e in frame["history"])
    tick = frame["tick"]
    if tick == 0:
        return ROUND_NOOP, actions
    window = [h for h in frame["history"] if tick - 3 <= h["tick"] < tick]
    if tick % 3 or [h["tick"] for h in window] != list(range(tick - 3, tick)):
        raise IncompleteExecutionHistory("Previous three physical ticks are unavailable")
    w_acts = [tactical_round_action_9d(h["action"]) for h in window]
    if all(a == ROUND_NOOP for a in w_acts):
        return ROUND_NOOP, actions
    if (
        all(a == w_acts[0] for a in w_acts[1:])
        and len({h["action_id"] for h in window}) == 1
        and window[0]["action_id"] > 0
        and all(h["disposition"] == "executed" for h in window)
        and all(h["target_start"] == tick - 3 and h["target_end"] == tick for h in window)
        and [h["first"] for h in window] == [True, False, False]
    ):
        return w_acts[0], actions

    if not frame.get("history_complete"):
        raise IncompleteExecutionHistory("Incomplete 9D realtime execution history")
    expired = [
        e for e in window
        if e["disposition"] == "expired_slot" and e.get("cancellation") == "deadline_after_partial_execution"
    ]
    if len(expired) != 1:
        raise IncompleteExecutionHistory("Mixed 9D execution window without audited partial deadline cancellation")
    event = expired[0]
    cid = event.get("cancelled_action_id")
    cut = window.index(event)
    if (
        cut not in (1, 2) or not cid
        or event["target_start"] != tick - 3 or event["target_end"] != tick
        or [e["first"] for e in window[:cut]] != [True] + [False] * (cut - 1)
        or any(e["action_id"] != cid or e["disposition"] != "executed" for e in window[:cut])
        or any(e["action_id"] or tactical_round_action_9d(e["action"]) != ROUND_NOOP for e in window[cut:])
    ):
        raise IncompleteExecutionHistory("Invalid 9D partial deadline cancellation window")
    return None, actions


def public_round_from_realtime(frame: dict, previous: dict | None = None) -> PublicRoundObservation:
    from valorant_lab.sequence.realtime_client import observed_execution_windows

    nav = frame["nav"]
    if (
        nav["version"] != VERSION or nav["hud"] != HUD or tuple(nav["roi"]) != ROI
        or nav["width"] != 224 or nav["height"] != 224 or nav["episode_id"] != frame["episode"]
        or nav["frame_id"] != frame["observation"] or nav["capture_time"] != frame["capture_wall"]
    ):
        raise ValueError("RGB/minimap are not one identified 9D realtime render")
    windows = 1 if previous is None else observed_execution_windows(previous, frame)
    action, actions = factual_round_actions_9d(frame)
    return PublicRoundObservation(
        rgb=frame["rgb_array"],
        minimap=pixels(nav["rgb"], 224, 224),
        episode_id=frame["episode"],
        frame_id=frame["epoch"] * 1_000_000 + frame["observation"],
        capture_time=frame["capture_wall"],
        previous_action=action,
        dt=0.05 * windows,
        hud=HUD,
        execution_actions=actions,
        execution_version=EXECUTION_VERSION,
    )


def append_round_pause_history(frame: dict, history: list, reply: dict):
    noop9 = list(ROUND_NOOP)
    closure = reply.get("closure") or {}
    stopped = closure.get("reason") == "controller_pause"
    if (
        closure.get("schema") != "realtime-closure-v1"
        or (closure.get("epoch"), closure.get("episode")) != (frame["epoch"], frame["episode"])
        or (stopped and (closure.get("running") is not False or closure.get("reset_required") is not True))
        or closure.get("held_action") != noop9
        or closure.get("reason") not in ("controller_pause", "controller_cancel")
        or closure.get("history_complete") is not True
        or closure.get("history_from_tick") != frame["tick"]
        or closure.get("history_to_tick") != closure.get("final_tick")
    ):
        raise ValueError("Missing/inconsistent 9D engine stop acknowledgement")
    tail = closure.get("history", [])
    if [e["tick"] for e in tail] != list(range(frame["tick"], closure["final_tick"])):
        raise ValueError("9D stop acknowledgement lost physical ticks")
    combined = [*history, *tail]
    if [e["tick"] for e in combined] != list(range(closure["final_tick"])):
        raise ValueError("Cannot fill missing 9D history with a stop acknowledgement")
    return combined, closure


def audit_round_execution(receipts: dict, history: list, *, final_tick: int, terminal: bool, closure: dict | None = None) -> dict:
    """9D equivalent of `audit_execution` where neutral held_action is 9D `ROUND_NOOP`."""
    import valorant_lab.sequence.realtime_audit as ra
    old_noop = ra.NOOP
    try:
        ra.NOOP = list(ROUND_NOOP)
        return ra.audit_execution(receipts, history, final_tick=final_tick, terminal=terminal, closure=closure)
    finally:
        ra.NOOP = old_noop


class TacticalRoundRealtimeClient:
    """9D audited one-window-ahead realtime client (`ROUND_ACTION_SIZES = (3,3,3,9,9,2,2,2,2)`)."""

    def __init__(self, rpc):
        from valorant_lab.sequence.realtime_client import RealtimeClient
        self._inner = RealtimeClient(rpc)

    @property
    def frame(self):
        return self._inner.frame

    @property
    def last_receipt(self):
        return self._inner.last_receipt

    @property
    def skipped_observations(self) -> int:
        return int(self._inner.skipped_observations)

    def _with_9d_sizes(self, fn, *args, **kwargs):
        import valorant_lab.sequence.realtime_client as rc

        def _checked_9d(values):
            vals = [int(v) for v in values]
            if len(vals) != 9 or any(not (0 <= v < n) for v, n in zip(vals, ROUND_ACTION_SIZES)):
                raise ValueError(f"Expected 9D categorical tactical round action, got {vals}")
            return vals

        old_sizes, old_noop, old_chk = rc.SIZES, rc.NOOP, rc.checked_action
        try:
            rc.SIZES = ROUND_ACTION_SIZES
            rc.NOOP = ROUND_NOOP
            rc.checked_action = _checked_9d
            return fn(*args, **kwargs)
        finally:
            rc.SIZES, rc.NOOP, rc.checked_action = old_sizes, old_noop, old_chk

    def reset_tactical_round(self, seed: int, spawn, yaw: float, tactical_spec: dict):
        def _do():
            self._inner.last_closure = None
            self._inner.frame = None
            self._inner.action_id = self._inner.skipped_observations = 0
            self._inner._scheduled = None
            raw = self._inner.rpc.call(
                "realtime_reset", seed=int(seed), nav_spawn=list(spawn), nav_yaw=float(yaw), tactical_spec=tactical_spec
            )
            fr = self._inner._accept(raw, new_generation=True)
            self._inner._before_start = fr is not None and fr["tick"] == 0
            self._inner._reset_seed = int(seed)
            return fr

        return self._with_9d_sizes(_do)

    def start(self):
        return self._with_9d_sizes(self._inner.start)

    def exchange(self, action9):
        return self._with_9d_sizes(self._inner.exchange, tactical_round_action_9d(action9))

    def pause(self):
        return self._inner.pause()


class RoundVisualSpikeAndHudNet(nn.Module):
    """Pure-visual HUD reader + 3D floor SpikeFx detector + 9th-action `interact` controller."""

    def __init__(self):
        super().__init__()
        gy = torch.linspace(-1.0 + 1.0 / 75.0, 1.0 - 1.0 / 75.0, 75)
        gx = torch.linspace(-1.0 + 1.0 / 140.0, 1.0 - 1.0 / 140.0, 140)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("hm_x", xx.clone())
        self.register_buffer("hm_y", yy.clone())

        # 1. Visible HUD crops encoder:
        # Top banner [0:20, 105:175] (3x20x70) + Center-bottom prompt/progress/carrier [110:150, 80:200] (3x40x120)
        self.top_hud_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
        )
        self.bot_hud_net = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 40, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(320, 96),
            nn.SiLU(inplace=True),
        )
        # Predicts 6 visible HUD cues: [has_spike, spike_planted, in_plant_zone, in_defuse_range, is_interacting, progress_logit]
        self.hud_state_head = nn.Sequential(
            nn.Linear(160, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 6),
        )

        # 2. 3D Floor SpikeFx visual detector (5ch: RGB + red_glow + cyan_glow on HUD-masked 150x280)
        self.sp1 = _ConvResBlock(5, 24, stride=2)   # 75x140
        self.sp2 = _ConvResBlock(24, 40, stride=2)  # 38x70
        self.sp3 = _ConvResBlock(40, 56, stride=2)  # 19x35
        self.sp_up2 = _ConvResBlock(56 + 40, 40)
        self.sp_up1 = _ConvResBlock(40 + 24, 24)
        self.spike_hm_head = nn.Conv2d(24, 1, 1)

        self.spike_vis_head = nn.Sequential(nn.Linear(56 * 2 + 24, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.spike_geom_head = nn.Sequential(nn.Linear(56 * 2 + 24 + 2, 64), nn.SiLU(inplace=True), nn.Linear(64, 2))  # [dyaw_deg, dist_m]

        # 3. Learned 9th-action `interact` arbitrator (conditioned on visual HUD + visual Spike + visual enemy_prob + role + speed)
        # Inputs: hud_emb(160) + hud_probs(6) + spike_probs(4) + role_oh(3) + [enemy_prob, est_speed_norm, prev_interact] (3) = 176
        self.interact_head = nn.Sequential(
            nn.Linear(176, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 2),
        )

    def forward(
        self,
        rgb_u8: torch.Tensor,          # (N, 3, 150, 280) uint8
        role_id: torch.Tensor,         # (N,) long: 0=attacker, 1=defender_hold, 2=defender_retake
        enemy_prob: torch.Tensor,      # (N,) float [0, 1] from combat_net!
        est_speed_norm: torch.Tensor,  # (N,) float proprioceptive speed / 5.4
        prev_interact: torch.Tensor,   # (N,) float {0, 1}
    ) -> dict[str, torch.Tensor]:
        N = rgb_u8.shape[0]
        img = rgb_u8.float() / 255.0

        top_crop = img[:, :, 0:20, 105:175]
        bot_crop = img[:, :, 110:150, 80:200]
        h_top = self.top_hud_net(top_crop)
        h_bot = self.bot_hud_net(bot_crop)
        hud_emb = torch.cat([h_top, h_bot], dim=-1)
        hud_logits = self.hud_state_head(hud_emb)  # (N, 6)
        hud_probs = torch.sigmoid(hud_logits)

        # Mask HUD overlays before 3D Spike floor detection
        m3d = img.clone()
        m3d[:, :, :68, :72] = 0.0
        m3d[:, :, :20, 105:175] = 0.0
        m3d[:, :, 110:, 80:200] = 0.0
        m3d[:, :, 135:, :] = 0.0
        red_glow = (m3d[:, 0:1] - 0.50 * m3d[:, 1:2] - 0.40 * m3d[:, 2:3]).clamp(0.0, 1.0)
        cyan_glow = (0.5 * (m3d[:, 1:2] + m3d[:, 2:3]) - 0.65 * m3d[:, 0:1]).clamp(0.0, 1.0)
        sp_in = torch.cat([m3d, red_glow, cyan_glow], dim=1)  # (N, 5, 150, 280)

        s1 = self.sp1(sp_in)
        s2 = self.sp2(s1)
        s3 = self.sp3(s2)
        u2 = self.sp_up2(torch.cat([F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.sp_up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        shm = self.spike_hm_head(u1)  # (N, 1, 75, 140)

        flat = shm[:, 0].flatten(1)
        _, fidx = flat.max(dim=-1)
        py, px = fidx // 140, fidx % 140
        probs = F.softmax(flat, dim=-1).view(N, 75, 140)
        su = (probs * self.hm_x[None]).sum(dim=(1, 2))
        sv = (probs * self.hm_y[None]).sum(dim=(1, 2))
        suv = torch.stack([su, sv], dim=-1)

        ar = torch.arange(N, device=rgb_u8.device)
        pk_f = u1[ar, :, py, px]
        g_avg = s3.mean(dim=(2, 3))
        g_max = s3.amax(dim=(2, 3))
        sp_pool = torch.cat([g_avg, g_max, pk_f], dim=-1)

        sp_vis_logit = self.spike_vis_head(sp_pool).squeeze(-1)
        sp_geom = self.spike_geom_head(torch.cat([sp_pool, suv], dim=-1))  # [dyaw_deg, dist_m]

        role_oh = F.one_hot(role_id.clamp(0, 2), 3).float()
        sp_sig = torch.stack([torch.sigmoid(sp_vis_logit.detach()), suv[:, 0].detach(), suv[:, 1].detach(), (sp_geom[:, 1].detach() / 10.0).clamp(0.0, 2.0)], dim=-1)
        ctx = torch.stack([enemy_prob, est_speed_norm, prev_interact], dim=-1)
        int_logits = self.interact_head(torch.cat([hud_emb, hud_probs.detach(), sp_sig, role_oh, ctx], dim=-1))

        return {
            "hud_logits": hud_logits,
            "hud_probs": hud_probs,
            "spike_hm_logits": shm.squeeze(1),
            "spike_vis_logit": sp_vis_logit,
            "spike_uv": suv,
            "spike_geom": sp_geom,
            "interact_logits": int_logits,
        }


class HierarchicalTacticalRoundPolicyV25(nn.Module):
    """Stage N4 (v25) unified 9D policy: Frozen v23 Navigation + v24 Visual Combat + RoundVisualSpikeAndHudNet."""

    schema = HIER_V25_SCHEMA

    def __init__(self, nav_v23: HierarchicalNavigationPolicyV23, combat_net: VisualCombatControllerNet, seed: int = 630101):
        super().__init__()
        self.seed = int(seed)
        self.nav_v23 = nav_v23
        self.combat_net = combat_net
        self.nav_v23.eval()
        self.nav_v23.requires_grad_(False)
        self.combat_net.eval()
        self.combat_net.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.round_net = RoundVisualSpikeAndHudNet()

    def train(self, mode: bool = True):
        super().train(mode)
        self.nav_v23.eval()
        self.combat_net.eval()
        return self


class HierarchicalTacticalRoundActorV25:
    """100% pure-learned zero-privilege Stage N4 9D Round Actor (`attacker`, `defender_hold`, `defender_retake`)."""

    ROLE_MAP = {"attacker": 0, "defender_hold": 1, "defender_retake": 2}

    def __init__(
        self,
        localizer,
        nav_task,
        intent: RoundTaskIntent,
        model: HierarchicalTacticalRoundPolicyV25,
        device: str = "cpu",
    ):
        self.localizer = localizer
        self.task = nav_task
        self.intent = intent.validate()
        self.model = model
        self.device = device

        self.nav_actor = HierarchicalDirectActorV23(localizer, nav_task, model.nav_v23, device=device)
        self.proprio = ProprioCombatTracker()
        self.combat_h: torch.Tensor | None = None
        self.prev_rgb_u8: np.ndarray | None = None
        self.episode: str | None = None

        self.in_combat: bool = False
        self.detect_streak: int = 0
        self.clear_streak: int = 0
        self.combat_steps: int = 0
        self.combat_shots_this_engage: int = 0
        self.combat_cooldown: int = 0
        self.combat_engagements: int = 0
        self.phase: str = "init"
        self.spike_planted_latched: bool = False
        self.reached_anchor_once: bool = False
        self.post_plant_steps: int = 0
        self.search_ring_idx: int = 0
        self.search_steps_on_wp: int = 0
        self.hold_scan_step: int = 0
        self.own_planted_pose_xz: tuple[float, float] | None = None
        self.last_own_defuse_pose_xz: tuple[float, float] | None = None
        self._cached_nav_act8: tuple[int, ...] = (0, 0, 0, 4, 4, 0, 0, 0)
        self._cached_nav_dec: dict | None = None
        self._step_idx: int = 0
        self._cached_round_out: tuple | None = None

    def _set_nav_destination(self, gx: float, gz: float, look_spec: LookSpec | None = None) -> None:
        from valorant_lab.navigation.task import GoalSpec
        cur = self.task.goal
        if math.hypot(cur.x - gx, cur.z - gz) > 0.35 or self.task.state != "running":
            ng = GoalSpec(float(gx), float(gz), cur.layer, cur.map_version, cur.revision + 1, radius=cur.radius)
            self.task.state = "running"
            self.task.replace_goal(ng)
            self.nav_actor.reason = ""
            self.nav_actor.invalid = 0.0
        if look_spec is not None and (
            self.nav_actor.look_spec.mode != look_spec.mode
            or self.nav_actor.look_spec.look_at_xz != look_spec.look_at_xz
        ):
            self.nav_actor.set_look_spec(look_spec)

    def decide(self, obs9: PublicRoundObservation) -> tuple[tuple[int, ...], dict]:
        is_new_ep = (obs9.episode_id != self.episode)
        if is_new_ep:
            self.episode = obs9.episode_id
            self.proprio.reset()
            self.combat_h = None
            self.prev_rgb_u8 = None
            self.in_combat = False
            self.detect_streak = 0
            self.clear_streak = 0
            self.combat_steps = 0
            self.combat_shots_this_engage = 0
            self.combat_cooldown = 0
            self.combat_engagements = 0
            self.spike_planted_latched = (self.intent.role == "defender_retake")
            self.reached_anchor_once = False
            self.post_plant_steps = 0
            self.search_ring_idx = 0
            self.search_steps_on_wp = 0
            self.hold_scan_step = 0
            self.own_planted_pose_xz = None
            self.last_own_defuse_pose_xz = None
            self._cached_nav_act8 = (0, 0, 0, 4, 4, 0, 0, 0)
            self._cached_nav_dec = None
            self._step_idx = 0
            self._cached_round_out = None
            self.phase = "approach"

            # Set initial public mission goal
            site = self.intent.site
            if self.intent.role == "attacker":
                pt = self.intent.plant_spot_xz or PUBLIC_SITE_CENTERS[site]
                self._set_nav_destination(pt[0], pt[1], LookSpec(mode="auto"))
            elif self.intent.role == "defender_hold":
                anc = self.intent.cover_anchor_xz or PUBLIC_DEFAULT_COVER[site]
                chk = self.intent.watch_choke_xz or PUBLIC_DEFAULT_CHOKE[site]
                self._set_nav_destination(anc[0], anc[1], LookSpec(mode="hold_point", look_at_xz=chk, revision=2))
            else:  # defender_retake
                sc = PUBLIC_SITE_CENTERS[site]
                self._set_nav_destination(sc[0], sc[1], LookSpec(mode="auto"))
        self._step_idx += 1

        prev9 = obs9.previous_action if obs9.previous_action is not None else ROUND_NOOP
        prev8 = prev9[:8]
        prev_interact = float(prev9[8])
        n_sub = max(3, int(round(obs9.dt / 0.05)) * 3)
        exec8 = tuple(tk[:8] for tk in obs9.execution_actions[-n_sub:]) if len(obs9.execution_actions) >= 3 else ()
        if self.prev_rgb_u8 is not None:
            # While holding interact (prev_interact == 1), engine suppresses movement keys
            eff8 = (0, 0, prev8[2], prev8[3], prev8[4], 0, 0, 0) if prev_interact > 0.5 else prev8
            self.proprio.step_action(eff8, dt=obs9.dt, sub_ticks=exec8 if prev_interact < 0.5 else ())

        rgb_curr = np.array(obs9.rgb, copy=True)
        rgb_prev = rgb_curr if self.prev_rgb_u8 is None else self.prev_rgb_u8
        prop_vec = self.proprio.features(prev8, rgb_curr)
        est_spd = float(np.linalg.norm(self.proprio.vel_body))

        role_idx = self.ROLE_MAP[self.intent.role]
        sc_cur = PUBLIC_SITE_CENTERS[self.intent.site]
        far_from_spike = (
            self._cached_round_out is not None
            and (
                self.intent.role == "defender_hold"
                or (
                    self.intent.role == "defender_retake"
                    and self._cached_nav_dec is not None
                    and self._cached_nav_dec["pose"]["valid"]
                    and math.hypot(self._cached_nav_dec["pose"]["x"] - sc_cur[0], self._cached_nav_dec["pose"]["z"] - sc_cur[1]) > 9.5
                )
            )
        )
        run_round_now = (not far_from_spike) or (self._step_idx % 4 == 1)

        with torch.inference_mode():
            rc_t = torch.from_numpy(rgb_curr).to(self.device).permute(2, 0, 1)[None, None]
            rp_t = torch.from_numpy(rgb_prev).to(self.device).permute(2, 0, 1)[None, None]
            pr_t = torch.from_numpy(prop_vec).to(self.device)[None, None]
            cout = self.model.combat_net.forward_sequence(rc_t, rp_t, pr_t, h_state=self.combat_h)
            self.combat_h = cout["h_state"]
            pres_prob = float(torch.sigmoid(cout["presence_logit"][0, 0].float()).cpu().item())
            ontgt_prob = float(torch.sigmoid(cout["on_target_logit"][0, 0].float()).cpu().item())
            c_chosen7 = cout["chosen7"][0, 0].cpu().tolist()
            fire_prob = float(F.softmax(cout["logits"][5][0, 0].float(), dim=-1)[1].cpu().item())

            if run_round_now:
                rout = self.model.round_net(
                    rc_t[:, 0],
                    torch.tensor([role_idx], dtype=torch.long, device=self.device),
                    torch.tensor([pres_prob], dtype=torch.float32, device=self.device),
                    torch.tensor([min(est_spd / 5.4, 1.5)], dtype=torch.float32, device=self.device),
                    torch.tensor([prev_interact], dtype=torch.float32, device=self.device),
                )
                hud_p = rout["hud_probs"][0].float().cpu().numpy()
                sp_vis_prob = float(torch.sigmoid(rout["spike_vis_logit"][0].float()).cpu().item())
                sp_dyaw, sp_dist = [float(v) for v in rout["spike_geom"][0].float().cpu().tolist()]
                int_probs = F.softmax(rout["interact_logits"][0].float(), dim=-1).cpu().numpy()
                self._cached_round_out = (hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs)
            else:
                hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs = self._cached_round_out

        self.prev_rgb_u8 = rgb_curr

        hud_planted_p = float(hud_p[1])
        hud_in_plant_p = float(hud_p[2])
        hud_in_defuse_p = float(hud_p[3])
        hud_interacting_p = float(hud_p[4])
        hud_prog_est = float(hud_p[5])
        if hud_planted_p >= 0.72:
            self.spike_planted_latched = True

        # 1. Highest-Priority Visual Combat Takeover, Mid-Plant/Defuse Interrupt, & Anti-Phantom Refractory Advance!
        if pres_prob >= 0.72:
            self.detect_streak += 1
        else:
            self.detect_streak = 0

        under_fire_interrupt = (prev_interact > 0.5 and float(prop_vec[21]) > 0.85 and pres_prob >= 0.40)
        if under_fire_interrupt:
            self.combat_cooldown = 0
        elif self.combat_cooldown > 0:
            self.combat_cooldown -= 1

        if not self.in_combat:
            if self.combat_cooldown == 0 and (pres_prob >= 0.85 or self.detect_streak >= 2 or under_fire_interrupt):
                self.in_combat = True
                self.clear_streak = 0
                self.combat_steps = 0
                self.combat_shots_this_engage = 0
                self.combat_engagements += 1
        else:
            if pres_prob < 0.38:
                self.clear_streak += 1
                if self.clear_streak >= 3:
                    self.in_combat = False
                    self.nav_actor._cached_subgoal = None
                    self.nav_actor._gaze_turn_latch_sign = 0
            else:
                self.clear_streak = 0
                # Zero-privilege anti-phantom refractory window: if locked >1.8s with 0 clean shots (static red wall/bracket)
                # or >2.8s at one spot, advance along route for 1.0s to clear corner / move past phantom texture!
                if (self.combat_steps >= 36 and self.combat_shots_this_engage == 0) or self.combat_steps >= 56:
                    self.in_combat = False
                    self.combat_cooldown = 22
                    self.detect_streak = 0
                    self.nav_actor._cached_subgoal = None
                    self.nav_actor._gaze_turn_latch_sign = 0

        obs8 = obs9.to_8d_public_obs()
        if self.in_combat or prev_interact > 0.5 or self.phase in ("planting", "defusing", "holding_angle"):
            self.nav_actor.idle = 0.0

        # Sub-12ms realtime fast-path: skip heavy v23 RGB/ConvLSTM pass on stationary combat frames where nav_act8 is unused!
        need_peel_nav = self.in_combat and ((self.combat_steps + 1) % 12 in (10, 11))
        if is_new_ep or self._cached_nav_dec is None or (not self.in_combat) or need_peel_nav:
            nav_act8, nav_dec = self.nav_actor.decide(obs8)
            self._cached_nav_act8 = nav_act8
            self._cached_nav_dec = nav_dec
        else:
            self.nav_actor.order.accept(obs8)
            nav_act8 = self._cached_nav_act8
            nav_dec = self._cached_nav_dec
        pose = nav_dec["pose"]

        # 2. If in active visual combat -> release interact (0) immediately & execute counter-strafe + aim + burst fire!
        if self.in_combat:
            self.combat_steps += 1
            self.phase = "combat_interrupt" if prev_interact > 0.5 else "combat_engage"
            if (self.combat_steps % 12) in (10, 11) and (nav_act8[0] != 0 or nav_act8[1] != 0):
                act9 = tactical_round_action_9d((
                    nav_act8[0], nav_act8[1], 0, int(c_chosen7[3]), int(c_chosen7[4]), 0, 0, 0, 0,
                ))
            else:
                want_fire = 1 if (self.combat_steps >= 2 and pres_prob >= 0.85 and ontgt_prob >= 0.57 and (c_chosen7[5] == 1 or (ontgt_prob >= 0.75 and fire_prob >= 0.45))) else 0
                fwd_c, stf_c, mod_c = int(c_chosen7[0]), int(c_chosen7[1]), int(c_chosen7[2])
                if est_spd > ProprioCombatTracker.ACCURATE_MAX * 1.02:
                    want_fire = 0
                    cf, cs = self.proprio.RecommendedCounterStrafe()
                    if fwd_c == prev8[0] and prev8[0] != 0:
                        fwd_c = cf
                    if stf_c == prev8[1] and prev8[1] != 0:
                        stf_c = cs
                if self.proprio.recoil_heat >= 2.35 and self.proprio.burst_shots >= 4:
                    want_fire = 0
                if want_fire == 1 and self.proprio.reload_timer <= 0.0:
                    self.combat_shots_this_engage += 1

                act9 = tactical_round_action_9d((
                    fwd_c, stf_c, mod_c, int(c_chosen7[3]), int(c_chosen7[4]), 0, want_fire,
                    int(c_chosen7[6]) if want_fire == 0 else 0,
                    0,  # ALWAYS release interact during combat!
                ))
            return act9, {
                **nav_dec,
                "controller": "independent-tactical-round-v25",
                "phase": self.phase,
                "enemy_prob": round(pres_prob, 4),
                "spike_vis_prob": round(sp_vis_prob, 4),
                "hud_probs": [round(float(x), 3) for x in hud_p],
                "predicted_action": act9,
            }

        # 3. Role-Specific Round Orchestration ( strictly driven by visual HUD + visual SpikeFx + public pose )
        site = self.intent.site
        pitch_level_bin = discrete_yaw_bin_for_error(-self.proprio.pitch_deg) if abs(self.proprio.pitch_deg) > 0.20 else 4

        if self.intent.role == "attacker":
            if not self.spike_planted_latched:
                # Phase A1: Approach site -> Once HUD confirms `in_plant_zone`, brake & hold interact=1!
                want_plant = (hud_in_plant_p >= 0.55 or hud_interacting_p >= 0.55) and (float(int_probs[1]) >= 0.35 or hud_in_plant_p >= 0.65)
                if want_plant:
                    self.phase = "planting"
                    if pose["valid"] and (hud_in_plant_p >= 0.68 or hud_interacting_p >= 0.68):
                        self.own_planted_pose_xz = (float(pose["x"]), float(pose["z"]))
                    if est_spd > 1.25 and hud_interacting_p < 0.50:
                        cf, cs = self.proprio.RecommendedCounterStrafe()
                        act9 = tactical_round_action_9d((cf, cs, 0, 4, pitch_level_bin, 0, 0, 0, 0))
                    else:
                        act9 = tactical_round_action_9d((0, 0, 0, 4, pitch_level_bin, 0, 0, 0, 1))
                else:
                    self.phase = "attacker_approach"
                    pt = self.intent.plant_spot_xz or PUBLIC_SITE_CENTERS[site]
                    self._set_nav_destination(pt[0], pt[1], LookSpec(mode="auto"))
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))
            else:
                # Phase A2: Spike is planted! Hold cover anchor briefly, then actively check planted Spike & site perimeter!
                self.post_plant_steps += 1
                cov = self.intent.cover_anchor_xz or PUBLIC_DEFAULT_COVER[site]
                chk = self.intent.watch_choke_xz or PUBLIC_DEFAULT_CHOKE[site]
                pt = self.own_planted_pose_xz or self.intent.plant_spot_xz or PUBLIC_SITE_CENTERS[site]
                if pose["valid"] and math.hypot(pose["x"] - cov[0], pose["z"] - cov[1]) <= 1.05:
                    self.reached_anchor_once = True

                if self.reached_anchor_once and self.hold_scan_step < 55:
                    self.phase = "holding_angle"
                    self.nav_actor.idle = 0.0
                    self.hold_scan_step += 1
                    scan_off = 18.0 * math.sin(self.hold_scan_step * 0.12)
                    brg = math.degrees(math.atan2(chk[0] - pose["x"], -(chk[1] - pose["z"]))) + scan_off
                    ybin = discrete_yaw_bin_for_error(wrap_deg(brg - pose["yaw"]))
                    want_rel = 1 if (self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0) else 0
                    act9 = tactical_round_action_9d((0, 0, 0, ybin, pitch_level_bin, 0, 0, want_rel, 0))
                elif not self.reached_anchor_once and self.post_plant_steps < 100:
                    self.phase = "post_plant_reposition"
                    self._set_nav_destination(cov[0], cov[1], LookSpec(mode="hold_point", look_at_xz=chk, revision=3))
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))
                else:
                    # Active Post-Plant Bomb-Check Swing: clear blind spots behind A-Hut / Site B Pillar around planted Spike!
                    self.phase = "post_plant_spike_check"
                    patrol = [pt, *PUBLIC_SITE_SEARCH_RING[site]]
                    wp = patrol[self.search_ring_idx % len(patrol)]
                    self.search_steps_on_wp += 1
                    if (pose["valid"] and math.hypot(pose["x"] - wp[0], pose["z"] - wp[1]) <= 1.20) or self.search_steps_on_wp >= 50:
                        self.search_ring_idx = (self.search_ring_idx + 1) % len(patrol)
                        self.search_steps_on_wp = 0
                        wp = patrol[self.search_ring_idx]
                    self._set_nav_destination(wp[0], wp[1], LookSpec(mode="auto"))
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))

        elif self.intent.role == "defender_hold":
            anc = self.intent.cover_anchor_xz or PUBLIC_DEFAULT_COVER[site]
            chk = self.intent.watch_choke_xz or PUBLIC_DEFAULT_CHOKE[site]
            if pose["valid"] and math.hypot(pose["x"] - anc[0], pose["z"] - anc[1]) <= 1.15:
                self.reached_anchor_once = True

            if not self.reached_anchor_once:
                self.phase = "defender_rotate_to_anchor"
                self._set_nav_destination(anc[0], anc[1], LookSpec(mode="hold_point", look_at_xz=chk, revision=2))
                act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))
            elif self.hold_scan_step < 36:
                self.phase = "holding_angle"
                self.nav_actor.idle = 0.0
                self.hold_scan_step += 1
                scan_off = 16.0 * math.sin(self.hold_scan_step * 0.12)
                brg = math.degrees(math.atan2(chk[0] - pose["x"], -(chk[1] - pose["z"]))) + scan_off
                ybin = discrete_yaw_bin_for_error(wrap_deg(brg - pose["yaw"]))
                want_rel = 1 if (self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0) else 0
                act9 = tactical_round_action_9d((0, 0, 0, ybin, pitch_level_bin, 0, 0, want_rel, 0))
            else:
                # Active Defensive Site-Clear Patrol: swing around A-Hut / Site B Central Pillar to uncover & eliminate site attackers!
                self.phase = "defender_active_site_patrol"
                ring = PUBLIC_SITE_SEARCH_RING[site]
                wp = ring[self.search_ring_idx % len(ring)]
                self.search_steps_on_wp += 1
                if (pose["valid"] and math.hypot(pose["x"] - wp[0], pose["z"] - wp[1]) <= 1.20) or self.search_steps_on_wp >= 45:
                    self.search_ring_idx = (self.search_ring_idx + 1) % len(ring)
                    self.search_steps_on_wp = 0
                    wp = ring[self.search_ring_idx]
                self._set_nav_destination(wp[0], wp[1], LookSpec(mode="auto"))
                act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))

        else:
            # Role: defender_retake (Cross-map retake -> clear guards -> visually locate glowing 3D SpikeFx -> hold defuse & recover from interrupts!)
            want_defuse = (hud_in_defuse_p >= 0.52 or hud_interacting_p >= 0.52) and (float(int_probs[1]) >= 0.30 or hud_in_defuse_p >= 0.62)
            if want_defuse:
                self.phase = "defusing"
                if pose["valid"] and (hud_in_defuse_p >= 0.70 or hud_interacting_p >= 0.70):
                    self.last_own_defuse_pose_xz = (float(pose["x"]), float(pose["z"]))
                if est_spd > 1.25 and hud_interacting_p < 0.50:
                    cf, cs = self.proprio.RecommendedCounterStrafe()
                    act9 = tactical_round_action_9d((cf, cs, 0, 4, pitch_level_bin, 0, 0, 0, 0))
                else:
                    act9 = tactical_round_action_9d((0, 0, 0, 4, pitch_level_bin, 0, 0, 0, 1))
            elif self.last_own_defuse_pose_xz is not None and (
                not pose["valid"] or math.hypot(pose["x"] - self.last_own_defuse_pose_xz[0], pose["z"] - self.last_own_defuse_pose_xz[1]) > 0.50
            ):
                # Return directly to own remembered defuse stance after mid-defuse combat interrupt!
                self.phase = "resume_defuse_spot"
                dp = self.last_own_defuse_pose_xz
                self._set_nav_destination(dp[0], dp[1], LookSpec(mode="auto"))
                pbin = discrete_yaw_bin_for_error(-14.0 - self.proprio.pitch_deg)
                act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pbin, 0, 0, 0, 0))
            else:
                if self.last_own_defuse_pose_xz is not None and pose["valid"]:
                    # Reached remembered stance edge without defuse HUD lighting up -> release latch so visual Spike approach closes the final 0.3m!
                    self.last_own_defuse_pose_xz = None
                sc = PUBLIC_SITE_CENTERS[site]
                near_site = pose["valid"] and math.hypot(pose["x"] - sc[0], pose["z"] - sc[1]) <= 8.2
                if near_site and sp_vis_prob >= 0.58 and sp_dist <= 9.5:
                    # Pure-visual 3D Spike approach: steer directly toward visually detected glowing Spike canister on floor!
                    self.phase = "visual_spike_approach"
                    ybin = discrete_yaw_bin_for_error(sp_dyaw)
                    # Tilt camera -16..-20 deg so floor Spike remains inside unmasked 3D viewport down to <1.3m while keeping enemy heads visible!
                    des_pitch = -19.0 if sp_dist < 3.4 else -13.0
                    pbin = discrete_yaw_bin_for_error(des_pitch - self.proprio.pitch_deg)
                    fwd_cmd = 1 if abs(sp_dyaw) < 42.0 else 0
                    stf_cmd = 2 if (abs(sp_dyaw) >= 42.0 and sp_dyaw > 0) else (1 if abs(sp_dyaw) >= 42.0 else 0)
                    walk_cmd = 1 if sp_dist < 2.3 else 0
                    act9 = tactical_round_action_9d((fwd_cmd, stf_cmd, walk_cmd, ybin, pbin, 0, 0, 0, 0))
                elif near_site:
                    # Visual search ring around central site cover with -14 deg floor-and-horizon gaze until 3D Spike enters line-of-sight!
                    self.phase = "visual_site_search"
                    ring = PUBLIC_SITE_SEARCH_RING[site]
                    wp = ring[self.search_ring_idx % len(ring)]
                    self.search_steps_on_wp += 1
                    if (pose["valid"] and math.hypot(pose["x"] - wp[0], pose["z"] - wp[1]) <= 1.15) or self.search_steps_on_wp >= 45:
                        self.search_ring_idx = (self.search_ring_idx + 1) % len(ring)
                        self.search_steps_on_wp = 0
                        wp = ring[self.search_ring_idx]
                    self._set_nav_destination(wp[0], wp[1], LookSpec(mode="hold_point", look_at_xz=sc, revision=10 + self.search_ring_idx))
                    pbin = discrete_yaw_bin_for_error(-14.0 - self.proprio.pitch_deg)
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pbin, 0, 0, 0, 0))
                else:
                    self.phase = "retake_cross_map"
                    self._set_nav_destination(sc[0], sc[1], LookSpec(mode="auto"))
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))

        return act9, {
            **nav_dec,
            "controller": "independent-tactical-round-v25",
            "phase": self.phase,
            "role": self.intent.role,
            "site": self.intent.site,
            "enemy_prob": round(pres_prob, 4),
            "spike_vis_prob": round(sp_vis_prob, 4),
            "spike_dyaw_dist": [round(sp_dyaw, 2), round(sp_dist, 2)],
            "hud_probs": [round(float(x), 3) for x in hud_p],
            "hud_progress_est": round(hud_prog_est, 3),
            "predicted_action": act9,
        }


def save_hierarchical_v25_checkpoint(
    path: str | Path,
    model: HierarchicalTacticalRoundPolicyV25,
    v24_ckpt_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V25_SCHEMA,
        "observation": ROUND_OBS_VERSION,
        "hud": HUD,
        "seed": int(model.seed),
        "v23_base": v24_ckpt_dict["v23_base"],
        "combat_net": {k: v.detach().cpu() for k, v in model.combat_net.state_dict().items()},
        "round_net": {k: v.detach().cpu() for k, v in model.round_net.state_dict().items()},
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_hierarchical_v25_policy(
    path: str | Path, expected_sha: str | None = None, device: str = "cpu"
) -> HierarchicalTacticalRoundPolicyV25:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v25 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V25_SCHEMA or saved.get("observation") != ROUND_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v25 checkpoint protocol")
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
    cnet = VisualCombatControllerNet()
    cnet.load_state_dict(saved["combat_net"], strict=True)
    model = HierarchicalTacticalRoundPolicyV25(nav_v23, cnet, seed=int(saved["seed"]))
    model.round_net.load_state_dict(saved["round_net"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model
