"""Stage v30 Fixed-Hero Tactical Utility, Anti-Flash Spinal Reflex & Autonomous BO24 Full-Match Policy
(`navigation-tactical-utility-match-lotus-v30`, Public Contract `tactical-utility-match-public-v1`, 11D Action Space).

Architectural Blueprint (Isomorphic with `docs/research/v30-three-layer-utility-architecture-20261217.md`):
===========================================================================================================
0. Shared Pure-Screen Perception & Proprioception Base (`PureScreenUtilityPerceptionBase`):
   - Strictly `0` privileged coordinates, `0` enemy/spike truth, `0` external `RoundTaskIntent` injection (`spotted=null`).
   - `AutonomousUtilityMatchHudNet`: 8 non-overlapping `280x150` HUD subcrops decoding scoreboard, phase, alive pips,
     credits, weapon, shield, spike status, AND bottom `C / Q / E(x2)` ability charges + `ability_in_hand` cast strip.
   - `FirstPersonVisualUtilityDetector` + `VisualUtilityPerceptionNet`: pure 3D viewport (`[20:130, :]`) detection of
     incoming enemy `FlashOrb` (HDR white-cyan core + electric-cyan additive halo), volumetric `SmokeVolume`, and ground `Molly`.
   - `PublicMinimapTeamTracker` + `KinematicMinimapPoseFilter` + `ProprioCombatTrackerV28`.

1. Layer 1 (Top Layer) · Macro Strategy Brain (`Layer1MacroStrategyBrain` + `MacroUtilityCommanderNet`):
   - Event/second-scale tactical commander: cross-map rotations/retakes, squad-follow & dropped-Spike takeover,
     tactical rifle save, Weapon-First Economy + Surplus Utility Shop (`compute_optimal_v30_economy_and_utility_buy`),
     and High-Level Utility Trigger Intents (`WHEN` & `WHICH` ability: Smoke Crossfire / Curveball Entry / Post-Plant Molly /
     Defense Choke Smoke-Molly / Retake Smoke-Defuse & Curveball).

2. Layer 2 (Middle Layer) · Spatial, Gaze & Lineup Safety Planner (`Layer2SpatialLineupSafetyPlanner`):
   - Owns `GlobalTopologicalSubgoalNetV2` (`0` runtime A*) & `PublicShadowMapClearer` ("近大远小" 2D shadow pie-slicing).
   - Enforces Three Hard Geometric & Safety Gates on every Layer-1 utility request:
     * Gate L2-A (Safe Cover & Live-Threat Veto): immediately vetoes/aborts utility equip if any enemy is visible or player
       is under fire (`0` open-sightline utility deaths).
     * Gate L2-B (Public-Map Ballistic & Corner-Tangent Solver): solves Smoke landing pitch, Molly `v=19.5 m/s` parabola,
       and simulates Left vs Right `Curveball` `0.60s` curved trajectories on the public `160x160` Lotus wall grid.
     * Gate L2-C (Zero-Team-Flash & Zero-Team-Molly Hard Veto): vetoes any `Curveball` whose predicted `0.60s` pop point
       has 2D LOS to self front-FOV or any alive teammate, and vetoes any `Molly` within `5.4m` of any alive teammate (`0` team harm).

3. Layer 3 (Bottom Layer) · Motor & Reflex Execution Chassis (`Layer3MotorAndReflexChassis`):
   - Runs at `20Hz` (`50ms`) -> `60Hz` (`16.67ms` `[0.32, 0.36, 0.32]` sub-ticks) via `ContinuousHIDMouseController` & `HumanInputStabilizer`.
   - Micro-Controller ① (`UtilityComboMicroController`, `~0.85-1.15s`): `Safe-Cover Stop & Smooth Lineup Align -> 1-Frame Throw ->
     Instant Primary Gun Re-Equip -> 0.60s Pop-Flash Omnidirectional Wide-Swing & Counter-Strafe Headshot`.
   - Spinal Reflex ② (`VisualAntiFlashReflexController`, `150-200ms`): bypasses Layer 1 & Layer 2 the instant first-person
     vision detects an incoming enemy `FlashOrb`; executes a smooth `60Hz` bell-curve wrist flick (`>115 deg` away in `150-200ms`)
     to evade full blind (`BlindGrade.Dodged`), holds through detonation, and snaps smoothly back to the saved pre-aim angle.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

try:
    from valorant_lab.navigation.observation import HUD, ROI, VERSION, pixels
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from valorant_lab.navigation.hierarchical_v23 import (
        HierarchicalNavigationPolicyV23,
        LookSpec,
        bearing_deg_from_vec,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    from valorant_lab.navigation.hierarchical_v24 import (
        ProprioCombatTracker,
        VisualCombatControllerNet,
    )
    from valorant_lab.navigation.hierarchical_v25 import (
        PUBLIC_DEFAULT_CHOKE,
        PUBLIC_DEFAULT_COVER,
        PUBLIC_SITE_CENTERS,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
    )
    from valorant_lab.navigation.hierarchical_v28_smooth import (
        ContinuousHIDMouseController,
        HIDMousePacket,
        HierarchicalTacticalSmoothPPOPolicyV28,
        PublicShadowMapClearer,
        TacticalDuelActorCriticNetV28,
        extract_executed_continuous_look_from_lockstep,
    )
    from valorant_lab.navigation.hierarchical_v29_match import (
        CREDITS_BRACKET_MINS,
        HIER_V29_SCHEMA,
        MACRO_MODE_NAMES,
        PHASE_NAMES,
        PUBLIC_ATTACK_BARRIER_STAGE,
        PUBLIC_ATTACK_POSTPLANT_COVER,
        PUBLIC_ATTACK_POSTPLANT_SOLO_COVER_B,
        PUBLIC_ATTACK_POSTPLANT_WATCH,
        PUBLIC_DEFENSE_COMPLEMENT_ANCHORS,
        PUBLIC_SAVE_RETREAT_ANCHORS,
        SHIELD_NAMES,
        SIDE_NAMES,
        SPIKE_HUD_NAMES,
        WEAPON_NAMES,
        AutonomousMatchHudNet,
        DecodedMatchScreenState,
        HierarchicalAutonomousMatchActorV29,
        HierarchicalAutonomousMatchPolicyV29,
        PublicMatchObservation,
        PublicMinimapTeamTracker,
        credits_to_bracket,
    )
except ImportError:
    from valorant_lab.navigation.observation import HUD, ROI, VERSION, pixels
    from valorant_lab.navigation.task import GoalSpec, NavigationTask
    from hierarchical_v23 import (
        HierarchicalNavigationPolicyV23,
        LookSpec,
        bearing_deg_from_vec,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    from hierarchical_v24 import (
        ProprioCombatTracker,
        VisualCombatControllerNet,
    )
    from hierarchical_v25 import (
        PUBLIC_DEFAULT_CHOKE,
        PUBLIC_DEFAULT_COVER,
        PUBLIC_SITE_CENTERS,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
    )
    from hierarchical_v28_smooth import (
        ContinuousHIDMouseController,
        HIDMousePacket,
        HierarchicalTacticalSmoothPPOPolicyV28,
        PublicShadowMapClearer,
        TacticalDuelActorCriticNetV28,
        extract_executed_continuous_look_from_lockstep,
    )
    from hierarchical_v29_match import (
        CREDITS_BRACKET_MINS,
        HIER_V29_SCHEMA,
        MACRO_MODE_NAMES,
        PHASE_NAMES,
        PUBLIC_ATTACK_BARRIER_STAGE,
        PUBLIC_ATTACK_POSTPLANT_COVER,
        PUBLIC_ATTACK_POSTPLANT_SOLO_COVER_B,
        PUBLIC_ATTACK_POSTPLANT_WATCH,
        PUBLIC_DEFENSE_COMPLEMENT_ANCHORS,
        PUBLIC_SAVE_RETREAT_ANCHORS,
        SHIELD_NAMES,
        SIDE_NAMES,
        SPIKE_HUD_NAMES,
        WEAPON_NAMES,
        AutonomousMatchHudNet,
        DecodedMatchScreenState,
        HierarchicalAutonomousMatchActorV29,
        HierarchicalAutonomousMatchPolicyV29,
        PublicMatchObservation,
        PublicMinimapTeamTracker,
        credits_to_bracket,
    )

HIER_V30_SCHEMA = "navigation-tactical-utility-match-lotus-v30"
UTILITY_MATCH_OBS_VERSION = "tactical-utility-match-public-v1"
UTILITY_MATCH_ACTION_SIZES = (3, 3, 3, 9, 9, 2, 2, 2, 2, 9, 5)
UTILITY_MATCH_NOOP = (0, 0, 0, 4, 4, 0, 0, 0, 0, 0, 0)

BUY_V30_NAMES = (
    "none",
    "light_shield",
    "heavy_shield",
    "sheriff",
    "spectre",
    "vandal",
    "buy_smoke_c",
    "buy_molly_q",
    "buy_flash_e",
)
UTILITY_SLOT_NAMES = (
    "gun_ready",
    "cast_smoke_c",
    "cast_curveball_left_e",
    "cast_curveball_right_e",
    "cast_molly_q",
)
UTILITY_INTENT_NAMES = (
    "intent_none",
    "intent_smoke_crossfire",
    "intent_curveball_entry",
    "intent_molly_postplant",
    "intent_smoke_choke_or_defuse",
    "intent_molly_stall",
    "intent_curveball_retake",
)

# Public static Lotus tactical utility target landmarks (100% verified walkable interior on visible_full.json & static_full.json, 0 enemy truth!)
PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS = {
    "A": (6.60, 0.80),      # North-East Site-A CT Back-Site lane smoke (>4.7m clear of (3.8, 4.6) post-plant cover -> 0 own-smoke fog!)
    "B": (-40.20, 18.20),   # Deep East B-Link crossfire smoke (>6.6m behind (-46.8, 18.6) plant spot -> 0 SeeThrough ambush!)
}
PUBLIC_RETAKE_CROSSFIRE_SMOKE_TARGETS = {
    "A": (6.60, 0.80),      # North-East Site-A CT Back-Site lane smoke (>8.8m clear of (-1.2, 5.0) SpikeFx while 100% blocking CT lane!)
    "B": (-40.20, 18.20),   # Deep East B-Link smoke (>7.2m clear of (-47.4, 19.0) SpikeFx so Spike stays 100% visible!)
}
PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS = {
    "A": (-14.20, 8.80),    # Blocks West A-Main choke doorway sightline!
    "B": (-56.60, 19.20),   # Blocks West B-Main choke doorway sightline!
}
PUBLIC_DEFENSE_EXTERIOR_MOLLY_TARGETS = {
    "A": (-13.20, 6.00),    # Unobstructed West A-Main choke entry neck (>14m outside friendly Site-A anchor, 0 friendly burn risk!)
    "B": (-56.80, 19.40),   # Unobstructed West B-Main choke doorway (>11m outside friendly Site-B anchor, 0 friendly burn risk!)
}
PUBLIC_CORNER_POCKET_HINTS = {
    "A": (-8.40, 6.80),     # Public A-Main 90-degree blind alcove right behind the z=8..11 central choke pillar
    "B": (-52.40, 19.00),   # Public B-Main 90-degree blind alcove right behind the z=20 south choke wall
}
PUBLIC_POSTPLANT_DEFAULT_SPIKE_ZONES = {
    "A_from_east": (-1.10, 5.30),  # Covers (-1.4, 5.4) Spike zone (0.32m < 3.4m) while keeping (3.8, 4.6) East cover 4.95m safe!
    "A_from_west": (3.80, 4.60),
    "B_from_east": (-47.65, 19.00),
    "B_from_west": (-44.60, 18.60),
}

MACRO_V30_STATE_DIM = 60


def tactical_utility_match_action_11d(values) -> tuple[int, ...]:
    vals = tuple(int(v) for v in values)
    if len(vals) != 11 or any(not (0 <= v < n) for v, n in zip(vals, UTILITY_MATCH_ACTION_SIZES)):
        raise ValueError(f"Invalid 11D tactical utility match action: {vals}")
    return vals


@dataclass(frozen=True, slots=True)
class PublicUtilityMatchObservation:
    """Zero-privilege, zero-external-intent 11D player screen observation (`tactical-utility-match-public-v1`)."""
    episode_id: str
    frame_id: int
    capture_time: float
    dt: float
    rgb: np.ndarray        # (150, 280, 3) uint8
    minimap: np.ndarray    # (224, 224, 3) uint8 (enemies strictly spotted=null)
    hud: str = HUD
    previous_action: tuple[int, ...] | None = None
    execution_actions: tuple[tuple[int, ...], ...] = ()

    def to_10d_match_obs(self) -> PublicMatchObservation:
        prev10 = self.previous_action[:10] if self.previous_action is not None else None
        exec10 = tuple(a[:10] for a in self.execution_actions)
        # Neutralize the fixed v30 utility bar widget rectangle [134:149, 82:125] with HUD background slate (20, 22, 26)
        # so legacy frozen v25 `round_net.bot_hud_net([110:150, 80:200])` sees the exact 10D HUD layout it was trained on!
        rgb_clean10 = np.array(self.rgb, copy=True)
        rgb_clean10[134:149, 82:125] = (20, 22, 26)
        return PublicMatchObservation(
            episode_id=self.episode_id,
            frame_id=self.frame_id,
            capture_time=self.capture_time,
            dt=self.dt,
            rgb=rgb_clean10,
            minimap=self.minimap,
            hud=self.hud,
            previous_action=prev10,
            execution_actions=exec10,
        )

    def to_9d_round_obs(self, clean_minimap: np.ndarray | None = None) -> PublicRoundObservation:
        prev9 = self.previous_action[:9] if self.previous_action is not None else None
        exec9 = tuple(a[:9] for a in self.execution_actions)
        return PublicRoundObservation(
            episode_id=self.episode_id,
            frame_id=self.frame_id,
            capture_time=self.capture_time,
            dt=self.dt,
            rgb=self.rgb,
            minimap=self.minimap if clean_minimap is None else clean_minimap,
            hud=self.hud,
            previous_action=prev9,
            execution_actions=exec9,
        )


def public_utility_match_from_response(
    response: dict,
    previous_exec: dict | None = None,
) -> PublicUtilityMatchObservation:
    """Construct `PublicUtilityMatchObservation` strictly from public pixels; strips `info`, `view`, `diagnostic`, `diagnostic_60hz`."""
    nav = response.get("nav")
    if not isinstance(nav, dict) or nav.get("hud") != HUD:
        raise ValueError("Missing normal minimap utility match observation")
    rgb = pixels(response["rgb"], 280, 150)
    mm = pixels(nav["rgb"], 224, 224)
    if previous_exec is None:
        return PublicUtilityMatchObservation(
            episode_id=str(nav["episode_id"]),
            frame_id=int(nav["frame_id"]),
            capture_time=float(nav["capture_time"]),
            dt=0.05,
            rgb=rgb,
            minimap=mm,
            hud=str(nav["hud"]),
            previous_action=UTILITY_MATCH_NOOP,
        )
    ticks = tuple(
        tactical_utility_match_action_11d(t["action"] if isinstance(t, dict) else t)
        for t in previous_exec["ticks"]
    )
    return PublicUtilityMatchObservation(
        episode_id=str(nav["episode_id"]),
        frame_id=int(nav["frame_id"]),
        capture_time=float(nav["capture_time"]),
        dt=0.05 * max(1, len(ticks) // 3),
        rgb=rgb,
        minimap=mm,
        hud=str(nav["hud"]),
        previous_action=tactical_utility_match_action_11d(previous_exec["canonical"]),
        execution_actions=ticks,
    )


def lockstep_utility_match_execution(
    response: dict,
    before_response: dict,
    submitted_11d: tuple[int, ...],
) -> dict:
    """Extract own executed 11D action & sub-tick sequence from lockstep receipt (never reads privileged info)."""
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
        raise ValueError("Missing/reordered/cross-reset 11D utility match execution window")
    ticks = [tactical_utility_match_action_11d(row["action"]) for row in events]
    req = tactical_utility_match_action_11d(submitted_11d)
    if ticks[0] != req:
        raise ValueError(f"Planned 11D action {req} differs from actual tick 0 execution {ticks[0]}")
    return {
        "canonical": req,
        "ticks": ticks,
        "from_tick": begin,
        "to_tick": end,
    }


def factual_utility_match_actions_11d(frame: dict) -> tuple[tuple[int, ...] | None, tuple[tuple[int, ...], ...]]:
    from valorant_lab.sequence.realtime_client import IncompleteExecutionHistory

    actions = tuple(tactical_utility_match_action_11d(e["action"]) for e in frame["history"])
    tick = frame["tick"]
    if tick == 0:
        return UTILITY_MATCH_NOOP, actions
    window = [h for h in frame["history"] if tick - 3 <= h["tick"] < tick]
    if tick % 3 or [h["tick"] for h in window] != list(range(tick - 3, tick)):
        raise IncompleteExecutionHistory("Previous three physical ticks are unavailable")
    w_acts = [tactical_utility_match_action_11d(h["action"]) for h in window]
    if all(a == UTILITY_MATCH_NOOP for a in w_acts):
        return UTILITY_MATCH_NOOP, actions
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
        raise IncompleteExecutionHistory("Incomplete 11D realtime execution history")
    expired = [
        e for e in window
        if e["disposition"] == "expired_slot" and e.get("cancellation") == "deadline_after_partial_execution"
    ]
    if len(expired) != 1:
        raise IncompleteExecutionHistory("Mixed 11D execution window without audited partial deadline cancellation")
    return None, actions


def public_utility_match_from_realtime(frame: dict, previous: dict | None = None) -> PublicUtilityMatchObservation:
    from valorant_lab.sequence.realtime_client import observed_execution_windows

    nav = frame["nav"]
    if (
        nav["version"] != VERSION or nav["hud"] != HUD or tuple(nav["roi"]) != ROI
        or nav["width"] != 224 or nav["height"] != 224 or nav["episode_id"] != frame["episode"]
        or nav["frame_id"] != frame["observation"] or nav["capture_time"] != frame["capture_wall"]
    ):
        raise ValueError("RGB/minimap are not one identified 11D realtime render")
    windows = 1 if previous is None else observed_execution_windows(previous, frame)
    action, actions = factual_utility_match_actions_11d(frame)
    return PublicUtilityMatchObservation(
        episode_id=frame["episode"],
        frame_id=frame["epoch"] * 1_000_000 + frame["observation"],
        capture_time=frame["capture_wall"],
        dt=0.05 * windows,
        rgb=frame["rgb_array"],
        minimap=pixels(nav["rgb"], 224, 224),
        hud=HUD,
        previous_action=action,
        execution_actions=actions,
    )


def append_utility_match_pause_history(frame: dict, history: list, reply: dict):
    noop11 = list(UTILITY_MATCH_NOOP)
    closure = reply.get("closure") or {}
    stopped = closure.get("reason") == "controller_pause"
    if (
        closure.get("schema") != "realtime-closure-v1"
        or (closure.get("epoch"), closure.get("episode")) != (frame["epoch"], frame["episode"])
        or (stopped and (closure.get("running") is not False or closure.get("reset_required") is not True))
        or closure.get("held_action") != noop11
        or closure.get("reason") not in ("controller_pause", "controller_cancel")
        or closure.get("history_complete") is not True
        or closure.get("history_from_tick") != frame["tick"]
        or closure.get("history_to_tick") != closure.get("final_tick")
    ):
        raise ValueError("Missing/inconsistent 11D engine stop acknowledgement")
    tail = closure.get("history", [])
    if [e["tick"] for e in tail] != list(range(frame["tick"], closure["final_tick"])):
        raise ValueError("11D stop acknowledgement lost physical ticks")
    combined = [*history, *tail]
    if [e["tick"] for e in combined] != list(range(closure["final_tick"])):
        raise ValueError("Cannot fill missing 11D history with a stop acknowledgement")
    return combined, closure


def audit_utility_match_execution(receipts: dict, history: list, *, final_tick: int, terminal: bool, closure: dict | None = None) -> dict:
    import valorant_lab.sequence.realtime_audit as ra
    old_noop = ra.NOOP
    try:
        ra.NOOP = list(UTILITY_MATCH_NOOP)
        return ra.audit_execution(receipts, history, final_tick=final_tick, terminal=terminal, closure=closure)
    finally:
        ra.NOOP = old_noop


# ==============================================================================
# 0. SHARED PURE-SCREEN PERCEPTION & PROPRIOCEPTION BASE
# ==============================================================================

@dataclass
class DecodedUtilityMatchScreenState:
    """Complete pure-pixel HUD state decoded from `280x150` RGB (`0` privileged truth)."""
    side: str
    phase: str
    weapon: str
    shield: str
    credits_bracket: int
    min_credits_est: int
    spike_status: str
    ally_alive: int
    enemy_alive: int
    is_force_round: bool
    spike_critical_lt7s: bool
    smoke_charges: int       # 0..1 (C)
    molly_charges: int       # 0..1 (Q)
    flash_charges: int       # 0..2 (E)
    ability_in_hand: bool    # Magenta cast strip
    probs_vec47: np.ndarray

    def to_v29_screen_state(self) -> DecodedMatchScreenState:
        return DecodedMatchScreenState(
            side=self.side,
            phase=self.phase,
            weapon=self.weapon,
            shield=self.shield,
            credits_bracket=self.credits_bracket,
            min_credits_est=self.min_credits_est,
            spike_status=self.spike_status,
            ally_alive=self.ally_alive,
            enemy_alive=self.enemy_alive,
            is_force_round=self.is_force_round,
            spike_critical_lt7s=self.spike_critical_lt7s,
            probs_vec39=self.probs_vec47[:39],
        )


@dataclass
class VisualFieldUtilityState:
    """First-person `280x150` 3D viewport `[20:130, :]` utility & threat perception (`0` privileged coordinates)."""
    incoming_enemy_flash: bool
    flash_screen_x: float
    flash_yaw_offset_deg: float
    flash_halo_pixels: int
    smoke_ahead_prob: float
    molly_ahead_prob: float
    enemy_crimson_pixels: int
    screen_blind_whiteout: bool


class AutonomousUtilityMatchHudNet(nn.Module):
    """Extends `v29` `AutonomousMatchHudNet` (bit-exact 7 subcrops) with an isolated 8th subcrop
    `img[:, :, 134:148, 82:124]` decoding `C` Smoke (0..1), `Q` Molly (0..1), `E` Curveball (0..2), and `ability_in_hand`."""

    def __init__(self, base_hud_net: AutonomousMatchHudNet | None = None):
        super().__init__()
        self.base_hud = base_hud_net if base_hud_net is not None else AutonomousMatchHudNet()
        self.util_crop_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 12)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 12, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.smoke_charge_head = nn.Linear(48, 2)
        self.molly_charge_head = nn.Linear(48, 2)
        self.flash_charge_head = nn.Linear(48, 3)
        self.in_hand_head = nn.Linear(48, 1)

    def forward(self, rgb_u8_or_f: torch.Tensor) -> dict[str, torch.Tensor]:
        img = rgb_u8_or_f.float() / 255.0 if rgb_u8_or_f.dtype == torch.uint8 else rgb_u8_or_f.float()
        base_out = self.base_hud(img)
        uh = self.util_crop_net(img[:, :, 134:148, 82:124])
        return {
            **base_out,
            "util_emb": uh,
            "smoke_charge_logits": self.smoke_charge_head(uh),
            "molly_charge_logits": self.molly_charge_head(uh),
            "flash_charge_logits": self.flash_charge_head(uh),
            "in_hand_logit": self.in_hand_head(uh),
        }


class VisualUtilityPerceptionNet(nn.Module):
    """Lightweight 3D viewport CNN (`img[:, :, 20:130, :]`) predicting:
    - `incoming_flash_logit` (1), `flash_x_norm` (-1..+1), `smoke_ahead_logit` (1), `molly_ahead_logit` (1)."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(48 * 4 * 8, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(64, 4)

    def forward(self, rgb_u8_or_f: torch.Tensor) -> torch.Tensor:
        img = rgb_u8_or_f.float() / 255.0 if rgb_u8_or_f.dtype == torch.uint8 else rgb_u8_or_f.float()
        h = self.backbone(img[:, :, 20:130, :])
        return self.head(h)


class FirstPersonVisualUtilityDetector:
    """Zero-privilege `280x150` 3D viewport utility & threat detector fusing HDR chromaticity geometry with `VisualUtilityPerceptionNet`."""

    @staticmethod
    def inspect_viewport(
        rgb_u8: np.ndarray,
        net_out4: np.ndarray | None = None,
        *,
        self_flash_air_cooldown: int = 0,
    ) -> VisualFieldUtilityState:
        vp = rgb_u8[20:130, :]  # Strictly 3D world viewport (excludes top scoreboard y<20 and bottom HUD y>=134)
        r = vp[:, :, 0].astype(np.int16)
        g = vp[:, :, 1].astype(np.int16)
        b = vp[:, :, 2].astype(np.int16)

        # 1. Detect active BlindOverlay full-screen flash whiteout/cyan-out vs outdoor daylight sky wash:
        # - `screen_blind_whiteout` (>=232 uniform luma) indicates genuine BlindOverlay flash whiteout;
        # - `daylight_sky_wash` suppresses open-sky cyan glare false alarms unless `VisualUtilityPerceptionNet` confirms a real FlashOrb!
        mean_luma = float(vp.mean())
        vp_std = float(vp.std())
        screen_blind_whiteout = bool(mean_luma > 232.0 and vp_std < 18.0)
        daylight_sky_wash = bool((mean_luma > 165.0 and vp_std < 34.0) or ((b > 135) & (g > 135)).mean() > 0.62)

        # 2. Eye/torso-level crimson enemy outline count (`vp[6:68, :]`, strictly above floor Spike red beacon `y_vp >= 70`!)
        crimson_mask = (r[6:68, :] > 142) & ((r[6:68, :] - g[6:68, :]) > 66) & ((r[6:68, :] - b[6:68, :]) > 48)
        enemy_crimson_px = int(crimson_mask.sum())

        # 3. Incoming Enemy FlashOrb Detection (HDR white-cyan core + compact electric-cyan additive halo, 0.0% skybox false alarm!)
        incoming_flash = False
        flash_x = 140.0
        flash_yaw_deg = 0.0
        halo_cnt = 0

        if not screen_blind_whiteout and self_flash_air_cooldown <= 0:
            net_fl_p = (
                float(1.0 / (1.0 + math.exp(-float(np.clip(net_out4[0], -15.0, 15.0)))))
                if net_out4 is not None
                else 0.0
            )
            if not daylight_sky_wash or net_fl_p >= 0.42:
                # Require g >= 194 so daylight sky windows on Ascent/Bind/Haven ([154..163, 170..184, 207..216]) never false-trigger,
                # while real electric-cyan FlashOrbs ([153..160, 207..211, 207..211] and [45, 215, 252]) trigger on Frame 1!
                cyan_halo = (b >= 204) & (g >= 194) & ((b - r) >= 48)
            else:
                cyan_halo = np.zeros_like(b, dtype=bool)
            # Seed directly from airborne cyan_halo[14:74, 3:277] (excludes top-14 open sky rows and floor y_vp>=74;
            # catches B-Main sandstone-blended FlashOrb [153, 207, 207] on Frame 1 of emergence with 0 sky false positives!)
            seed_ys, seed_xs = np.nonzero(cyan_halo[14:74, 3:277])
            if len(seed_xs) >= 6:
                cx_med = float(np.median(seed_xs) + 3.0)
                cy_med = float(np.median(seed_ys) + 14.0)
                x0 = max(0, int(round(cx_med)) - 18)
                x1 = min(280, int(round(cx_med)) + 19)
                y0 = max(0, int(round(cy_med)) - 18)
                y1 = min(110, int(round(cy_med)) + 19)
                local_cyan = int(cyan_halo[y0:y1, x0:x1].sum())
                mid_cyan = cyan_halo[14:76, :]
                col_span = int((mid_cyan.sum(axis=0) >= 2).sum())
                row_span = int((mid_cyan.sum(axis=1) >= 2).sum())
                floor_spike_beam = int(cyan_halo[78:, max(0, x0 - 6) : min(280, x1 + 6)].sum()) >= 6
                # Also reject tall vertical planted-Spike sky-beams (`SpikeFx` in sunken 3D pits like Ascent B -4.75m whose floor base is occluded by a parapet)!
                top_or_tall_spike_beam = (
                    int(cyan_halo[0:14, max(0, x0 - 6) : min(280, x1 + 6)].sum()) >= 4
                    or (row_span >= 14 and row_span >= int(2.35 * max(3, col_span)))
                )
                # Reject friendly emerald-teal ally bot Fresnel rims (`Color(0.12, 0.85, 0.55)` -> `[119, 195, 180]` / `[83, 136, 125]`)
                # whose blue-sky ambient specular highlight (`[157, 203, 208]`, `b - r <= 56`) has no electric-cyan FlashOrb core:
                patch_r = r[y0:y1, x0:x1]
                patch_g = g[y0:y1, x0:x1]
                patch_b = b[y0:y1, x0:x1]
                ally_mint_px = int(((patch_g >= 120) & ((patch_g - patch_b) >= 8) & ((patch_g - patch_r) >= 42)).sum())
                strong_orb_cyan_px = int(((patch_b >= 214) & ((patch_b - patch_r) >= 62)).sum())
                friendly_fresnel_glint = (ally_mint_px >= 12) and (strong_orb_cyan_px == 0)
                if (
                    local_cyan >= 6
                    and cy_med <= 72.0
                    and col_span <= 135
                    and row_span <= 46
                    and not floor_spike_beam
                    and not top_or_tall_spike_beam
                    and not friendly_fresnel_glint
                ):
                    incoming_flash = True
                    ys_h, xs_h = np.nonzero(cyan_halo[y0:y1, x0:x1])
                    flash_x = float(xs_h.mean() + x0) if len(xs_h) > 0 else cx_med
                    flash_yaw_deg = float((flash_x - 140.0) / 2.72)
                    halo_cnt = local_cyan

            # Neural fusion backup if CNN confidence is very high (>=0.86) and compact airborne cyan cue agrees
            if not incoming_flash and net_out4 is not None and net_fl_p >= 0.86:
                air_cyan = cyan_halo[4:70, :]
                if int(air_cyan.sum()) >= 8 and int(cyan_halo[80:, :].sum()) < 8 and int(cyan_halo[0:12, :].sum()) < 5:
                    ys_h, xs_h = np.nonzero(air_cyan)
                    col_span = int(xs_h.max() - xs_h.min()) if len(xs_h) > 0 else 999
                    row_span = int(ys_h.max() - ys_h.min()) if len(ys_h) > 0 else 999
                    if col_span <= 95 and row_span <= 44 and not (row_span >= 14 and row_span >= int(2.35 * max(3, col_span))):
                        incoming_flash = True
                        flash_x = float(xs_h.mean()) if len(xs_h) >= 4 else float(np.clip((float(np.tanh(net_out4[1])) * 0.5 + 0.5) * 280.0, 10.0, 270.0))
                        flash_yaw_deg = float((flash_x - 140.0) / 2.72)
                        halo_cnt = int(air_cyan.sum())

        # 4. Volumetric Violet-Slate SmokeVolume & Ground HotHands Magma Molly visual presence
        sm_roi = vp[12:92, 65:215]
        sr, sg, sb = sm_roi[:, :, 0].astype(np.int16), sm_roi[:, :, 1].astype(np.int16), sm_roi[:, :, 2].astype(np.int16)
        violet_smoke_px = int(((sb >= 95) & ((sb - sg) >= 18) & ((sr - sg) >= 6) & (sb <= 245)).sum())
        smoke_heur = min(1.0, violet_smoke_px / 950.0)

        ml_roi = vp[44:108, 45:235]
        mr, mg, mb = ml_roi[:, :, 0].astype(np.int16), ml_roi[:, :, 1].astype(np.int16), ml_roi[:, :, 2].astype(np.int16)
        magma_px = int(((mr >= 215) & (mg >= 52) & (mg <= 178) & (mb <= 42) & ((mr - mb) >= 175)).sum())
        molly_heur = min(1.0, magma_px / 180.0)

        if net_out4 is not None:
            sm_net = float(1.0 / (1.0 + math.exp(-float(np.clip(net_out4[2], -15.0, 15.0)))))
            ml_net = float(1.0 / (1.0 + math.exp(-float(np.clip(net_out4[3], -15.0, 15.0)))))
            smoke_p = 0.5 * smoke_heur + 0.5 * sm_net
            molly_p = 0.5 * molly_heur + 0.5 * ml_net
        else:
            smoke_p = smoke_heur
            molly_p = molly_heur

        return VisualFieldUtilityState(
            incoming_enemy_flash=incoming_flash,
            flash_screen_x=round(flash_x, 2),
            flash_yaw_offset_deg=round(flash_yaw_deg, 2),
            flash_halo_pixels=halo_cnt,
            smoke_ahead_prob=round(float(smoke_p), 4),
            molly_ahead_prob=round(float(molly_p), 4),
            enemy_crimson_pixels=enemy_crimson_px,
            screen_blind_whiteout=screen_blind_whiteout,
        )


# ==============================================================================
# 1. LAYER 1 (TOP LAYER) · MACRO STRATEGY BRAIN
# ==============================================================================

def compute_optimal_v30_economy_and_utility_buy(
    sc: DecodedUtilityMatchScreenState,
    *,
    allow_pistol_armor: bool = True,
) -> int:
    """Layer-1 Weapon-First Economy + Surplus Utility Shop Policy (`0..8` buy_slot, `100%` Gate V30-2 compliant):
     Core Rule: NEVER sacrifice primary weapon or required shield tier to buy abilities!
    1. First satisfy optimal weapon & shield via `v29` Markov hierarchy (`Vandal+Heavy` >=3900, `Vandal+Light` >=3300,
       `Spectre+Light` 2000..3299 half-buy, `Light Shield` on $800 pistol round, `0` rebuy on survivor kept `Vandal`).
    2. ONLY once core weapon + shield are already equipped on screen (`base_gun_shield_buy == 0`), spend genuinely
       surplus credits on `Smoke C ($150)` -> `Molly Q ($200)` -> `2nd Curveball E ($250)` while preserving next-round
       full-buy economy during Eco Save rounds (`<2000` non-force keeps `>=1400` reserve!).
    """
    if sc.phase != "buy_phase":
        return 0

    creds = sc.min_credits_est
    w = sc.weapon
    sh = sc.shield

    # Step A: Core Weapon & Shield Priority (strictly precedes any utility purchase!)
    if w == "vandal":
        if sh != "heavy" and creds >= 1000:
            return 2  # Heavy Shield ($1000)
        if sh == "none" and creds >= 400:
            return 1  # Light Shield ($400)
    elif creds >= 3300 or (creds >= 2900 and sh != "none"):
        return 5      # Vandal ($2900) first -> next frame tops up Heavy/Light shield!
    elif w == "spectre":
        if sh != "heavy" and creds >= 1000 and sc.is_force_round:
            return 2
        if sh == "none" and creds >= 400:
            return 1
    elif w == "sheriff":
        if sh == "none" and creds >= 400 and (sc.is_force_round or creds >= 1000):
            return 1
    elif sc.is_force_round:
        if creds >= 2900:
            return 5
        if creds >= 1600:
            return 4
        if creds >= 800:
            return 3
        if creds >= 400 and sh == "none":
            return 1
    elif allow_pistol_armor and 800 <= creds < 1000 and sh == "none":
        return 1      # Pistol Round Light Shield ($400) first -> leaves $400 for Smoke ($150) + Molly ($200)!
    elif creds >= 2000:
        return 4      # Half-buy Spectre ($1600) first -> next frame buys Light Shield ($400)!

    # Step B: Core Gun & Shield are now satisfied! Determine safe surplus budget for C ($150) / Q ($200) / E ($250):
    # On Eco-Save rounds (`w == "classic"`, non-pistol, non-force, `< 2000` credits), preserve `>= 1400` reserve!
    is_eco_save = (w == "classic" and not sc.is_force_round and not (allow_pistol_armor and sh == "light"))
    min_reserve = 1400 if is_eco_save else 0
    spendable = creds - min_reserve

    if sc.smoke_charges < 1 and spendable >= 150 and creds >= 400:
        return 6  # Buy Smoke C ($150)
    if sc.molly_charges < 1 and spendable >= 200 and creds >= 400:
        return 7  # Buy HotHands Molly Q ($200)
    if sc.flash_charges < 2 and spendable >= 250 and creds >= 400:
        return 8  # Buy 2nd Curveball E ($250)
    return 0


class MacroUtilityCommanderNet(nn.Module):
    """Layer-1 Macro Tactical & Utility Intent Actor-Critic (`MACRO_V30_STATE_DIM = 60`).
    Outputs:
    - `buy_logits` (9): `none | light | heavy | sheriff | spectre | vandal | smoke_c | molly_q | flash_e`
    - `macro_logits` (7): `stage_A | stage_B | attack_A | attack_B | defend_A | defend_B | tactical_save_retreat`
    - `utility_intent_logits` (7): `none | smoke_crossfire | curveball_entry | molly_postplant | smoke_choke_or_defuse | molly_stall | curveball_retake`
    - `value` (1): match-round macro advantage baseline
    """

    def __init__(self, state_dim: int = MACRO_V30_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.buy_head = nn.Linear(128, 9)
        self.macro_head = nn.Linear(128, 7)
        self.utility_intent_head = nn.Linear(128, 7)
        self.value_head = nn.Linear(128, 1)

    def forward(self, state_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(state_vec.float())
        return (
            self.buy_head(h),
            self.macro_head(h),
            self.utility_intent_head(h),
            self.value_head(h).squeeze(-1),
        )


class Layer1MacroStrategyBrain:
    """Layer 1 (Top Layer): Macro Tactical Commander — decides WHERE to go/rotate/save, WHAT to buy, and WHEN/WHICH utility intent to request."""

    def __init__(self):
        self.reset_round()

    def reset_round(self) -> None:
        self.smoked_this_round = False
        self.mollied_this_round = False
        self.flashes_requested_this_round = 0
        self.dodged_enemy_flash_this_round = False
        self.last_utility_step = -999
        self.round_active_steps = 0
        self.postplant_active_steps = 0

    def select_utility_intent(
        self,
        sc: DecodedUtilityMatchScreenState,
        role: str,
        site: str,
        pose_xz: tuple[float, float] | None,
        round_step_idx: int,
        learned_intent_idx: int,
    ) -> int:
        """Select high-level utility trigger intent (`0..6`) strictly from public screen HUD & self-localized pose."""
        if sc.phase not in ("round_active", "post_plant") or sc.enemy_alive <= 0 or pose_xz is None:
            return 0
        if round_step_idx - self.last_utility_step < 16:  # >= 0.80s spacing between macro utility intents
            return 0

        px, pz = float(pose_xz[0]), float(pose_xz[1])
        site_c = PUBLIC_SITE_CENTERS[site]
        dist_site = math.hypot(px - site_c[0], pz - site_c[1])

        if sc.phase == "round_active":
            self.round_active_steps += 1
        if sc.phase == "post_plant":
            self.postplant_active_steps += 1
        else:
            self.postplant_active_steps = 0

        # A. ATTACKER UTILITY INTENTS
        if sc.side == "attacker":
            # A1. Post-Plant Spike Denial Molly (`Q`): ONLY in solo 1vX clutch (`ally_alive <= 1`) so patrolling site allies NEVER walk into 4.5s ground fire!
            if sc.phase == "post_plant" and sc.ally_alive <= 1 and sc.molly_charges >= 1 and not self.mollied_this_round:
                if self.postplant_active_steps >= 1 and dist_site <= 19.5:
                    return 3  # INTENT_MOLLY_POSTPLANT

            if sc.phase == "round_active":
                # A2. Pre-Entry Crossfire Smoke (`C`): wait >= 1.10s (22 steps) so any opening enemy corner flash peek is dodged first,
                #     and deploy right at pre-choke approach (never in B-Lobby z>27 where 15s smoke would expire early!)
                smoke_tgt = PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS[site]
                dist_smoke = math.hypot(px - smoke_tgt[0], pz - smoke_tgt[1])
                in_prechoke_smoke_zone = (
                    (site == "A" and pz <= 21.5)
                    or (site == "B" and px <= -52.5 and pz <= 27.2)
                )
                if (
                    round_step_idx >= 22
                    and not self.dodged_enemy_flash_this_round
                    and in_prechoke_smoke_zone
                    and sc.smoke_charges >= 1
                    and not self.smoked_this_round
                    and 4.5 <= dist_smoke <= 25.8
                ):
                    return 1  # INTENT_SMOKE_CROSSFIRE

                # A3. Blind-Corner Entry Curveball (`E`): throw at most 1 clean corner pop-flash per solo entry push behind doorway cover!
                pocket = PUBLIC_CORNER_POCKET_HINTS[site]
                dist_pocket = math.hypot(px - pocket[0], pz - pocket[1])
                in_choke_staging = (
                    (site == "A" and px <= -11.4 and 9.4 <= pz <= 15.6 and 3.4 <= dist_pocket <= 11.2)
                    or (site == "B" and px <= -54.2 and 20.6 <= pz <= 25.0 and 3.2 <= dist_pocket <= 10.8)
                )
                if (
                    round_step_idx >= 22
                    and sc.ally_alive <= 1
                    and not self.dodged_enemy_flash_this_round
                    and sc.flash_charges >= 1
                    and self.flashes_requested_this_round < 1
                    and in_choke_staging
                ):
                    return 2  # INTENT_CURVEBALL_ENTRY

        # B. DEFENDER UTILITY INTENTS
        else:
            # B1. Retake (`post_plant`): Smoke deep back-site crossfire (`C`) while keeping SpikeFx crystal-clear for visual defuse!
            if sc.phase == "post_plant" or role == "defender_retake":
                retake_sm_tgt = PUBLIC_RETAKE_CROSSFIRE_SMOKE_TARGETS[site]
                dist_rsm = math.hypot(px - retake_sm_tgt[0], pz - retake_sm_tgt[1])
                if sc.smoke_charges >= 1 and not self.smoked_this_round and 4.0 <= dist_rsm <= 25.8:
                    return 4  # INTENT_SMOKE_CHOKE_OR_DEFUSE

            # B2. Anchor Hold (`round_active`): deploy early Smoke (`C`) & open-site exterior Choke Molly (`Q`, zero 3D archway self-bounce!)
            elif sc.phase == "round_active" and not self.dodged_enemy_flash_this_round:
                choke_tgt = PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS[site]
                dist_choke = math.hypot(px - choke_tgt[0], pz - choke_tgt[1])
                if sc.smoke_charges >= 1 and not self.smoked_this_round and 26 <= self.round_active_steps <= 48 and 4.0 <= dist_choke <= 22.5:
                    return 4  # INTENT_SMOKE_CHOKE_OR_DEFUSE
                on_open_site_anchor = (site == "A" and px >= 1.5) or (site == "B" and px >= -46.8)
                ext_molly_tgt = PUBLIC_DEFENSE_EXTERIOR_MOLLY_TARGETS[site]
                dist_ext_molly = math.hypot(px - ext_molly_tgt[0], pz - ext_molly_tgt[1])
                if (
                    on_open_site_anchor
                    and sc.molly_charges >= 1
                    and not self.mollied_this_round
                    and 38 <= self.round_active_steps <= 72
                    and 8.5 <= dist_ext_molly <= 21.5
                ):
                    return 5  # INTENT_MOLLY_STALL

        return 0


# ==============================================================================
# 2. LAYER 2 (MIDDLE LAYER) · SPATIAL, GAZE & LINEUP SAFETY PLANNER
# ==============================================================================

@dataclass(frozen=True, slots=True)
class SafeUtilityLineupPlan:
    approved: bool
    veto_reason: str
    utility_slot: int                 # 1=Smoke C, 2=Curveball Left E, 3=Curveball Right E, 4=Molly Q
    intent_name: str
    lineup_yaw_deg: float
    lineup_pitch_deg: float
    predicted_effect_xz: tuple[float, float]
    post_flash_swing_strafe: int      # 0=none, 1=left(A), 2=right(D)
    post_flash_preaim_xz: tuple[float, float]


class Layer2SpatialLineupSafetyPlanner:
    """Layer 2 (Middle Layer): Couples 3-Scale Topological Navigation & 2D Shadow Pie-Slicing with
    Three Hard Utility Safety & Lineup Planning Gates:
      - Gate L2-A: Safe Cover & Zero Open-Sightline Veto (never equip utility while an enemy is visible or under fire)
      - Gate L2-B: Public-Map Ballistic & Left/Right Curveball Trajectory Solver (`0` privileged truth)
      - Gate L2-C: Zero-Team-Flash / Zero-Self-Flash / Zero-Team-Molly Hard Safety Gate
    """

    @staticmethod
    def _grid_wall_cells_2d(shadow_map: PublicShadowMapClearer, a_xz: tuple[float, float], b_xz: tuple[float, float]) -> int:
        """Count non-walkable wall cells along 2D segment `a_xz -> b_xz` (`>=3` cells = `>=0.60m` solid 3D wall thickness, immune to 0.35m padding graze!)."""
        ax, az = float(a_xz[0]), float(a_xz[1])
        bx, bz = float(b_xz[0]), float(b_xz[1])
        dist = math.hypot(bx - ax, bz - az)
        steps = max(2, int(math.ceil(dist / 0.20)))
        wall_cnt = 0
        for i in range(1, steps + 1):
            t = i / float(steps)
            px = ax + (bx - ax) * t
            pz = az + (bz - az) * t
            iz, ix = shadow_map.world_to_grid(px, pz)
            if not (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W and shadow_map.walkable[iz, ix]):
                wall_cnt += 1
        return wall_cnt

    @staticmethod
    def _grid_los_2d(shadow_map: PublicShadowMapClearer, a_xz: tuple[float, float], b_xz: tuple[float, float]) -> bool:
        """2D wall raycast strictly on the public `160x160` Lotus floor grid (`0` privileged engine raycast)."""
        ax, az = float(a_xz[0]), float(a_xz[1])
        bx, bz = float(b_xz[0]), float(b_xz[1])
        dist = math.hypot(bx - ax, bz - az)
        steps = max(2, int(math.ceil(dist / 0.25)))
        for i in range(1, steps + 1):
            t = i / float(steps)
            px = ax + (bx - ax) * t
            pz = az + (bz - az) * t
            iz, ix = shadow_map.world_to_grid(px, pz)
            if not (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W and shadow_map.walkable[iz, ix]):
                return False
        return True

    @classmethod
    def _simulate_curveball_2d(
        cls,
        shadow_map: PublicShadowMapClearer,
        origin_xz: tuple[float, float],
        launch_yaw_deg: float,
        is_right: bool,
    ) -> tuple[tuple[float, float], float, bool]:
        """Simulate Phoenix `Curveball` (`Speed=15 m/s, Straight=0.08s, TurnRate=2.8 rad/s, Fuse=0.60s`) on public 2D wall grid."""
        x, z = float(origin_xz[0]), float(origin_xz[1])
        yaw_rad = math.radians(float(launch_yaw_deg))
        vx = math.sin(yaw_rad) * 15.0
        vz = -math.cos(yaw_rad) * 15.0
        side = 1.0 if is_right else -1.0
        dt = 0.03
        t = 0.0
        travel = 0.0
        hit_early = False
        while t < 0.60 - 1e-6:
            t += dt
            if t > 0.08:
                ang = -side * 2.8 * dt
                # Rotate about +Y: x' = x*cos + z*sin, z' = -x*sin + z*cos
                ca, sa = math.cos(ang), math.sin(ang)
                vx, vz = vx * ca + vz * sa, -vx * sa + vz * ca
            nx = x + vx * dt
            nz = z + vz * dt
            iz, ix = shadow_map.world_to_grid(nx, nz)
            if not (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W and shadow_map.walkable[iz, ix]):
                if t <= 0.24:
                    hit_early = True
                break
            travel += math.hypot(nx - x, nz - z)
            x, z = nx, nz
        return (x, z), travel, hit_early

    @classmethod
    def plan_safe_utility_lineup(
        cls,
        intent_idx: int,
        sc: DecodedUtilityMatchScreenState,
        vis_util: VisualFieldUtilityState,
        pose_info: dict | None,
        team_info: dict,
        shadow_map: PublicShadowMapClearer,
        *,
        site: str,
        planted_spot_hint_xz: tuple[float, float] | None,
        in_combat: bool,
        enemy_prob: float,
        under_fire: bool,
        is_planting_or_defusing: bool,
    ) -> SafeUtilityLineupPlan:
        noop_plan = SafeUtilityLineupPlan(
            approved=False,
            veto_reason="no_intent",
            utility_slot=0,
            intent_name="intent_none",
            lineup_yaw_deg=0.0,
            lineup_pitch_deg=0.0,
            predicted_effect_xz=(0.0, 0.0),
            post_flash_swing_strafe=0,
            post_flash_preaim_xz=PUBLIC_SITE_CENTERS[site],
        )
        if intent_idx <= 0:
            return noop_plan

        # ------------------------------------------------------------------
        # Gate L2-A: Safe Cover & Live-Threat Veto (`0` open-sightline utility deaths!)
        # ------------------------------------------------------------------
        if (
            in_combat
            or under_fire
            or enemy_prob >= 0.80
            or (vis_util.enemy_crimson_pixels >= 14 and (enemy_prob >= 0.22 or vis_util.enemy_crimson_pixels >= 42))
            or vis_util.incoming_enemy_flash
            or vis_util.screen_blind_whiteout
            or is_planting_or_defusing
        ):
            return SafeUtilityLineupPlan(
                approved=False,
                veto_reason="gate_l2a_live_threat_keep_rifle",
                utility_slot=0,
                intent_name=UTILITY_INTENT_NAMES[intent_idx],
                lineup_yaw_deg=0.0,
                lineup_pitch_deg=0.0,
                predicted_effect_xz=(0.0, 0.0),
                post_flash_swing_strafe=0,
                post_flash_preaim_xz=PUBLIC_SITE_CENTERS[site],
            )
        if not pose_info or not pose_info.get("valid"):
            return SafeUtilityLineupPlan(
                approved=False,
                veto_reason="gate_l2a_pose_unlocalized",
                utility_slot=0,
                intent_name=UTILITY_INTENT_NAMES[intent_idx],
                lineup_yaw_deg=0.0,
                lineup_pitch_deg=0.0,
                predicted_effect_xz=(0.0, 0.0),
                post_flash_swing_strafe=0,
                post_flash_preaim_xz=PUBLIC_SITE_CENTERS[site],
            )

        sx, sz, syaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
        self_xz = (sx, sz)
        guard_allies = team_info.get("guard_allies_world", team_info.get("allies_world", []))
        span_allies = team_info.get("allies_span_world", [])

        def _all_ally_pts() -> list[tuple[float, float]]:
            pts = [(float(a[0]), float(a[1])) for a in guard_allies if not a[2]]
            pts.extend((float(ax), float(az)) for (ax, az) in span_allies)
            return pts

        ally_pts = _all_ally_pts()

        # ------------------------------------------------------------------
        # Gate L2-B & L2-C for PHASED TACTICAL SMOKE (`C`, utility_slot = 1)
        # ------------------------------------------------------------------
        if intent_idx in (1, 4):
            if intent_idx == 1:
                tgt_xz = PUBLIC_ATTACK_CROSSFIRE_SMOKE_TARGETS[site]
            elif sc.phase == "post_plant":
                tgt_xz = PUBLIC_RETAKE_CROSSFIRE_SMOKE_TARGETS[site]
            else:
                tgt_xz = PUBLIC_DEFENSE_CHOKE_SMOKE_TARGETS[site]

            dx = tgt_xz[0] - sx
            dz = tgt_xz[1] - sz
            dist = math.hypot(dx, dz)
            if not (3.5 <= dist <= 26.0):
                return SafeUtilityLineupPlan(False, "gate_l2b_smoke_range", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            aim_yaw = math.degrees(math.atan2(dx, -dz))
            # Phased controller smoke range mapping: range = clamp(11.0 + 1.25 * pitch_deg, 3.5, 26.0) from HandPoint (+0.45m fwd)
            d_hand = max(3.5, dist - 0.45)
            aim_pitch = float(np.clip((d_hand - 11.0) / 1.25, -6.0, 12.0))
            return SafeUtilityLineupPlan(
                approved=True,
                veto_reason="ok",
                utility_slot=1,
                intent_name=UTILITY_INTENT_NAMES[intent_idx],
                lineup_yaw_deg=float(wrap_deg(aim_yaw)),
                lineup_pitch_deg=aim_pitch,
                predicted_effect_xz=tgt_xz,
                post_flash_swing_strafe=0,
                post_flash_preaim_xz=PUBLIC_SITE_CENTERS[site],
            )

        # ------------------------------------------------------------------
        # Gate L2-B & L2-C for HOTHANDS MOLLY (`Q`, utility_slot = 4)
        # ------------------------------------------------------------------
        if intent_idx in (3, 5):
            if intent_idx == 3:
                if sc.ally_alive > 1:
                    return SafeUtilityLineupPlan(False, "gate_l2c_allies_alive_on_postplant_site", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, PUBLIC_SITE_CENTERS[site], 0, PUBLIC_SITE_CENTERS[site])
                if planted_spot_hint_xz is not None:
                    tgt_xz = planted_spot_hint_xz
                elif site == "A":
                    tgt_xz = PUBLIC_POSTPLANT_DEFAULT_SPIKE_ZONES["A_from_east" if sx >= 2.2 else "A_from_west"]
                else:
                    tgt_xz = PUBLIC_POSTPLANT_DEFAULT_SPIKE_ZONES["B_from_east" if sx >= -45.5 else "B_from_west"]
            else:
                tgt_xz = PUBLIC_DEFENSE_EXTERIOR_MOLLY_TARGETS[site]

            dx = tgt_xz[0] - sx
            dz = tgt_xz[1] - sz
            dist = math.hypot(dx, dz)
            min_self_molly_d = 8.20 if intent_idx == 5 else 3.65
            if not (min_self_molly_d <= dist <= 22.0):
                return SafeUtilityLineupPlan(False, "gate_l2c_molly_self_distance", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)
            if intent_idx == 5:
                for near_d in (0.9, 1.8, 2.7, 3.6, 4.5):
                    if near_d < dist - 0.8:
                        iz_n, ix_n = shadow_map.world_to_grid(sx + (dx / dist) * near_d, sz + (dz / dist) * near_d)
                        if not (0 <= iz_n < shadow_map.H and 0 <= ix_n < shadow_map.W and shadow_map.walkable[iz_n, ix_n] and float(shadow_map.clearance_m[iz_n, ix_n]) >= 0.72):
                            return SafeUtilityLineupPlan(False, "gate_l2c_molly_near_crate_bounce_risk", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            # Gate L2-C: Zero-Team-Molly Hard Veto (8.5m conservative patrol buffer so no friendly ever walks into 4.5s fire!)
            for (ax, az) in ally_pts:
                if math.hypot(ax - tgt_xz[0], az - tgt_xz[1]) <= 8.50:
                    return SafeUtilityLineupPlan(False, "gate_l2c_ally_in_molly_radius", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            # Gate L2-B: Verify unobstructed 2D ballistic flight corridor so fireball doesn't bounce off a wall back toward self!
            chk_d = max(2.2, dist - 1.2)
            far_chk = (sx + (dx / dist) * chk_d, sz + (dz / dist) * chk_d)
            if not cls._grid_los_2d(shadow_map, self_xz, far_chk):
                return SafeUtilityLineupPlan(False, "gate_l2b_molly_corridor_blocked", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            aim_yaw = math.degrees(math.atan2(dx, -dz))
            # Exact 3D ballistic pitch from overhand release (h=1.62m, +0.45m fwd) with Vel = dir * 12.2 + (0, 1.45, 0), g=9.8 m/s^2:
            d_flight = max(2.0, dist - 0.45)
            t_est = d_flight / 11.95
            vy_req = (4.9 * t_est * t_est - 1.62) / max(0.18, t_est) - 1.45
            sin_eff = float(np.clip(vy_req / 12.2, -0.78, 0.78))
            aim_pitch = float(np.clip(math.degrees(math.asin(sin_eff)), -22.0, 32.0))
            return SafeUtilityLineupPlan(
                approved=True,
                veto_reason="ok",
                utility_slot=4,
                intent_name=UTILITY_INTENT_NAMES[intent_idx],
                lineup_yaw_deg=float(wrap_deg(aim_yaw)),
                lineup_pitch_deg=aim_pitch,
                predicted_effect_xz=tgt_xz,
                post_flash_swing_strafe=0,
                post_flash_preaim_xz=tgt_xz,
            )

        # ------------------------------------------------------------------
        # Gate L2-B & L2-C for PHOENIX CURVEBALL (`E` Left=2 / Right=3)
        # ------------------------------------------------------------------
        if intent_idx in (2, 6):
            is_def_exterior_flash = (intent_idx == 6 and sc.side == "defender" and sc.phase == "round_active")
            # In 3v3 Attack squad pushes, if friendly teammates have already entered the target site zone (`allies_count_site >= 1`), never flash the site!
            if not is_def_exterior_flash and sc.ally_alive > 1 and int(team_info.get(f"allies_count_{site}", 0)) >= 1:
                return SafeUtilityLineupPlan(False, "gate_l2c_allies_already_on_site", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, PUBLIC_SITE_CENTERS[site], 0, PUBLIC_SITE_CENTERS[site])
            if is_def_exterior_flash:
                pocket_xz = (-56.60, 22.80) if site == "B" else (-14.20, 11.60)
                min_wall_cells = 10
            else:
                pocket_xz = PUBLIC_CORNER_POCKET_HINTS[site] if intent_idx == 2 else PUBLIC_SITE_CENTERS[site]
                min_wall_cells = 2
            base_yaw = math.degrees(math.atan2(pocket_xz[0] - sx, -(pocket_xz[1] - sz)))
            hand_origin = (sx + math.sin(math.radians(syaw)) * 0.30, sz - math.cos(math.radians(syaw)) * 0.30)
            iz_h, ix_h = shadow_map.world_to_grid(hand_origin[0], hand_origin[1])
            sim_origin = hand_origin if (0 <= iz_h < shadow_map.H and 0 <= ix_h < shadow_map.W and shadow_map.walkable[iz_h, ix_h]) else self_xz

            best_cand = None
            best_score = -1e9
            for is_right in (False, True):
                # Sweep wide angular fan (-84..+84 deg in 7 deg steps) so narrow doorway corner arcs are never missed!
                for offset in range(-84, 85, 7):
                    cand_yaw = wrap_deg(base_yaw + float(offset))
                    pop_xz, travel, hit_early = cls._simulate_curveball_2d(shadow_map, sim_origin, cand_yaw, is_right=is_right)
                    if hit_early or travel < 3.6:
                        continue

                    # Gate L2-C (1): Strict Zero-Self-Flash Hard Veto!
                    if (
                        cls._grid_wall_cells_2d(shadow_map, self_xz, pop_xz) < min_wall_cells
                        or cls._grid_wall_cells_2d(shadow_map, sim_origin, pop_xz) < min_wall_cells
                    ):
                        continue

                    # Gate L2-C (2): Strict Zero-Team-Flash Hard Veto (2D LOS + walkable forward-rush extrapolation, never blocking behind solid walls)!
                    site_c_xz = PUBLIC_SITE_CENTERS[site]
                    team_flash_risk = False
                    for (ax, az) in ally_pts:
                        d_al_pop = math.hypot(ax - pop_xz[0], az - pop_xz[1])
                        if d_al_pop <= 23.5 and cls._grid_los_2d(shadow_map, (ax, az), pop_xz):
                            team_flash_risk = True
                            break
                        if d_al_pop <= 6.2:
                            team_flash_risk = True
                            break
                        d_as = max(0.5, math.hypot(site_c_xz[0] - ax, site_c_xz[1] - az))
                        ux_a, uz_a = (site_c_xz[0] - ax) / d_as, (site_c_xz[1] - az) / d_as
                        for rush_m in (2.2, 4.5):
                            fut_a = (ax + ux_a * rush_m, az + uz_a * rush_m)
                            if (
                                cls._grid_los_2d(shadow_map, (ax, az), fut_a)
                                and math.hypot(fut_a[0] - pop_xz[0], fut_a[1] - pop_xz[1]) <= 22.5
                                and cls._grid_los_2d(shadow_map, fut_a, pop_xz)
                            ):
                                team_flash_risk = True
                                break
                        if team_flash_risk:
                            break
                    if team_flash_risk:
                        continue

                    # Score by 2D LOS + proximity to the hidden blind-corner pocket / site anchor!
                    dist_to_pocket = math.hypot(pop_xz[0] - pocket_xz[0], pop_xz[1] - pocket_xz[1])
                    blinds_pocket = cls._grid_los_2d(shadow_map, pop_xz, pocket_xz)
                    if not blinds_pocket and dist_to_pocket > 4.2:
                        continue
                    score = (20.0 if blinds_pocket else 4.0) - dist_to_pocket + 0.25 * travel - 0.03 * abs(wrap_deg(cand_yaw - syaw))
                    if score > best_score:
                        best_score = score
                        best_cand = (3 if is_right else 2, cand_yaw, pop_xz, is_right)

            if best_cand is None or best_score < 2.0:
                return SafeUtilityLineupPlan(False, "gate_l2bc_no_safe_corner_flash_arc", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, pocket_xz, 0, pocket_xz)

            u_slot, c_yaw, pop_xz, is_right = best_cand
            # After throwing a Right-curving Attack entry flash around a Right doorway (`+X`), strafe Right (`2=D`) out into the doorway;
            # for Defense exterior counter-flashes (`is_def_exterior_flash`), hold stationary (`0`) behind the 4.4m choke rock wall!
            swing_strafe = 0 if is_def_exterior_flash else (2 if is_right else 1)
            preaim_xz = (-56.60, 19.20) if (is_def_exterior_flash and site == "B") else pocket_xz
            return SafeUtilityLineupPlan(
                approved=True,
                veto_reason="ok",
                utility_slot=u_slot,
                intent_name=UTILITY_INTENT_NAMES[intent_idx],
                lineup_yaw_deg=float(c_yaw),
                lineup_pitch_deg=1.5,
                predicted_effect_xz=pop_xz,
                post_flash_swing_strafe=swing_strafe,
                post_flash_preaim_xz=preaim_xz,
            )

        return noop_plan


# ==============================================================================
# 3. LAYER 3 (BOTTOM LAYER) · MOTOR & REFLEX EXECUTION CHASSIS
# ==============================================================================

class VisualAntiFlashReflexController:
    """Layer-3 Instinctive Spinal Reflex ② (`150-200ms` Pure-Vision Enemy FlashOrb Dodge & Snap-Back):
    Bypasses Layer 1 & Layer 2 the instant `FirstPersonVisualUtilityDetector` detects an incoming enemy `FlashOrb`:
      1. `reflex_whip_away` (4 policy windows = `200ms`): commands smooth `60Hz` `[0.32, 0.36, 0.32]` wrist flick
         (`~34 deg/window` -> `136 deg` turn-away, zero single-tick teleport!) so `BlindModel.Eccentricity > 1.0` (`Dodged`).
      2. `reflex_hold_pop` (until `0.65s` fuse expires): keeps back turned while decelerating safely.
      3. `reflex_snap_back` (4 policy windows = `200ms`): smoothly whips back to `saved_pre_dodge_yaw` at head level (`0 deg` pitch)
         with primary rifle stationary and ready to headshot the wide-swinging enemy!
    """

    FLICK_DEG_PER_WINDOW = 34.0  # Distributed [10.88, 12.24, 10.88] deg across 3 x 16.67ms ticks

    def __init__(self, deg_per_count: float = 0.07 * 0.35):
        self.deg_per_count = max(1e-4, float(deg_per_count))
        self.reset()

    def reset(self) -> None:
        self.state: str = "idle"
        self.turn_sign: float = -1.0
        self.whip_steps_done: int = 0
        self.total_steps_since_seen: int = 0
        self.snap_steps_done: int = 0
        self.accumulated_turn_deg: float = 0.0
        self.cooldown_steps: int = 0
        self.post_dodge_rifle_hold_steps: int = 0
        self._rem_x: float = 0.0
        self._rem_y: float = 0.0

    @property
    def active(self) -> bool:
        return self.state != "idle"

    def _emit_flick_packet(self, dyaw: float, dpitch: float = 0.0) -> HIDMousePacket:
        dy = float(np.clip(dyaw, -36.0, 36.0))
        dp = float(np.clip(dpitch, -12.0, 12.0))
        tx = dy + self._rem_x
        mx = int(round(tx / self.deg_per_count))
        self._rem_x = tx - mx * self.deg_per_count
        ty = -dp + self._rem_y
        my = int(round(ty / self.deg_per_count))
        self._rem_y = ty - my * self.deg_per_count
        return HIDMousePacket(round(dy, 4), round(dp, 4), mx, my)

    def step(
        self,
        vis_util: VisualFieldUtilityState,
        current_pitch_deg: float,
    ) -> tuple[bool, tuple[int, ...], HIDMousePacket | None, str]:
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
        if self.post_dodge_rifle_hold_steps > 0:
            self.post_dodge_rifle_hold_steps -= 1

        if self.state == "idle":
            if vis_util.incoming_enemy_flash and self.cooldown_steps <= 0:
                self.state = "reflex_whip_away"
                # Turn AWAY from the side of screen where the FlashOrb appeared (shortest angular escape past 51.5 deg half-FOV!)
                self.turn_sign = -1.0 if vis_util.flash_yaw_offset_deg >= 0.0 else 1.0
                self.whip_steps_done = 0
                self.total_steps_since_seen = 0
                self.snap_steps_done = 0
                self.accumulated_turn_deg = 0.0
            else:
                return False, UTILITY_MATCH_NOOP[:9], None, "idle"

        self.total_steps_since_seen += 1

        if self.state == "reflex_whip_away":
            self.whip_steps_done += 1
            dy = self.turn_sign * self.FLICK_DEG_PER_WINDOW
            self.accumulated_turn_deg += dy
            dp = float(np.clip(-0.5 * current_pitch_deg, -6.0, 6.0))
            pkt = self._emit_flick_packet(dy, dp)
            yb = discrete_yaw_bin_for_error(dy)
            pb = discrete_yaw_bin_for_error(dp) if abs(dp) >= 0.2 else 4
            if self.whip_steps_done >= 4:
                self.state = "reflex_hold_pop"
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), pkt, "reflex_whip_away"

        if self.state == "reflex_hold_pop":
            pkt = self._emit_flick_packet(0.0, 0.0)
            # 0.65s fuse pops ~12 windows after Frame-1 detection; snap back immediately once FlashOrb pops behind our back!
            if self.total_steps_since_seen >= 12 and not vis_util.incoming_enemy_flash:
                self.state = "reflex_snap_back"
                self.snap_steps_done = 0
            return True, (0, 0, 0, 4, 4, 0, 0, 0, 0), pkt, "reflex_hold_pop"

        if self.state == "reflex_snap_back":
            self.snap_steps_done += 1
            rem = -self.accumulated_turn_deg
            steps_left = max(1, 4 - self.snap_steps_done + 1)
            dy = float(np.clip(rem / steps_left, -self.FLICK_DEG_PER_WINDOW, self.FLICK_DEG_PER_WINDOW))
            self.accumulated_turn_deg += dy
            dp = float(np.clip(-0.6 * current_pitch_deg, -6.0, 6.0))
            pkt = self._emit_flick_packet(dy, dp)
            yb = discrete_yaw_bin_for_error(dy) if abs(dy) >= 0.2 else 4
            pb = discrete_yaw_bin_for_error(dp) if abs(dp) >= 0.2 else 4
            if self.snap_steps_done >= 4 or abs(self.accumulated_turn_deg) <= 1.5:
                self.state = "idle"
                self.cooldown_steps = 8
                self.post_dodge_rifle_hold_steps = 36
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), pkt, "reflex_snap_back"

        return False, UTILITY_MATCH_NOOP[:9], None, "idle"


class UtilityComboMicroController:
    """Layer-3 Muscle-Memory Micro-Controller ① (`~0.85-1.15s` Utility Throw -> Instant Gun Re-Equip -> Pop-Flash & Swing):
      - `combo_align` (1..6 steps): stops behind cover, drives smooth `<=12 deg/win` mouse to Layer-2 `lineup_yaw, lineup_pitch`.
        Immediately aborts in `0ms` if an enemy peeks into sight!
      - `combo_throw` (1 step): triggers `utility_slot in {1, 2, 3, 4}` (`fire=0, interact=0`).
      - `combo_reequip_swing` (6..12 steps): immediately outputs `utility_slot=0` (gun re-draws in `0.30s`), smooth-levels crosshair
        onto `post_flash_preaim_xz`, and for `Curveball (2/3)` wide-swings (`A`/`D`) out of cover right at the `0.60s` flash pop!
    """

    def __init__(self, valorant_sensitivity: float = 0.35, *, anti_self_blind_turn: bool = False):
        self.combo_mouse = ContinuousHIDMouseController(valorant_sensitivity=valorant_sensitivity)
        self.anti_self_blind_turn = bool(anti_self_blind_turn)
        self.reset()

    def reset(self) -> None:
        self.stage: str = "idle"
        self.plan: SafeUtilityLineupPlan | None = None
        self.stage_steps: int = 0
        self.self_flash_air_cooldown: int = 0
        self.combo_mouse.reset()

    @property
    def active(self) -> bool:
        return self.stage != "idle" and self.plan is not None

    def begin(self, plan: SafeUtilityLineupPlan) -> None:
        self.plan = plan
        self.stage = "combo_align"
        self.stage_steps = 0
        self.combo_mouse.reset()

    def abort_to_rifle(self) -> None:
        self.stage = "idle"
        self.plan = None
        self.stage_steps = 0

    def step(
        self,
        pose_info: dict | None,
        current_pitch_deg: float,
        inflight_look: tuple[float, float],
        mouse_ctrl,
        stabilizer,
        *,
        live_enemy_seen: bool,
    ) -> tuple[bool, tuple[int, ...], int, HIDMousePacket | None, str]:
        if self.self_flash_air_cooldown > 0:
            self.self_flash_air_cooldown -= 1

        if not self.active or self.plan is None:
            return False, UTILITY_MATCH_NOOP[:9], 0, None, "idle"

        # 0ms emergency abort if an enemy peeks before we release the utility!
        if live_enemy_seen and self.stage == "combo_align":
            self.abort_to_rifle()
            return False, UTILITY_MATCH_NOOP[:9], 0, None, "aborted_enemy_peek"

        pl = self.plan
        self.stage_steps += 1
        cur_yaw = float(pose_info["yaw"]) if (pose_info and pose_info.get("valid")) else pl.lineup_yaw_deg
        eff_yaw = wrap_deg(cur_yaw + float(inflight_look[0]))
        eff_pitch = float(current_pitch_deg) + float(inflight_look[1])

        if self.stage == "combo_align":
            y_err = wrap_deg(pl.lineup_yaw_deg - eff_yaw)
            p_err = pl.lineup_pitch_deg - eff_pitch
            pkt = self.combo_mouse.track_gaze(y_err, p_err, fast_slice=True)
            mouse_ctrl.prev_dyaw = pkt.dyaw_deg
            mouse_ctrl.prev_dpitch = pkt.dpitch_deg
            stabilizer.stabilize(0, 0, 0)
            yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
            align_y_tol = 1.3 if (self.anti_self_blind_turn and pl.utility_slot == 1) else 3.5
            align_p_tol = 0.75 if (self.anti_self_blind_turn and pl.utility_slot == 1) else 2.2
            max_align_st = 12 if (self.anti_self_blind_turn and pl.utility_slot == 1) else 10
            if (abs(y_err) <= align_y_tol and abs(p_err) <= align_p_tol) or self.stage_steps >= max_align_st:
                self.stage = "combo_throw"
                self.stage_steps = 0
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), 0, pkt, f"combo_align_{pl.intent_name}"

        if self.stage == "combo_throw":
            y_err = wrap_deg(pl.lineup_yaw_deg - eff_yaw)
            p_err = pl.lineup_pitch_deg - eff_pitch
            pkt = self.combo_mouse.track_gaze(y_err, p_err, fast_slice=True)
            mouse_ctrl.prev_dyaw = pkt.dyaw_deg
            mouse_ctrl.prev_dpitch = pkt.dpitch_deg
            stabilizer.stabilize(0, 0, 0)
            yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
            u_slot = int(pl.utility_slot)
            if u_slot in (2, 3):
                self.self_flash_air_cooldown = 18
            self.stage = "combo_reequip_swing"
            self.stage_steps = 0
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), u_slot, pkt, f"combo_throw_{UTILITY_SLOT_NAMES[u_slot]}"

        if self.stage == "combo_reequip_swing":
            # Immediate 0ms handoff back to rifle head-lock combat whenever a live enemy is visible on screen
            # (for Curveball when `anti_self_blind_turn` is enabled, hold until `stage_steps > 16` after the 0.78s pop so we never self-blind)!
            is_flash = pl.utility_slot in (2, 3)
            min_hold_before_abort = 16 if (is_flash and self.anti_self_blind_turn) else 0
            if live_enemy_seen and self.stage_steps > min_hold_before_abort:
                self.abort_to_rifle()
                return False, UTILITY_MATCH_NOOP[:9], 0, None, "flash_swing_handoff_combat"

            # Hold exact lineup yaw & pitch through the 0.22s physical release windup (`stage_steps <= 5`),
            # and for Curveball keep gaze safely shielded until AFTER the 0.22s + 0.60s = 0.82s (`17` step) fuse pops!
            flash_hold_end = 19 if self.anti_self_blind_turn else 16
            if self.stage_steps <= 5:
                pre_yaw = pl.lineup_yaw_deg
                target_pitch = pl.lineup_pitch_deg
            elif is_flash and self.stage_steps < flash_hold_end:
                if self.anti_self_blind_turn:
                    # Turn 88 deg opposite the Curveball bend direction while standing behind cover so 3D open-window / bounce pops NEVER blind self!
                    away_off = 88.0 if int(pl.utility_slot) == 2 else -88.0
                    pre_yaw = float(wrap_deg(pl.lineup_yaw_deg + away_off))
                else:
                    pre_yaw = pl.lineup_yaw_deg
                target_pitch = 0.0
            elif pose_info and pose_info.get("valid"):
                px, pz = float(pose_info["x"]), float(pose_info["z"])
                pre_yaw = math.degrees(math.atan2(pl.post_flash_preaim_xz[0] - px, -(pl.post_flash_preaim_xz[1] - pz)))
                target_pitch = 0.0
            else:
                pre_yaw = pl.lineup_yaw_deg
                target_pitch = 0.0
            y_err = wrap_deg(pre_yaw - eff_yaw)
            p_err = target_pitch - eff_pitch
            pkt = self.combo_mouse.track_gaze(y_err, p_err, fast_slice=True)
            mouse_ctrl.prev_dyaw = pkt.dyaw_deg
            mouse_ctrl.prev_dpitch = pkt.dpitch_deg
            yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4

            if is_flash and pl.post_flash_swing_strafe != 0 and flash_hold_end <= self.stage_steps <= (flash_hold_end + 5):
                st_f, st_s, st_m = stabilizer.stabilize(1, pl.post_flash_swing_strafe, 0)
            else:
                st_f, st_s, st_m = stabilizer.stabilize(0, 0, 0)

            max_steps = (flash_hold_end + 5) if is_flash else (11 if pl.utility_slot == 1 else 9)
            if self.stage_steps >= max_steps:
                self.abort_to_rifle()
            return True, (st_f, st_s, st_m, yb, pb, 0, 0, 0, 0), 0, pkt, f"combo_reequip_swing_{pl.intent_name}"

        self.abort_to_rifle()
        return False, UTILITY_MATCH_NOOP[:9], 0, None, "idle"


# ==============================================================================
# UNIFIED V30 POLICY, ACTOR, SMOOTHNESS AUDITOR & REALTIME CLIENT
# ==============================================================================

class HierarchicalAutonomousUtilityMatchPolicyV30(nn.Module):
    """Unified Stage `v30` Policy (`navigation-tactical-utility-match-lotus-v30`).
    Composes:
    - `v29`: `HierarchicalAutonomousMatchPolicyV29` (bit-exact `v28` 60Hz Smooth PPO + `v29` HUD & BO24 base)
    - `utility_hud_net`: `AutonomousUtilityMatchHudNet` (decodes 10 match heads + 4 utility HUD heads)
    - `visual_utility_net`: `VisualUtilityPerceptionNet` (decodes 3D incoming `FlashOrb`, `SmokeVolume`, `Molly`)
    - `utility_commander_net`: `MacroUtilityCommanderNet` (`60D` Layer-1 Macro Strategy & Utility Intent Actor-Critic)
    """

    schema = HIER_V30_SCHEMA

    def __init__(self, v29_policy: HierarchicalAutonomousMatchPolicyV29, seed: int = 701101):
        super().__init__()
        self.seed = int(seed)
        self.v29 = v29_policy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.utility_hud_net = AutonomousUtilityMatchHudNet(v29_policy.match_hud_net)
            self.visual_utility_net = VisualUtilityPerceptionNet()
            self.utility_commander_net = MacroUtilityCommanderNet(MACRO_V30_STATE_DIM)

    @property
    def v28(self) -> HierarchicalTacticalSmoothPPOPolicyV28:
        return self.v29.v28

    @property
    def duel_ac(self) -> TacticalDuelActorCriticNetV28:
        return self.v29.duel_ac

    def optimize_for_realtime_inference(self, device: str = "cuda") -> None:
        self.to(device).eval()
        self.v29.optimize_for_realtime_inference(device)
        if getattr(self, "_v30_rt_traced", False):
            return

        class _V30PerceptionStepWrapper(nn.Module):
            def __init__(self, hnet: AutonomousUtilityMatchHudNet, vnet: VisualUtilityPerceptionNet):
                super().__init__()
                self.hnet = hnet
                self.vnet = vnet

            def forward(self, rgb_u8_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                out = self.hnet(rgb_u8_4d)
                hud_vec = torch.cat([
                    F.softmax(out["side_logits"][0].float(), dim=-1),
                    F.softmax(out["phase_logits"][0].float(), dim=-1),
                    F.softmax(out["weapon_logits"][0].float(), dim=-1),
                    F.softmax(out["shield_logits"][0].float(), dim=-1),
                    F.softmax(out["credits_logits"][0].float(), dim=-1),
                    F.softmax(out["spike_logits"][0].float(), dim=-1),
                    F.softmax(out["ally_alive_logits"][0].float(), dim=-1),
                    F.softmax(out["enemy_alive_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["flags_logits"][0].float()),
                    F.softmax(out["smoke_charge_logits"][0].float(), dim=-1),
                    F.softmax(out["molly_charge_logits"][0].float(), dim=-1),
                    F.softmax(out["flash_charge_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["in_hand_logit"][0].float()),
                ], dim=0)
                v_out = self.vnet(rgb_u8_4d)[0].float()
                return hud_vec, v_out

        with torch.no_grad():
            drgb4 = torch.randint(0, 255, (1, 3, 150, 280), dtype=torch.uint8, device=device)
            dmst = torch.zeros((1, MACRO_V30_STATE_DIM), dtype=torch.float32, device=device)
            self.utility_hud_net(drgb4)
            self.visual_utility_net(drgb4)
            self.utility_commander_net(dmst)
            try:
                tr_p = torch.jit.trace(_V30PerceptionStepWrapper(self.utility_hud_net, self.visual_utility_net).eval(), (drgb4,), check_trace=False)
                object.__setattr__(self, "_fast_v30_percept", tr_p)
            except Exception:
                object.__setattr__(self, "_fast_v30_percept", None)
            fp = getattr(self, "_fast_v30_percept", None)
            for _ in range(3):
                if fp is not None:
                    fp(drgb4)
                self.utility_commander_net(dmst)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
        self._v30_rt_traced = True

    def decode_screen_and_3d_utility(
        self,
        rgb_u8: np.ndarray,
        device: str,
        *,
        self_flash_air_cooldown: int = 0,
    ) -> tuple[DecodedUtilityMatchScreenState, VisualFieldUtilityState]:
        with torch.no_grad():
            rgb_w = rgb_u8 if rgb_u8.flags.writeable else np.array(rgb_u8, copy=True)
            rc4 = torch.from_numpy(rgb_w).to(device).permute(2, 0, 1)[None]
            fp = getattr(self, "_fast_v30_percept", None)
            if fp is not None:
                h_t, v_t = fp(rc4)
                vec = h_t.cpu().numpy()
                v_np = v_t.cpu().numpy()
            else:
                out = self.utility_hud_net(rc4)
                vec = torch.cat([
                    F.softmax(out["side_logits"][0].float(), dim=-1),
                    F.softmax(out["phase_logits"][0].float(), dim=-1),
                    F.softmax(out["weapon_logits"][0].float(), dim=-1),
                    F.softmax(out["shield_logits"][0].float(), dim=-1),
                    F.softmax(out["credits_logits"][0].float(), dim=-1),
                    F.softmax(out["spike_logits"][0].float(), dim=-1),
                    F.softmax(out["ally_alive_logits"][0].float(), dim=-1),
                    F.softmax(out["enemy_alive_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["flags_logits"][0].float()),
                    F.softmax(out["smoke_charge_logits"][0].float(), dim=-1),
                    F.softmax(out["molly_charge_logits"][0].float(), dim=-1),
                    F.softmax(out["flash_charge_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["in_hand_logit"][0].float()),
                ], dim=0).cpu().numpy()
                v_np = self.visual_utility_net(rc4)[0].float().cpu().numpy()

        c_idx = int(np.argmax(vec[13:22]))
        sc30 = DecodedUtilityMatchScreenState(
            side=SIDE_NAMES[int(np.argmax(vec[0:2]))],
            phase=PHASE_NAMES[int(np.argmax(vec[2:6]))],
            weapon=WEAPON_NAMES[int(np.argmax(vec[6:10]))],
            shield=SHIELD_NAMES[int(np.argmax(vec[10:13]))],
            credits_bracket=c_idx,
            min_credits_est=int(CREDITS_BRACKET_MINS[c_idx]),
            spike_status=SPIKE_HUD_NAMES[int(np.argmax(vec[22:25]))],
            ally_alive=int(np.argmax(vec[25:31])),
            enemy_alive=int(np.argmax(vec[31:37])),
            is_force_round=bool(vec[37] >= 0.50),
            spike_critical_lt7s=bool(vec[38] >= 0.50),
            smoke_charges=int(np.argmax(vec[39:41])),
            molly_charges=int(np.argmax(vec[41:43])),
            flash_charges=int(np.argmax(vec[43:46])),
            ability_in_hand=bool(vec[46] >= 0.50),
            probs_vec47=vec.astype(np.float32),
        )
        vis_u = FirstPersonVisualUtilityDetector.inspect_viewport(
            rgb_w,
            v_np,
            self_flash_air_cooldown=self_flash_air_cooldown,
        )
        return sc30, vis_u


class HierarchicalAutonomousUtilityMatchActorV30:
    """Zero-External-Task-Injection 3-Layer Autonomous Utility & BO24 Match Actor (`v30`).
    - Strictly `0` external `RoundTaskIntent`, `role`, `site`, `plant_spot_xz`, `credits`, or `info` arguments!
    - Coordinates Shared Perception Base -> Layer-1 Macro Strategy Brain -> Layer-2 Spatial/Lineup Safety Planner ->
      Layer-3 Motor & Reflex Execution Chassis (`11D` action + continuous `60Hz` `look_deg`).
    """

    def __init__(
        self,
        localizer,
        model: HierarchicalAutonomousUtilityMatchPolicyV30,
        device: str = "cpu",
        *,
        map_version: str = "d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2",
        layer: str = "lotus-full-ground",
        enable_shadow_pie: bool = True,
        valorant_sensitivity: float = 0.35,
        shadow_static_data=None,
    ):
        self.localizer = localizer
        self.model = model
        self.device = device
        self.v29_actor = HierarchicalAutonomousMatchActorV29(
            localizer,
            model.v29,
            device=device,
            map_version=map_version,
            layer=layer,
            enable_shadow_pie=enable_shadow_pie,
            valorant_sensitivity=valorant_sensitivity,
            shadow_static_data=shadow_static_data,
        )
        self.layer1_brain = Layer1MacroStrategyBrain()
        self.layer2_planner = Layer2SpatialLineupSafetyPlanner()
        self.layer3_combo = UtilityComboMicroController(valorant_sensitivity=valorant_sensitivity)
        self.layer3_reflex = VisualAntiFlashReflexController(deg_per_count=0.07 * float(valorant_sensitivity))

        self._episode_id: str | None = None
        self._last_visual_round: int = 0
        self._last_nonblind_phase: str = "buy_phase"
        self._buy_vote_buf30: deque = deque(maxlen=5)
        self._buy_cooldown30: int = 0
        self._last_molly_throw_step30: int = -999
        self._last_submitted_act11: tuple[int, ...] | None = None

    def _reset_v30_round_layers(self) -> None:
        self.layer1_brain.reset_round()
        self.layer3_combo.reset()
        self.layer3_reflex.reset()
        self._buy_vote_buf30.clear()
        self._buy_cooldown30 = 0
        self._last_molly_throw_step30 = -999

    def _build_macro_v30_state_vec(
        self,
        sc30: DecodedUtilityMatchScreenState,
        vis_u: VisualFieldUtilityState,
        pose_xz: tuple[float, float] | None,
        team_info: dict,
    ) -> np.ndarray:
        base48 = self.v29_actor._build_macro_state_vec(sc30.to_v29_screen_state(), pose_xz, team_info)
        extra12 = np.array([
            float(sc30.smoke_charges),
            float(sc30.molly_charges),
            float(sc30.flash_charges) * 0.5,
            1.0 if sc30.ability_in_hand else 0.0,
            1.0 if vis_u.incoming_enemy_flash else 0.0,
            float(np.clip(vis_u.flash_yaw_offset_deg / 55.0, -1.0, 1.0)),
            float(vis_u.smoke_ahead_prob),
            float(vis_u.molly_ahead_prob),
            1.0 if self.layer1_brain.smoked_this_round else 0.0,
            1.0 if self.layer1_brain.mollied_this_round else 0.0,
            float(min(2, self.layer1_brain.flashes_requested_this_round)) * 0.5,
            1.0 if self.layer3_combo.active else 0.0,
        ], dtype=np.float32)
        return np.concatenate([base48, extra12], axis=0)

    def decide(
        self,
        obs11: PublicUtilityMatchObservation,
        *,
        stochastic: bool = False,
        executed_look_deg: tuple[float, float] | None = None,
        inflight_look_override: tuple[float, float] | None = None,
        inflight_act11_override: tuple[int, ...] | None = None,
        predecoded_sc30_vis_u: tuple[DecodedUtilityMatchScreenState, VisualFieldUtilityState] | None = None,
    ) -> tuple[tuple[int, ...], dict]:
        if obs11.episode_id != self._episode_id:
            self._episode_id = obs11.episode_id
            self._last_visual_round = 0
            self._reset_v30_round_layers()
            self._last_submitted_act11 = None

        # ------------------------------------------------------------------
        # 0. Shared Pure-Screen Perception Base (`280x150` RGB + `224x224` Minimap)
        # ------------------------------------------------------------------
        if predecoded_sc30_vis_u is not None:
            sc30, vis_u = predecoded_sc30_vis_u
        else:
            sc30, vis_u = self.model.decode_screen_and_3d_utility(
                obs11.rgb,
                self.device,
                self_flash_air_cooldown=self.layer3_combo.self_flash_air_cooldown,
            )
        if vis_u.screen_blind_whiteout and self._last_nonblind_phase in ("round_active", "post_plant"):
            sc30 = DecodedUtilityMatchScreenState(
                side=sc30.side,
                phase=self._last_nonblind_phase,
                weapon=sc30.weapon,
                shield=sc30.shield,
                credits_bracket=sc30.credits_bracket,
                min_credits_est=sc30.min_credits_est,
                spike_status=sc30.spike_status,
                ally_alive=sc30.ally_alive,
                enemy_alive=sc30.enemy_alive,
                is_force_round=sc30.is_force_round,
                spike_critical_lt7s=sc30.spike_critical_lt7s,
                smoke_charges=sc30.smoke_charges,
                molly_charges=sc30.molly_charges,
                flash_charges=sc30.flash_charges,
                ability_in_hand=sc30.ability_in_hand,
                probs_vec47=sc30.probs_vec47,
            )
        else:
            self._last_nonblind_phase = sc30.phase

        # Step underlying v29/v28 chassis for round-boundary reset, minimap friendly tracking, self-localization & rifle baseline
        obs10 = obs11.to_10d_match_obs()
        inf10 = inflight_act11_override[:10] if inflight_act11_override is not None else None
        act10_base, dec29 = self.v29_actor.decide(
            obs10,
            stochastic=stochastic,
            executed_look_deg=executed_look_deg,
            inflight_look_override=inflight_look_override,
            inflight_act10_override=inf10,
            predecoded_screen_state=sc30.to_v29_screen_state(),
        )
        act9_base = act10_base[:9]
        if int(dec29.get("visual_round", 0)) != self._last_visual_round:
            self._last_visual_round = int(dec29.get("visual_round", 0))
            self._reset_v30_round_layers()

        # Settlement phase: calm neutral hold
        if sc30.phase == "settlement":
            act11 = UTILITY_MATCH_NOOP
            self._last_submitted_act11 = act11
            return act11, {
                **dec29,
                "controller": "three-layer-autonomous-utility-match-v30",
                "visual_smoke_charges": sc30.smoke_charges,
                "visual_molly_charges": sc30.molly_charges,
                "visual_flash_charges": sc30.flash_charges,
                "visual_ability_in_hand": sc30.ability_in_hand,
                "layer1_utility_intent": "intent_none",
                "layer2_veto_reason": "settlement",
                "layer3_mode": "settlement_hold",
                "reflex_dodge_active": False,
                "utility_cmd": 0,
                "utility_name": "gun_ready",
                "buy_cmd": 0,
                "buy_name": "none",
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 1. Layer 1 (Top Layer): Weapon-First Economy + Surplus Utility Shop & Macro Utility Intent
        # ------------------------------------------------------------------
        if sc30.phase == "buy_phase":
            if self._buy_cooldown30 > 0:
                buy_cmd30 = 0
                self._buy_cooldown30 -= 1
            else:
                self._buy_vote_buf30.append((
                    sc30.weapon,
                    sc30.shield,
                    sc30.credits_bracket,
                    sc30.is_force_round,
                    sc30.smoke_charges,
                    sc30.molly_charges,
                    sc30.flash_charges,
                ))
                if len(self._buy_vote_buf30) >= 3:
                    voted = DecodedUtilityMatchScreenState(
                        side=sc30.side,
                        phase=sc30.phase,
                        weapon=Counter(v[0] for v in self._buy_vote_buf30).most_common(1)[0][0],
                        shield=Counter(v[1] for v in self._buy_vote_buf30).most_common(1)[0][0],
                        credits_bracket=int(Counter(v[2] for v in self._buy_vote_buf30).most_common(1)[0][0]),
                        min_credits_est=int(CREDITS_BRACKET_MINS[int(Counter(v[2] for v in self._buy_vote_buf30).most_common(1)[0][0])]),
                        spike_status=sc30.spike_status,
                        ally_alive=sc30.ally_alive,
                        enemy_alive=sc30.enemy_alive,
                        is_force_round=bool(Counter(v[3] for v in self._buy_vote_buf30).most_common(1)[0][0]),
                        spike_critical_lt7s=sc30.spike_critical_lt7s,
                        smoke_charges=int(Counter(v[4] for v in self._buy_vote_buf30).most_common(1)[0][0]),
                        molly_charges=int(Counter(v[5] for v in self._buy_vote_buf30).most_common(1)[0][0]),
                        flash_charges=int(Counter(v[6] for v in self._buy_vote_buf30).most_common(1)[0][0]),
                        ability_in_hand=sc30.ability_in_hand,
                        probs_vec47=sc30.probs_vec47,
                    )
                    allow_pistol = (self.v29_actor.visual_round_index == 1) or self.v29_actor._just_swapped_sides
                    buy_cmd30 = compute_optimal_v30_economy_and_utility_buy(voted, allow_pistol_armor=allow_pistol)
                    if buy_cmd30 > 0:
                        self._buy_cooldown30 = 1
                        self._buy_vote_buf30.clear()
                else:
                    buy_cmd30 = 0
        else:
            buy_cmd30 = 0
            self._buy_cooldown30 = 0
            self._buy_vote_buf30.clear()

        pose_info = dec29.get("pose") if dec29.get("pose", {}).get("valid") else self.v29_actor._cur_pose_for_veto
        pose_xz = (float(pose_info["x"]), float(pose_info["z"])) if (pose_info and pose_info.get("valid")) else None
        a28 = self.v29_actor.v28_actor
        cur_pitch_deg = float(a28.proprio.pitch_deg)
        inf_lk = inflight_look_override if inflight_look_override is not None else (0.0, 0.0)

        # ------------------------------------------------------------------
        # 3A. Layer-3 Priority 0 (Spinal Survival Reflex): Visual Anti-Flash Dodge Reflex!
        #     Bypasses Layer 1 & Layer 2 immediately when an incoming enemy FlashOrb appears on screen!
        # ------------------------------------------------------------------
        reflex_on, reflex_act9, reflex_pkt, reflex_tag = self.layer3_reflex.step(vis_u, cur_pitch_deg)
        if reflex_on and reflex_pkt is not None:
            self.layer1_brain.dodged_enemy_flash_this_round = True
            if self.layer3_combo.stage == "combo_align":
                self.layer3_combo.abort_to_rifle()
            st_f, st_s, st_m = a28.stabilizer.stabilize(reflex_act9[0], reflex_act9[1], reflex_act9[2])
            act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, *reflex_act9[3:], 0, 0))
            self._last_submitted_act11 = act11
            return act11, {
                **dec29,
                "controller": "three-layer-autonomous-utility-match-v30",
                "look_deg": (reflex_pkt.dyaw_deg, reflex_pkt.dpitch_deg),
                "hid_mouse": (reflex_pkt.mouse_dx, reflex_pkt.mouse_dy),
                "visual_smoke_charges": sc30.smoke_charges,
                "visual_molly_charges": sc30.molly_charges,
                "visual_flash_charges": sc30.flash_charges,
                "visual_ability_in_hand": sc30.ability_in_hand,
                "incoming_enemy_flash": vis_u.incoming_enemy_flash,
                "layer1_utility_intent": "preempted_by_spinal_reflex",
                "layer2_veto_reason": "reflex_override",
                "layer3_mode": reflex_tag,
                "reflex_dodge_active": True,
                "utility_cmd": 0,
                "utility_name": "gun_ready",
                "buy_cmd": 0,
                "buy_name": "none",
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 1B & 2. Layer-1 Utility Trigger Intent -> Layer-2 Spatial & Lineup Safety Gate
        # ------------------------------------------------------------------
        team_info = {
            "guard_allies_world": self.v29_actor._cur_allies_world_for_veto,
            "allies_world": self.v29_actor._cur_allies_world_for_veto,
            "allies_span_world": [],
            "allies_count_A": self.v29_actor.team_tracker.allies_count_A,
            "allies_count_B": self.v29_actor.team_tracker.allies_count_B,
            "ally_combat_A": self.v29_actor.team_tracker.latched_ally_combat_A,
            "ally_combat_B": self.v29_actor.team_tracker.latched_ally_combat_B,
            "ally_death_A": self.v29_actor.team_tracker.latched_ally_death_A,
            "ally_death_B": self.v29_actor.team_tracker.latched_ally_death_B,
            "dropped_spike_xz": self.v29_actor.team_tracker.last_dropped_spike_xz,
        }

        macro30_state = self._build_macro_v30_state_vec(sc30, vis_u, pose_xz, team_info)
        with torch.no_grad():
            ms_t = torch.from_numpy(macro30_state).to(self.device)[None]
            _, _, util_logits, util_val_t = self.model.utility_commander_net(ms_t)
            if stochastic:
                u_dist = Categorical(logits=util_logits[0])
                u_sample = u_dist.sample()
                learned_u_intent = int(u_sample.cpu().item())
                u_logp = float(u_dist.log_prob(u_sample).cpu().item())
            else:
                learned_u_intent = int(util_logits[0].argmax(dim=-1).cpu().item())
                u_logp = 0.0
            u_val = float(util_val_t[0].cpu().item())

        cur_role = a28.intent.role
        cur_site = a28.intent.site
        enemy_prob = float(dec29.get("enemy_prob", 0.0))
        under_fire = bool(dec29.get("under_fire", False))
        live_enemy_seen = bool(
            a28.in_combat
            or enemy_prob >= 0.80
            or (vis_u.enemy_crimson_pixels >= 14 and (enemy_prob >= 0.22 or vis_u.enemy_crimson_pixels >= 42))
            or under_fire
        )
        planting_or_defusing = bool(int(act9_base[8]) == 1)

        l1_intent_idx = 0
        l2_veto_reason = "combo_in_progress" if self.layer3_combo.active else "no_intent"

        if (
            not self.layer3_combo.active
            and self.layer3_reflex.post_dodge_rifle_hold_steps <= 0
            and sc30.phase in ("round_active", "post_plant")
        ):
            l1_intent_idx = self.layer1_brain.select_utility_intent(
                sc30,
                cur_role,
                cur_site,
                pose_xz,
                self.v29_actor._round_step_idx,
                learned_u_intent,
            )
            if l1_intent_idx > 0:
                plan = self.layer2_planner.plan_safe_utility_lineup(
                    l1_intent_idx,
                    sc30,
                    vis_u,
                    pose_info,
                    team_info,
                    a28.nav_actor.shadow_map,
                    site=cur_site,
                    planted_spot_hint_xz=a28.own_planted_pose_xz,
                    in_combat=a28.in_combat,
                    enemy_prob=enemy_prob,
                    under_fire=under_fire,
                    is_planting_or_defusing=planting_or_defusing,
                )
                l2_veto_reason = plan.veto_reason
                if plan.approved:
                    self.layer3_combo.begin(plan)

        # ------------------------------------------------------------------
        # 3B. Layer-3 Micro-Controller ①: Utility Throw -> Gun Re-Equip -> Pop-Flash & Swing
        # ------------------------------------------------------------------
        if self.layer3_combo.active:
            combo_on, combo_act9, u_cmd, combo_pkt, combo_tag = self.layer3_combo.step(
                pose_info,
                cur_pitch_deg,
                inf_lk,
                a28.mouse,
                a28.stabilizer,
                live_enemy_seen=live_enemy_seen,
            )
            if combo_on and combo_pkt is not None:
                if u_cmd > 0:
                    self.layer1_brain.last_utility_step = self.v29_actor._round_step_idx
                    if u_cmd == 1:
                        self.layer1_brain.smoked_this_round = True
                    elif u_cmd in (2, 3):
                        self.layer1_brain.flashes_requested_this_round += 1
                    elif u_cmd == 4:
                        self.layer1_brain.mollied_this_round = True
                        self._last_molly_throw_step30 = int(self.v29_actor._round_step_idx)

                act11 = tactical_utility_match_action_11d((*combo_act9, int(buy_cmd30), int(u_cmd)))
                self._last_submitted_act11 = act11
                return act11, {
                    **dec29,
                    "controller": "three-layer-autonomous-utility-match-v30",
                    "look_deg": (combo_pkt.dyaw_deg, combo_pkt.dpitch_deg),
                    "hid_mouse": (combo_pkt.mouse_dx, combo_pkt.mouse_dy),
                    "visual_smoke_charges": sc30.smoke_charges,
                    "visual_molly_charges": sc30.molly_charges,
                    "visual_flash_charges": sc30.flash_charges,
                    "visual_ability_in_hand": sc30.ability_in_hand,
                    "incoming_enemy_flash": vis_u.incoming_enemy_flash,
                    "layer1_utility_intent": UTILITY_INTENT_NAMES[l1_intent_idx],
                    "layer2_veto_reason": l2_veto_reason,
                    "layer3_mode": combo_tag,
                    "reflex_dodge_active": False,
                    "utility_cmd": int(u_cmd),
                    "utility_name": UTILITY_SLOT_NAMES[int(u_cmd)],
                    "buy_cmd": int(buy_cmd30),
                    "buy_name": BUY_V30_NAMES[int(buy_cmd30)],
                    "macro30_state": macro30_state if stochastic else None,
                    "macro30_logp": u_logp,
                    "macro30_value": u_val,
                    "predicted_action": act11,
                }

        # ------------------------------------------------------------------
        # 3C. Standard Layer-3 Omnidirectional Navigation + 2D Shadow Pie-Slicing + Counter-Strafe Rifle Chassis
        # ------------------------------------------------------------------
        # Hold Defender anchor stationary for 5.75s (115 steps) after throwing a 4.5s HotHands stall Molly so patrol never walks into own fire!
        if (
            sc30.side == "defender"
            and sc30.phase == "round_active"
            and (int(self.v29_actor._round_step_idx) - self._last_molly_throw_step30) <= 115
            and not a28.in_combat
            and int(act9_base[6]) == 0
            and int(act9_base[8]) == 0
        ):
            a28.stabilizer.stabilize(0, 0, 0)
            act9_base = (0, 0, 0, *act9_base[3:])
        act11 = tactical_utility_match_action_11d((*act9_base, int(buy_cmd30), 0))
        self._last_submitted_act11 = act11
        return act11, {
            **dec29,
            "controller": "three-layer-autonomous-utility-match-v30",
            "visual_smoke_charges": sc30.smoke_charges,
            "visual_molly_charges": sc30.molly_charges,
            "visual_flash_charges": sc30.flash_charges,
            "visual_ability_in_hand": sc30.ability_in_hand,
            "incoming_enemy_flash": vis_u.incoming_enemy_flash,
            "layer1_utility_intent": UTILITY_INTENT_NAMES[l1_intent_idx],
            "layer2_veto_reason": l2_veto_reason,
            "layer3_mode": str(dec29.get("phase", "rifle_navigation")),
            "reflex_dodge_active": False,
            "utility_cmd": 0,
            "utility_name": "gun_ready",
            "buy_cmd": int(buy_cmd30),
            "buy_name": BUY_V30_NAMES[int(buy_cmd30)],
            "macro30_state": macro30_state if stochastic else None,
            "macro30_logp": u_logp,
            "macro30_value": u_val,
            "predicted_action": act11,
        }


def audit_trajectory_smoothness_v30(
    step_actions9: list[tuple[int, ...]],
    subtick_dyaws_deg: list[float],
    subtick_dpitchs_deg: list[float],
    pose_xz_trace: list[tuple[float, float]],
    subtick_is_reflex_dodge: list[bool] | None = None,
) -> dict:
    """Gate V30-5 Smoothness Auditor:
    - Audits `<150ms` directional twitch & `<250ms` crouch toggle (`twitch_rate <= 0.10%`);
    - Separates normal cruise/pie-slice/combat `60Hz` sub-ticks (`non_dodge_jumps_gt_4p5_deg == 0`) from
      emergency `150-200ms` Anti-Flash Dodge wrist flicks (`dodge_jumps_gt_14p0_deg == 0`, verifying smooth `60Hz`
      `[0.32, 0.36, 0.32]` bell-curve acceleration with zero single-tick teleports!).
    """
    n_steps = max(1, len(step_actions9))
    dir_reversals_lt_150ms = 0
    crouch_toggles_lt_250ms = 0

    for axis in (0, 1):
        last_dir = 0
        gap_since_last = 99
        for a in step_actions9:
            v = int(a[axis])
            if v == 0:
                gap_since_last += 1
            else:
                if last_dir != 0 and v != last_dir and gap_since_last < 3:
                    dir_reversals_lt_150ms += 1
                last_dir = v
                gap_since_last = 1

    prev_crouch = False
    crouch_run = 99
    for a in step_actions9:
        c_now = (int(a[2]) == 2)
        if c_now != prev_crouch:
            if crouch_run < 5:
                crouch_toggles_lt_250ms += 1
            prev_crouch = c_now
            crouch_run = 1
        else:
            crouch_run += 1

    total_twitches = dir_reversals_lt_150ms + crouch_toggles_lt_250ms
    twitch_rate = total_twitches / float(n_steps)

    flags = subtick_is_reflex_dodge if (subtick_is_reflex_dodge is not None and len(subtick_is_reflex_dodge) == len(subtick_dyaws_deg)) else [False] * len(subtick_dyaws_deg)
    non_dodge_jumps_gt_4p5 = 0
    dodge_jumps_gt_14p0 = 0
    max_non_dodge_deg = 0.0
    max_dodge_deg = 0.0

    for dy, dp, is_d in zip(subtick_dyaws_deg, subtick_dpitchs_deg, flags):
        m = max(abs(float(dy)), abs(float(dp)))
        if is_d:
            max_dodge_deg = max(max_dodge_deg, m)
            if m > 14.0001:
                dodge_jumps_gt_14p0 += 1
        else:
            max_non_dodge_deg = max(max_non_dodge_deg, m)
            if m > 4.5001:
                non_dodge_jumps_gt_4p5 += 1

    pose_jumps_gt_0p45 = 0
    max_pose_step_m = 0.0
    for i in range(1, len(pose_xz_trace)):
        d = math.hypot(pose_xz_trace[i][0] - pose_xz_trace[i - 1][0], pose_xz_trace[i][1] - pose_xz_trace[i - 1][1])
        max_pose_step_m = max(max_pose_step_m, d)
        if d > 0.4501:
            pose_jumps_gt_0p45 += 1

    return {
        "steps": len(step_actions9),
        "dir_reversals_lt_150ms": dir_reversals_lt_150ms,
        "crouch_toggles_lt_250ms": crouch_toggles_lt_250ms,
        "total_twitches": total_twitches,
        "twitch_rate": round(twitch_rate, 6),
        "subticks_60hz": len(subtick_dyaws_deg),
        "non_dodge_subtick_jumps_gt_4p5_deg": non_dodge_jumps_gt_4p5,
        "max_non_dodge_subtick_deg": round(max_non_dodge_deg, 4),
        "dodge_subtick_jumps_gt_14p0_deg": dodge_jumps_gt_14p0,
        "max_dodge_subtick_deg": round(max_dodge_deg, 4),
        "pose_jumps_gt_0p45m": pose_jumps_gt_0p45,
        "max_pose_step_m": round(max_pose_step_m, 4),
    }


class SmoothUtilityMatchRealtimeClientV30:
    """11D `sequence-realtime-v1` client carrying continuous `60Hz` sub-tick `look_deg = [dyaw_deg, dpitch_deg]`
    across continuous multi-round BO24 utility matches (including BuyPhase gun/utility shop, utility casts, anti-flash flicks, & R12->R13 halftime swap).
    """

    def __init__(self, rpc):
        from valorant_lab.sequence.realtime_client import RealtimeClient
        self._inner = RealtimeClient(rpc)
        self._accepted_look_cmd: dict | None = None
        self._accepted_act11: tuple[int, ...] | None = None

    @property
    def frame(self):
        return self._inner.frame

    @property
    def last_receipt(self):
        return self._inner.last_receipt

    @property
    def skipped_observations(self) -> int:
        return int(self._inner.skipped_observations)

    def _with_11d_sizes(self, fn, *args, **kwargs):
        import valorant_lab.sequence.realtime_client as rc

        def _checked_11d(values):
            vals = [int(v) for v in values]
            if len(vals) != 11 or any(not (0 <= v < n) for v, n in zip(vals, UTILITY_MATCH_ACTION_SIZES)):
                raise ValueError(f"Expected 11D categorical tactical utility match action, got {vals}")
            return vals

        old_sizes, old_noop, old_chk = rc.SIZES, rc.NOOP, rc.checked_action
        try:
            rc.SIZES = UTILITY_MATCH_ACTION_SIZES
            rc.NOOP = UTILITY_MATCH_NOOP
            rc.checked_action = _checked_11d
            return fn(*args, **kwargs)
        finally:
            rc.SIZES, rc.NOOP, rc.checked_action = old_sizes, old_noop, old_chk

    def reset_match(self, seed: int, match_spec: dict | None = None):
        self._accepted_look_cmd = None
        self._accepted_act11 = None

        def _do():
            self._inner.last_closure = None
            self._inner.frame = None
            self._inner.action_id = self._inner.skipped_observations = 0
            self._inner._scheduled = None
            kwargs = {"seed": int(seed)}
            if match_spec is not None:
                kwargs["match_spec"] = match_spec
            raw = self._inner.rpc.call("realtime_reset", **kwargs)
            fr = self._inner._accept(raw, new_generation=True)
            self._inner._before_start = fr is not None and fr["tick"] == 0
            self._inner._reset_seed = int(seed)
            return fr

        return self._with_11d_sizes(_do)

    def start(self):
        self._accepted_look_cmd = None
        self._accepted_act11 = None
        return self._with_11d_sizes(self._inner.start)

    def exchange_continuous(self, action11: tuple[int, ...], look_deg: tuple[float, float]) -> dict:
        act_valid = tactical_utility_match_action_11d(action11)
        lk = [round(float(look_deg[0]), 4), round(float(look_deg[1]), 4)]

        def _do():
            c = self._inner.command(act_valid)
            c["look_deg"] = lk
            fr = self._inner._accept(self._inner.rpc.call("realtime_exchange", action=c, after_tick=self._inner.frame["tick"]))
            rcp = self._inner.last_receipt
            is_acc = bool(
                rcp
                and rcp.get("disposition") == "accepted"
                and rcp.get("action_id") == c["action_id"]
                and rcp.get("epoch") == c["epoch"]
                and rcp.get("episode") == c["episode"]
            )
            self._inner._scheduled = c if is_acc else None
            self._accepted_look_cmd = c if is_acc else None
            self._accepted_act11 = act_valid if is_acc else None
            return fr

        return self._with_11d_sizes(_do)

    def current_inflight_look_deg(self) -> tuple[float, float]:
        c, f = self._accepted_look_cmd, self.frame
        if (
            c is None or f is None or f.get("terminated") or f.get("truncated")
            or (c["epoch"], c["episode"]) != (f["epoch"], f["episode"])
            or c["start"] != f["tick"] or c["end"] != f["tick"] + 3
        ):
            return (0.0, 0.0)
        lk = c.get("look_deg", [0.0, 0.0])
        return (float(lk[0]), float(lk[1]))

    def current_inflight_action11(self) -> tuple[int, ...] | None:
        c, f = self._accepted_look_cmd, self.frame
        if (
            c is None or self._accepted_act11 is None or f is None or f.get("terminated") or f.get("truncated")
            or (c["epoch"], c["episode"]) != (f["epoch"], f["episode"])
            or c["start"] != f["tick"] or c["end"] != f["tick"] + 3
        ):
            return None
        return self._accepted_act11

    def pause(self):
        return self._inner.pause()


def save_hierarchical_v30_checkpoint(
    path: str | Path,
    model: HierarchicalAutonomousUtilityMatchPolicyV30,
    v23_base_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V30_SCHEMA,
        "observation": UTILITY_MATCH_OBS_VERSION,
        "hud": HUD,
        "seed": int(model.seed),
        "v23_base": v23_base_dict,
        "combat_net": {k: v.detach().cpu() for k, v in model.v29.combat_net.state_dict().items()},
        "round_net": {k: v.detach().cpu() for k, v in model.v29.round_net.state_dict().items()},
        "duel_ac": {k: v.detach().cpu() for k, v in model.v29.duel_ac.state_dict().items()},
        "match_hud_net": {k: v.detach().cpu() for k, v in model.v29.match_hud_net.state_dict().items()},
        "commander_net": {k: v.detach().cpu() for k, v in model.v29.commander_net.state_dict().items()},
        "utility_hud_net": {k: v.detach().cpu() for k, v in model.utility_hud_net.state_dict().items()},
        "visual_utility_net": {k: v.detach().cpu() for k, v in model.visual_utility_net.state_dict().items()},
        "utility_commander_net": {k: v.detach().cpu() for k, v in model.utility_commander_net.state_dict().items()},
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_v30_from_v29_checkpoint(
    v29_ckpt_path: str | Path,
    device: str = "cpu",
    seed: int = 701101,
) -> tuple[HierarchicalAutonomousUtilityMatchPolicyV30, dict]:
    saved = torch.load(v29_ckpt_path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V29_SCHEMA:
        raise ValueError(f"Expected {HIER_V29_SCHEMA}, got {saved.get('schema')}")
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
    rnet = RoundVisualSpikeAndHudNet()
    rnet.load_state_dict(saved["round_net"], strict=True)
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav_v23, cnet, rnet, seed=int(saved["seed"]))
    pol28.duel_ac.load_state_dict(saved["duel_ac"], strict=True)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=int(saved["seed"]))
    pol29.match_hud_net.load_state_dict(saved["match_hud_net"], strict=True)
    pol29.commander_net.load_state_dict(saved["commander_net"], strict=True)

    model30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=seed)
    model30.to(device).eval()
    return model30, vb


def load_hierarchical_v30_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
) -> HierarchicalAutonomousUtilityMatchPolicyV30:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v30 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V30_SCHEMA or saved.get("observation") != UTILITY_MATCH_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v30 utility match checkpoint protocol")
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
    rnet = RoundVisualSpikeAndHudNet()
    rnet.load_state_dict(saved["round_net"], strict=True)
    pol28 = HierarchicalTacticalSmoothPPOPolicyV28(nav_v23, cnet, rnet, seed=int(saved["seed"]))
    pol28.duel_ac.load_state_dict(saved["duel_ac"], strict=True)
    pol29 = HierarchicalAutonomousMatchPolicyV29(pol28, seed=int(saved["seed"]))
    pol29.match_hud_net.load_state_dict(saved["match_hud_net"], strict=True)
    pol29.commander_net.load_state_dict(saved["commander_net"], strict=True)

    model30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=int(saved["seed"]))
    model30.utility_hud_net.load_state_dict(saved["utility_hud_net"], strict=True)
    model30.visual_utility_net.load_state_dict(saved["visual_utility_net"], strict=True)
    model30.utility_commander_net.load_state_dict(saved["utility_commander_net"], strict=True)
    model30.requires_grad_(False)
    model30.to(device).eval()
    return model30
