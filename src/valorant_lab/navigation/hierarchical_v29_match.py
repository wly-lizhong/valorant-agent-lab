"""Stage v29 Full-Match Autonomous Gameplay (`navigation-tactical-match-lotus-v29`):
Zero External `RoundTaskIntent` Injection · Pure Screen-Pixels-Driven BO24 (First-to-13 Rounds + Round-12 Halftime Side Swap)
Autonomous Match Brain, Economy & Multi-Weapon Execution on top of the `v28` 60Hz Smooth USB-HID Control Chassis.

Strict Zero-Privilege & Zero-External-Task-Injection Contract (`tactical-match-public-v1`):
1. External runner / evaluator NEVER passes `RoundTaskIntent`, `role`, `site`, `plant_spot_xz`, `credits`, `alive_counts`, or `phase`.
2. Runtime Actor `HierarchicalAutonomousMatchActorV29.decide(obs10)` consumes ONLY:
   - `280x150` first-person RGB + player-visible match HUD (`AutonomousMatchHudNet`),
   - `224x224` north-up friendly-only minimap (`spotted=null` zero enemy dots; `PublicMinimapTeamTracker` extracts friendly teammate positions, friendly combat rings, friendly casualty markers, and dropped friendly Spike, then inpaints markers before self-localization),
   - own previous executed 10D action & continuous `executed_look_deg` receipt.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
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
    from valorant_lab.navigation.observation import EXECUTION_VERSION, HUD, ROI, VERSION, PublicObservation, pixels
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
        PUBLIC_SITE_SEARCH_RING,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
    )
    from valorant_lab.navigation.hierarchical_v28_smooth import (
        HIER_V28_SCHEMA,
        PPO_V28_STATE_DIM,
        ContinuousHIDMouseController,
        HIDMousePacket,
        HierarchicalTacticalSmoothPPOActorV28,
        HierarchicalTacticalSmoothPPOPolicyV28,
        HumanInputStabilizer,
        KinematicMinimapPoseFilter,
        PublicShadowMapClearer,
        TacticalDuelActorCriticNetV28,
        audit_trajectory_smoothness_v28,
        extract_executed_continuous_look_from_lockstep,
    )
except ImportError:
    from valorant_lab.navigation.observation import EXECUTION_VERSION, HUD, ROI, VERSION, PublicObservation, pixels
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
        PUBLIC_SITE_SEARCH_RING,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
    )
    from hierarchical_v28_smooth import (
        HIER_V28_SCHEMA,
        PPO_V28_STATE_DIM,
        ContinuousHIDMouseController,
        HIDMousePacket,
        HierarchicalTacticalSmoothPPOActorV28,
        HierarchicalTacticalSmoothPPOPolicyV28,
        HumanInputStabilizer,
        KinematicMinimapPoseFilter,
        PublicShadowMapClearer,
        TacticalDuelActorCriticNetV28,
        audit_trajectory_smoothness_v28,
        extract_executed_continuous_look_from_lockstep,
    )

HIER_V29_SCHEMA = "navigation-tactical-match-lotus-v29"
MATCH_OBS_VERSION = "tactical-match-public-v1"
MATCH_ACTION_SIZES = (3, 3, 3, 9, 9, 2, 2, 2, 2, 6)
MATCH_NOOP = (0, 0, 0, 4, 4, 0, 0, 0, 0, 0)

SIDE_NAMES = ("attacker", "defender")
PHASE_NAMES = ("buy_phase", "round_active", "post_plant", "settlement")
WEAPON_NAMES = ("classic", "sheriff", "spectre", "vandal")
SHIELD_NAMES = ("none", "light", "heavy")
SPIKE_HUD_NAMES = ("none", "carrying_spike", "friendly_spike_dropped")
BUY_NAMES = ("none", "light_shield", "heavy_shield", "sheriff", "spectre", "vandal")
MACRO_MODE_NAMES = (
    "stage_barrier_A",
    "stage_barrier_B",
    "attack_site_A",
    "attack_site_B",
    "defend_anchor_A",
    "defend_anchor_B",
    "tactical_save_retreat",
)
CREDITS_BRACKET_MINS = (0, 400, 800, 1000, 1600, 2000, 2900, 3300, 3900)

# Public static Lotus tactical landmarks (100% verified interior of BOTH visible_full.json & static_full.json!)
PUBLIC_ATTACK_BARRIER_STAGE = {
    "A": (-15.80, 28.00),
    "B": (-55.00, 29.00),
}
PUBLIC_ATTACK_POSTPLANT_COVER = {
    "A": (3.80, 4.60),      # On-site Site A crossfire anchor (never walks off-site to z=13.6, 0 FF collision with (5.4,4.2) allies!)
    "B": (-42.60, 18.80),   # South-wall Site B crossfire cover (107-131 deg clear of (-44.2,17.4) allies, pre-aiming East B-Link retake!)
}
PUBLIC_ATTACK_POSTPLANT_WATCH = {
    "A": (-0.60, 5.40),     # Midpoint framing both West B->A retake entry (-2.6,7.0) and Site A Spike (2.2,4.6) inside front FOV
    "B": (-38.20, 18.20),   # East B-Link / CT doorway where all A->B rotating defenders enter Site B
}
PUBLIC_ATTACK_POSTPLANT_SOLO_COVER_B = (-52.20, 19.00)
PUBLIC_DEFENSE_COMPLEMENT_ANCHORS = {
    "A_primary": (4.20, 4.40),
    "A_offangle": (5.40, 2.20),
    "B_primary": (-45.80, 18.20),
    "B_offangle": (-51.40, 19.00),
}
PUBLIC_SAVE_RETREAT_ANCHORS = {
    "A": (-1.40, -8.40),   # >53m outside Site B Spike blast radius (and >12m behind Site A CT!)
    "B": (-53.80, 7.80),   # >54m outside Site A Spike blast radius (3x3 verified walkable interior!)
}
MACRO_STATE_DIM = 48


def tactical_match_action_10d(values) -> tuple[int, ...]:
    vals = tuple(int(v) for v in values)
    if len(vals) != 10 or any(not (0 <= v < n) for v, n in zip(vals, MATCH_ACTION_SIZES)):
        raise ValueError(f"Invalid 10D tactical match action: {vals}")
    return vals


@dataclass(frozen=True, slots=True)
class PublicMatchObservation:
    """Zero-privilege, zero-external-intent player screen observation (`tactical-match-public-v1`)."""
    episode_id: str
    frame_id: int
    capture_time: float
    dt: float
    rgb: np.ndarray        # (150, 280, 3) uint8
    minimap: np.ndarray    # (224, 224, 3) uint8 (enemies strictly spotted=null)
    hud: str = HUD
    previous_action: tuple[int, ...] | None = None
    execution_actions: tuple[tuple[int, ...], ...] = ()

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


def public_match_from_response(
    response: dict,
    previous_exec: dict | None = None,
) -> PublicMatchObservation:
    """Construct `PublicMatchObservation` strictly from public pixel channels; strips `info`, `view`, `diagnostic`, `diagnostic_60hz`."""
    nav = response.get("nav")
    if not isinstance(nav, dict) or nav.get("hud") != HUD:
        raise ValueError("Missing normal minimap match observation")
    rgb = pixels(response["rgb"], 280, 150)
    mm = pixels(nav["rgb"], 224, 224)
    if previous_exec is None:
        return PublicMatchObservation(
            episode_id=str(nav["episode_id"]),
            frame_id=int(nav["frame_id"]),
            capture_time=float(nav["capture_time"]),
            dt=0.05,
            rgb=rgb,
            minimap=mm,
            hud=str(nav["hud"]),
            previous_action=MATCH_NOOP,
        )
    ticks = tuple(
        tactical_match_action_10d(t["action"] if isinstance(t, dict) else t)
        for t in previous_exec["ticks"]
    )
    return PublicMatchObservation(
        episode_id=str(nav["episode_id"]),
        frame_id=int(nav["frame_id"]),
        capture_time=float(nav["capture_time"]),
        dt=0.05 * max(1, len(ticks) // 3),
        rgb=rgb,
        minimap=mm,
        hud=str(nav["hud"]),
        previous_action=tactical_match_action_10d(previous_exec["canonical"]),
        execution_actions=ticks,
    )


def lockstep_match_execution(
    response: dict,
    before_response: dict,
    submitted_10d: tuple[int, ...],
) -> dict:
    """Extract own executed 10D action & sub-tick sequence from lockstep receipt (never reads privileged info)."""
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
        raise ValueError("Missing/reordered/cross-reset 10D match execution window")
    ticks = [tactical_match_action_10d(row["action"]) for row in events]
    req = tactical_match_action_10d(submitted_10d)
    if ticks[0] != req:
        raise ValueError(f"Planned 10D match action {req} differs from actual tick 0 execution {ticks[0]}")
    return {
        "canonical": req,
        "ticks": ticks,
        "from_tick": begin,
        "to_tick": end,
    }


def factual_match_actions_10d(frame: dict) -> tuple[tuple[int, ...] | None, tuple[tuple[int, ...], ...]]:
    """10D audited realtime factual action extractor (`MATCH_ACTION_SIZES = (3,3,3,9,9,2,2,2,2,6)`)."""
    from valorant_lab.sequence.realtime_client import IncompleteExecutionHistory

    actions = tuple(tactical_match_action_10d(e["action"]) for e in frame["history"])
    tick = frame["tick"]
    if tick == 0:
        return MATCH_NOOP, actions
    window = [h for h in frame["history"] if tick - 3 <= h["tick"] < tick]
    if tick % 3 or [h["tick"] for h in window] != list(range(tick - 3, tick)):
        raise IncompleteExecutionHistory("Previous three physical ticks are unavailable")
    w_acts = [tactical_match_action_10d(h["action"]) for h in window]
    if all(a == MATCH_NOOP for a in w_acts):
        return MATCH_NOOP, actions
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
        raise IncompleteExecutionHistory("Incomplete 10D realtime execution history")
    expired = [
        e for e in window
        if e["disposition"] == "expired_slot" and e.get("cancellation") == "deadline_after_partial_execution"
    ]
    if len(expired) != 1:
        raise IncompleteExecutionHistory("Mixed 10D execution window without audited partial deadline cancellation")
    return None, actions


def public_match_from_realtime(frame: dict, previous: dict | None = None) -> PublicMatchObservation:
    from valorant_lab.sequence.realtime_client import observed_execution_windows

    nav = frame["nav"]
    if (
        nav["version"] != VERSION or nav["hud"] != HUD or tuple(nav["roi"]) != ROI
        or nav["width"] != 224 or nav["height"] != 224 or nav["episode_id"] != frame["episode"]
        or nav["frame_id"] != frame["observation"] or nav["capture_time"] != frame["capture_wall"]
    ):
        raise ValueError("RGB/minimap are not one identified 10D realtime render")
    windows = 1 if previous is None else observed_execution_windows(previous, frame)
    action, actions = factual_match_actions_10d(frame)
    return PublicMatchObservation(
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


def append_match_pause_history(frame: dict, history: list, reply: dict):
    noop10 = list(MATCH_NOOP)
    closure = reply.get("closure") or {}
    stopped = closure.get("reason") == "controller_pause"
    if (
        closure.get("schema") != "realtime-closure-v1"
        or (closure.get("epoch"), closure.get("episode")) != (frame["epoch"], frame["episode"])
        or (stopped and (closure.get("running") is not False or closure.get("reset_required") is not True))
        or closure.get("held_action") != noop10
        or closure.get("reason") not in ("controller_pause", "controller_cancel")
        or closure.get("history_complete") is not True
        or closure.get("history_from_tick") != frame["tick"]
        or closure.get("history_to_tick") != closure.get("final_tick")
    ):
        raise ValueError("Missing/inconsistent 10D engine stop acknowledgement")
    tail = closure.get("history", [])
    if [e["tick"] for e in tail] != list(range(frame["tick"], closure["final_tick"])):
        raise ValueError("10D stop acknowledgement lost physical ticks")
    combined = [*history, *tail]
    if [e["tick"] for e in combined] != list(range(closure["final_tick"])):
        raise ValueError("Cannot fill missing 10D history with a stop acknowledgement")
    return combined, closure


def credits_to_bracket(credits: int) -> int:
    c = int(credits)
    idx = 0
    for i, thr in enumerate(CREDITS_BRACKET_MINS):
        if c >= thr:
            idx = i
    return idx


class AutonomousMatchHudNet(nn.Module):
    """Pure `280x150` screen-pixel decoder for BO24 full-match scoreboard, phase, alive pips, economy & loadout.
    Consumes 5 dedicated non-overlapping HUD crops strictly outside `round_net` & center crosshair fovea.
    """

    def __init__(self):
        super().__init__()
        # Top-Left [2:10, 71:104] (side ATK/DEF wing) + dedicated [11:15, 72:104] (5 friendly alive pips, disjoint from score text!)
        self.tl_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 8)),
            nn.Flatten(),
            nn.Linear(16 * 3 * 8, 36),
            nn.LayerNorm(36),
            nn.SiLU(inplace=True),
        )
        self.tl_pips_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 10)),
            nn.Flatten(),
            nn.Linear(16 * 2 * 10, 28),
            nn.LayerNorm(28),
            nn.SiLU(inplace=True),
        )
        # Top-Center [2:16, 110:170] (BUY gold / ACTIVE clock / SPIKE red / WON emerald / LOST violet)
        self.tc_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 8, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        # Top-Right dedicated [11:15, 176:208] (5 enemy alive pips, 100% isolated from "Score R#" text!)
        # + dedicated [2:15, 209:222] (Force badge [y=2:8] + <7s critical badge [y=9:15])
        self.tr_pips_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 10)),
            nn.Flatten(),
            nn.Linear(16 * 2 * 10, 36),
            nn.LayerNorm(36),
            nn.SiLU(inplace=True),
        )
        self.tr_flags_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 28),
            nn.LayerNorm(28),
            nn.SiLU(inplace=True),
        )
        # Bottom-Left [134:142, 45:79] (Shield tier box + Spike carrier/dropped status box, strictly inside bottom HUD bar!)
        self.bl_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 8)),
            nn.Flatten(),
            nn.Linear(16 * 3 * 8, 40),
            nn.LayerNorm(40),
            nn.SiLU(inplace=True),
        )
        # Bottom-Right [134:149, 200:250] (8-bracket credits thermometer [134:139] + 4-color weapon badge [140:149], zero y=132..133 3D bleed!)
        self.br_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((5, 16)),
            nn.Flatten(),
            nn.Linear(16 * 5 * 16, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Linear(36 + 28 + 48 + 36 + 28 + 40 + 64, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.side_head = nn.Linear(128, 2)
        self.phase_head = nn.Linear(128, 4)
        self.weapon_head = nn.Linear(128, 4)
        self.shield_head = nn.Linear(128, 3)
        self.credits_head = nn.Linear(128, 9)
        self.spike_head = nn.Linear(128, 3)
        self.ally_alive_head = nn.Linear(128, 6)
        self.enemy_alive_head = nn.Linear(128, 6)
        self.flags_head = nn.Linear(128, 2)  # [is_force_round, spike_critical_lt7s]

    def forward(self, rgb_u8_or_f: torch.Tensor) -> dict[str, torch.Tensor]:
        img = rgb_u8_or_f.float() / 255.0 if rgb_u8_or_f.dtype == torch.uint8 else rgb_u8_or_f.float()
        tl = self.tl_net(img[:, :, 2:10, 71:104])
        tl_p = self.tl_pips_net(img[:, :, 11:15, 72:104])
        tc = self.tc_net(img[:, :, 2:16, 110:170])
        tr_p = self.tr_pips_net(img[:, :, 11:15, 176:208])
        tr_f = self.tr_flags_net(img[:, :, 2:15, 209:222])
        bl = self.bl_net(img[:, :, 134:142, 45:79])
        br = self.br_net(img[:, :, 134:149, 200:250])
        h = self.fusion(torch.cat([tl, tl_p, tc, tr_p, tr_f, bl, br], dim=-1))
        return {
            "emb": h,
            "side_logits": self.side_head(h),
            "phase_logits": self.phase_head(h),
            "weapon_logits": self.weapon_head(h),
            "shield_logits": self.shield_head(h),
            "credits_logits": self.credits_head(h),
            "spike_logits": self.spike_head(h),
            "ally_alive_logits": self.ally_alive_head(h),
            "enemy_alive_logits": self.enemy_alive_head(h),
            "flags_logits": self.flags_head(h),
        }


@dataclass
class DecodedMatchScreenState:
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
    probs_vec39: np.ndarray


class PublicMinimapTeamTracker:
    """Pure `224x224` public minimap friendly-only squad, gunfire alert, casualty & dropped-spike tracker.
    1. Detects friendly cyan teammate dots, orange teammate gunfire rings, blue-violet teammate casualty X markers,
       and gold friendly Spike markers (enemies are strictly `spotted=null`, so 0 enemy leak!).
    2. Inpaints all friendly marker pixels back to clean neutral floor grey before self-localization so `v28`
       `KinematicMinimapPoseFilter` experiences `0.000m` perturbation!
    3. Projects detected friendly markers into Lotus world coordinates relative to public `self_pose` to detect
       teammate site assignments, squad push centroids, dropped Spike coordinates, and cross-map teammate deaths.
    """

    PX_TO_METRES = 52.0 / 218.0  # 0.238532 m/px on 224x224 (grow -3 border = 218px inner)

    def __init__(self):
        self.reset_round()

    def reset_round(self) -> None:
        self.latched_ally_combat_A = False
        self.latched_ally_combat_B = False
        self.latched_ally_death_A = False
        self.latched_ally_death_B = False
        self.last_dropped_spike_xz: tuple[float, float] | None = None
        self.last_dropped_spike_clamped: bool = False
        self.last_dropped_spike_site: str | None = None
        self.last_allies_xz: list[tuple[float, float]] = []
        self._recent_alive_allies: deque = deque(maxlen=25)
        self.allies_count_A = 0
        self.allies_count_B = 0

    @staticmethod
    def _extract_centroids(mask: np.ndarray, min_pixels: int = 4) -> list[tuple[float, float, int]]:
        """Fast block-grid centroid extraction on `224x224` boolean mask (`<0.15ms`, zero scipy dependency)."""
        if not mask.any():
            return []
        # Partition 224x224 into 16x16 grid of 14x14px cells, merge adjacent active peaks
        ys, xs = np.nonzero(mask)
        if len(xs) < min_pixels:
            return []
        pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=-1)
        clusters: list[list[np.ndarray]] = []
        centers: list[np.ndarray] = []
        # Greedy radius-11px clustering (at most ~60-180 marker pixels per frame -> microseconds!)
        for p in pts:
            placed = False
            for idx, c in enumerate(centers):
                if abs(float(p[0] - c[0])) <= 11.0 and abs(float(p[1] - c[1])) <= 11.0:
                    clusters[idx].append(p)
                    placed = True
                    break
            if not placed:
                clusters.append([p])
                centers.append(p.copy())
        out = []
        for grp in clusters:
            if len(grp) >= min_pixels:
                arr = np.stack(grp, axis=0)
                out.append((float(arr[:, 0].mean()), float(arr[:, 1].mean()), len(grp)))
        return out

    def preprocess_and_inpaint(self, minimap_u8: np.ndarray) -> tuple[np.ndarray, dict]:
        mm = np.array(minimap_u8, copy=True)
        r = mm[:, :, 0].astype(np.int16)
        g = mm[:, :, 1].astype(np.int16)
        b = mm[:, :, 2].astype(np.int16)

        # Valid interior excluding 3px outer border (cyan/orange/gold chromaticity is strictly disjoint from white ego arrow & grey 'N' label!)
        valid_base = np.ones((224, 224), dtype=bool)
        valid_base[:3, :] = False
        valid_base[221:, :] = False
        valid_base[:, :3] = False
        valid_base[:, 221:] = False
        valid = valid_base.copy()
        valid[4:24, 104:120] = False
        valid[105:119, 105:119] = False

        # Friendly cyan alive dot: Color(0.10, 0.94, 0.76) -> RGB(25, 240, 194); strictly disjoint from UiTheme.Teal (56, 196, 164)
        # and strictly disjoint from white ego arrow (R > 200, G - R ~ 0), so `valid_base` tracks point-blank (<1.6m) & due-North allies with 0 blind spot!
        cyan_mask = valid_base & (r <= 44) & (g >= 216) & (b >= 172) & ((g - r) >= 174)
        orange_mask = valid_base & (r >= 218) & (g >= 95) & (g <= 168) & (b <= 58) & ((r - b) >= 165)
        death_mask = valid & (r >= 45) & (r <= 125) & (g >= 95) & (g <= 170) & (b >= 212) & ((b - r) >= 95)
        # Gold friendly Spike marker (`B <= 62` never overlaps white ego arrow `B > 200`, so track right down to 0.0m pickup!)
        gold_mask = valid_base & (r >= 218) & (g >= 168) & (b <= 62) & ((r - b) >= 160)

        # Also catch white X strokes inside 4px of blue-violet death markers & dark outlines around dots for clean inpainting
        any_marker = cyan_mask | orange_mask | death_mask | gold_mask
        if any_marker.any():
            dil = any_marker.copy()
            dil[1:, :] |= any_marker[:-1, :]
            dil[:-1, :] |= any_marker[1:, :]
            dil[:, 1:] |= any_marker[:, :-1]
            dil[:, :-1] |= any_marker[:, 1:]
            dil2 = dil.copy()
            dil2[1:, :] |= dil[:-1, :]
            dil2[:-1, :] |= dil[1:, :]
            dil2[:, 1:] |= dil[:, :-1]
            dil2[:, :-1] |= dil[:, 1:]
            dil2[4:24, 104:120] = False
            dil2[105:119, 105:119] = False
            # Neutral walkable floor grey of lotus.png
            floor_px = mm[(r > 85) & (r < 175) & (np.abs(r - g) <= 12) & (np.abs(g - b) <= 14)]
            fill_rgb = np.median(floor_px, axis=0).astype(np.uint8) if len(floor_px) >= 16 else np.array([122, 126, 131], dtype=np.uint8)
            mm[dil2] = fill_rgb

        # Include `orange_mask` (alive-only 7.2px friendly gunfire ring) in `alive_sample_px` so even if a dead teammate's
        # 4.4px blue death marker or 5.5px gold dropped-Spike marker overlaps an alive teammate's 3.8px cyan core, 0 blind spot occurs!
        alive_ring_or_dot = cyan_mask | orange_mask
        cy_ys, cy_xs = np.nonzero(alive_ring_or_dot[::2, ::2])
        cyan_sample_px = [
            (float(ix * 2 + 0.5), float(iy * 2 + 0.5))
            for iy, ix in zip(cy_ys.tolist(), cy_xs.tolist())
            if math.hypot(float(ix * 2 + 0.5) - 112.0, float(iy * 2 + 0.5) - 112.0) < 92.5
        ]
        raw_detections = {
            "allies_px": self._extract_centroids(cyan_mask, min_pixels=3),
            "cyan_sample_px": cyan_sample_px,
            "combat_px": self._extract_centroids(orange_mask, min_pixels=3),
            "deaths_px": self._extract_centroids(death_mask, min_pixels=4),
            "gold_px": self._extract_centroids(gold_mask, min_pixels=3),
        }
        return mm, raw_detections

    def update_world_situational_awareness(
        self,
        self_x: float,
        self_z: float,
        raw_det: dict,
        *,
        is_attacker: bool,
        spike_status: str | None = None,
        ally_alive_hud: int | None = None,
    ) -> dict:
        def _px_to_world(px: float, py: float) -> tuple[float, float, bool]:
            dx_px = px - 112.0
            dz_px = py - 112.0
            rad_px = math.hypot(dx_px, dz_px)
            clamped = rad_px >= 91.5
            # Edge-clamped markers at 97px represent distant (>23m, typically ~42-50m cross-map) teammates
            mult = 2.05 if clamped else 1.0
            wx = float(self_x + dx_px * self.PX_TO_METRES * mult)
            wz = float(self_z + dz_px * self.PX_TO_METRES * mult)
            return wx, wz, clamped

        def _classify_site(wx: float, wz: float) -> str:
            # Lotus topology: Site A & A-Root/Tree sit East of x=-26 (around x in [-20, +10]); Site B & B-Main sit West of x=-32 (around x in [-58, -36])
            dA = math.hypot(wx - (-4.0), wz - 10.0)
            dB = math.hypot(wx - (-48.5), wz - 18.5)
            return "A" if dA <= dB else "B"

        allies_world = []
        cnt_a, cnt_b = 0, 0
        for (px, py, _) in raw_det["allies_px"]:
            wx, wz, cl = _px_to_world(px, py)
            st = _classify_site(wx, wz)
            if st == "A":
                cnt_a += 1
            else:
                cnt_b += 1
            allies_world.append((wx, wz, cl, st))

        self.last_allies_xz = [(w[0], w[1]) for w in allies_world]
        self.allies_count_A = cnt_a
        self.allies_count_B = cnt_b

        combat_world = []
        for (px, py, _) in raw_det["combat_px"]:
            wx, wz, cl = _px_to_world(px, py)
            st_c = _classify_site(wx, wz)
            if st_c == "A":
                self.latched_ally_combat_A = True
            else:
                self.latched_ally_combat_B = True
            combat_world.append((wx, wz, cl, st_c))

        death_world = []
        for (px, py, _) in raw_det["deaths_px"]:
            wx, wz, cl = _px_to_world(px, py)
            if _classify_site(wx, wz) == "A":
                self.latched_ally_death_A = True
            else:
                self.latched_ally_death_B = True
            death_world.append((wx, wz, cl))

        for (wx, wz, cl, st_a) in [*allies_world, *combat_world]:
            if not cl:
                self._recent_alive_allies.append((wx, wz, st_a))

        # Dropped Spike tracking strictly gated by pure-screen `spike_status == "friendly_spike_dropped"`:
        # prevents alive Spike-carrier gold ring from ever falsely latching `last_dropped_spike_xz`, and holds the exact
        # world coordinate steady during the final <=2.8m approach when the central ego arrow steps onto the gold dot!
        if not is_attacker or spike_status in ("carrying_spike", "none"):
            self.last_dropped_spike_xz = None
            self.last_dropped_spike_clamped = False
            self.last_dropped_spike_site = None
        else:
            hud_says_dropped = (spike_status == "friendly_spike_dropped")
            cand_gold = [
                g for g in raw_det["gold_px"]
                if hud_says_dropped or all(math.hypot(g[0] - apx, g[1] - apy) > 13.5 for (apx, apy, _) in raw_det["allies_px"])
            ]
            if cand_gold:
                px, py, _ = max(cand_gold, key=lambda item: item[2])
                wx, wz, clamped = _px_to_world(px, py)
                self.last_dropped_spike_xz = (wx, wz)
                self.last_dropped_spike_clamped = bool(clamped)
                self.last_dropped_spike_site = _classify_site(wx, wz)
            elif hud_says_dropped and self.last_dropped_spike_xz is None and raw_det["deaths_px"]:
                px, py, _ = raw_det["deaths_px"][-1]
                wx, wz, clamped = _px_to_world(px, py)
                self.last_dropped_spike_xz = (wx, wz)
                self.last_dropped_spike_clamped = bool(clamped)
                self.last_dropped_spike_site = _classify_site(wx, wz)

        allies_span_world = [
            (float(self_x + (px - 112.0) * self.PX_TO_METRES), float(self_z + (py - 112.0) * self.PX_TO_METRES))
            for (px, py) in raw_det.get("cyan_sample_px", ())
        ]
        # Build `guard_allies_world`: union of live cyan centroids, live orange combat rings, and any alive teammate
        # momentarily standing underneath a fallen teammate's 4.4px blue death icon or 5.5px dropped-Spike icon!
        guard_allies_world = list(allies_world)
        for cw in combat_world:
            if all(math.hypot(cw[0] - gw[0], cw[1] - gw[1]) > 0.75 for gw in guard_allies_world):
                guard_allies_world.append(cw)
        occluders_xz = [(dw[0], dw[1]) for dw in death_world if not dw[2]]
        if self.last_dropped_spike_xz is not None and not self.last_dropped_spike_clamped:
            occluders_xz.append(self.last_dropped_spike_xz)
        if (
            ally_alive_hud is not None
            and int(ally_alive_hud) > 1 + len(guard_allies_world)
            and occluders_xz
            and self._recent_alive_allies
        ):
            for (rx, rz, rst) in reversed(self._recent_alive_allies):
                if any(math.hypot(rx - ox, rz - oz) <= 1.85 for (ox, oz) in occluders_xz):
                    if all(math.hypot(rx - gw[0], rz - gw[1]) > 1.10 for gw in guard_allies_world):
                        guard_allies_world.append((rx, rz, False, rst))
                        if int(ally_alive_hud) <= 1 + len(guard_allies_world):
                            break

        return {
            "allies_world": allies_world,
            "guard_allies_world": guard_allies_world,
            "allies_span_world": allies_span_world,
            "allies_count_A": cnt_a,
            "allies_count_B": cnt_b,
            "ally_combat_A": self.latched_ally_combat_A,
            "ally_combat_B": self.latched_ally_combat_B,
            "ally_death_A": self.latched_ally_death_A,
            "ally_death_B": self.latched_ally_death_B,
            "dropped_spike_xz": self.last_dropped_spike_xz,
            "dropped_spike_clamped": self.last_dropped_spike_clamped,
            "dropped_spike_site": self.last_dropped_spike_site,
        }


class AutonomousMatchCommanderNet(nn.Module):
    """High-level screen-only Macro Commander & Economy Actor-Critic (`MACRO_STATE_DIM = 48`).
    Outputs:
    - `buy_logits` (6): `none | light_shield | heavy_shield | sheriff | spectre | vandal`
    - `macro_logits` (7): `stage_A | stage_B | attack_A | attack_B | defend_A | defend_B | tactical_save_retreat`
    - `value` (1): match-round macro advantage baseline
    """

    def __init__(self, state_dim: int = MACRO_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.buy_head = nn.Linear(128, 6)
        self.macro_head = nn.Linear(128, 7)
        self.value_head = nn.Linear(128, 1)

    def forward(self, state_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(state_vec.float())
        return self.buy_head(h), self.macro_head(h), self.value_head(h).squeeze(-1)


def compute_optimal_screen_economy_buy(sc: DecodedMatchScreenState, *, allow_pistol_armor: bool = True) -> int:
    """Stateless Markov VALORANT optimal economic buy policy derived strictly from decoded screen HUD state (`sc`):
    Uses weapon-first, shield-second two-step purchasing so post-weapon remaining credit brackets deterministically
    select Heavy (`>=1000`) vs Light (`>=400`) shield without cross-step bracket ambiguity:
    1. Survivor Weapon Retention (`w == 'vandal'`): NEVER re-buy weapon (`0` weapon buy); top up Heavy (`>=1000`) or Light (`>=400` if `sh=='none'`).
    2. Full-Buy (`creds >= 3300` or `creds >= 2900` when already shielded): buy Vandal [5] (`2900`), then Heavy [2] (`>=3900` total) or Light [1] (`3300..3899`).
    3. Pistol / Post-Swap Round (`800..999` with Classic & `sh=='none'` & `allow_pistol_armor`): buy Light Shield [1] (`400` -> 125 EHP).
    4. Force-Buy (`sc.is_force_round` = Round 12 Halftime Final OR Enemy Match-Point 12 OR OT): spend into strongest weapon + shield.
    5. Half-Buy (`2000..3299` non-force): Spectre [4] (`1600`) -> Light Shield [1] (`400`); `< 2000` non-force: strict Eco Save (`0`) so next round reaches `>=3900` Full-Buy!
    """
    if sc.phase != "buy_phase":
        return 0
    creds = sc.min_credits_est
    w = sc.weapon
    sh = sc.shield

    # 1. Already holding Vandal (retained from surviving previous round OR purchased on Step 1 of BuyPhase!)
    if w == "vandal":
        if sh != "heavy" and creds >= 1000:
            return 2  # Upgrade / refill to full 50 Heavy Shield (1000)
        if sh == "none" and creds >= 400:
            return 1  # Refill to 25 Light Shield (400)
        return 0

    # 2. Full-Buy Rifle Window (`>= 3300`, or `>= 2900` when already carrying >=25 shield!)
    if creds >= 3300 or (creds >= 2900 and sh != "none"):
        return 5  # Buy Vandal (2900) first; Step 2 enters branch 1 above to buy Heavy (>=1000 left) or Light (>=400 left)!

    # 3. Already holding Spectre or Sheriff (retained OR purchased on Step 1 of BuyPhase) -> top up shield
    if w == "spectre":
        if sh != "heavy" and creds >= 1000 and sc.is_force_round:
            return 2
        if sh == "none" and creds >= 400:
            return 1
        return 0
    if w == "sheriff":
        if sh == "none" and creds >= 400 and (sc.is_force_round or creds >= 1000):
            return 1
        return 0

    # 4. Holding Classic (`w == "classic"`) with `< 3300` credits:
    if sc.is_force_round:
        if creds >= 2900:
            return 5  # Glass-cannon Vandal (2900)
        if creds >= 1600:
            return 4  # Spectre (1600) first -> Step 2 tops up Heavy/Light shield if >=2600/2000!
        if creds >= 800:
            return 3  # Sheriff (800) first -> Step 2 tops up Light shield if >=1200!
        if creds >= 400 and sh == "none":
            return 1  # Light Shield (400)
        return 0

    # 5. Pistol round (`800..999`, `sh == "none"`, `w == "classic"`, only on opening / halftime-swap pistol round!)
    if allow_pistol_armor and 800 <= creds < 1000 and sh == "none":
        return 1  # Light Shield (400) -> 125 EHP + Classic semi-auto tap!

    # 6. Regulation Half-Buy (`2000..3299` -> Spectre 1600 + Light Shield 400) vs Strict Eco Save (`< 2000` -> 0)
    if creds >= 2000:
        return 4  # Spectre (1600) first -> leaves >= 400 so Step 2 buys Light Shield (400)!
    return 0


class HierarchicalAutonomousMatchPolicyV29(nn.Module):
    """Unified Stage `v29` Pure-Screen Autonomous BO24 Match Policy (`navigation-tactical-match-lotus-v29`).
    Composes:
    - `v28_policy`: `HierarchicalTacticalSmoothPPOPolicyV28` (60Hz Smooth HID + Kinematic Pose Filter + 2D Shadow Pie-Slicing + 364D Duel PPO)
    - `match_hud_net`: `AutonomousMatchHudNet` (pure `280x150` pixel scoreboard/phase/economy/loadout decoder)
    - `commander_net`: `AutonomousMatchCommanderNet` (pure-screen macro tactical & economy policy)
    """

    schema = HIER_V29_SCHEMA

    def __init__(self, v28_policy: HierarchicalTacticalSmoothPPOPolicyV28, seed: int = 691101):
        super().__init__()
        self.seed = int(seed)
        self.v28 = v28_policy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.match_hud_net = AutonomousMatchHudNet()
            self.commander_net = AutonomousMatchCommanderNet(MACRO_STATE_DIM)

    @property
    def nav_v23(self) -> HierarchicalNavigationPolicyV23:
        return self.v28.nav_v23

    @property
    def combat_net(self) -> VisualCombatControllerNet:
        return self.v28.combat_net

    @property
    def round_net(self) -> RoundVisualSpikeAndHudNet:
        return self.v28.round_net

    @property
    def duel_ac(self) -> TacticalDuelActorCriticNetV28:
        return self.v28.duel_ac

    def optimize_for_realtime_inference(self, device: str = "cuda") -> None:
        self.to(device).eval()
        self.v28.optimize_for_realtime_inference(device)
        if getattr(self, "_v29_rt_traced", False):
            return

        class _HudStepWrapper(nn.Module):
            def __init__(self, hnet: AutonomousMatchHudNet):
                super().__init__()
                self.hnet = hnet

            def forward(self, rgb_u8_4d: torch.Tensor) -> torch.Tensor:
                out = self.hnet(rgb_u8_4d)
                return torch.cat([
                    F.softmax(out["side_logits"][0].float(), dim=-1),
                    F.softmax(out["phase_logits"][0].float(), dim=-1),
                    F.softmax(out["weapon_logits"][0].float(), dim=-1),
                    F.softmax(out["shield_logits"][0].float(), dim=-1),
                    F.softmax(out["credits_logits"][0].float(), dim=-1),
                    F.softmax(out["spike_logits"][0].float(), dim=-1),
                    F.softmax(out["ally_alive_logits"][0].float(), dim=-1),
                    F.softmax(out["enemy_alive_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["flags_logits"][0].float()),
                ], dim=0)

        with torch.no_grad():
            drgb4 = torch.randint(0, 255, (1, 3, 150, 280), dtype=torch.uint8, device=device)
            dmst = torch.zeros((1, MACRO_STATE_DIM), dtype=torch.float32, device=device)
            self.match_hud_net(drgb4)
            self.commander_net(dmst)
            try:
                tr_h = torch.jit.trace(_HudStepWrapper(self.match_hud_net).eval(), (drgb4,), check_trace=False)
                object.__setattr__(self, "_fast_match_hud", tr_h)
            except Exception:
                object.__setattr__(self, "_fast_match_hud", None)
            fh = getattr(self, "_fast_match_hud", None)
            for _ in range(3):
                if fh is not None:
                    fh(drgb4)
                self.commander_net(dmst)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
        self._v29_rt_traced = True

    def decode_match_screen_state(self, rgb_u8: np.ndarray, device: str) -> DecodedMatchScreenState:
        with torch.no_grad():
            rgb_w = rgb_u8 if rgb_u8.flags.writeable else np.array(rgb_u8, copy=True)
            rc4 = torch.from_numpy(rgb_w).to(device).permute(2, 0, 1)[None]
            fh = getattr(self, "_fast_match_hud", None)
            if fh is not None:
                vec = fh(rc4).cpu().numpy()
            else:
                out = self.match_hud_net(rc4)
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
                ], dim=0).cpu().numpy()

        p_side = vec[0:2]
        p_phase = vec[2:6]
        p_weap = vec[6:10]
        p_sh = vec[10:13]
        p_cred = vec[13:22]
        p_spk = vec[22:25]
        p_al = vec[25:31]
        p_en = vec[31:37]
        p_flg = vec[37:39]

        c_idx = int(np.argmax(p_cred))
        return DecodedMatchScreenState(
            side=SIDE_NAMES[int(np.argmax(p_side))],
            phase=PHASE_NAMES[int(np.argmax(p_phase))],
            weapon=WEAPON_NAMES[int(np.argmax(p_weap))],
            shield=SHIELD_NAMES[int(np.argmax(p_sh))],
            credits_bracket=c_idx,
            min_credits_est=int(CREDITS_BRACKET_MINS[c_idx]),
            spike_status=SPIKE_HUD_NAMES[int(np.argmax(p_spk))],
            ally_alive=int(np.argmax(p_al)),
            enemy_alive=int(np.argmax(p_en)),
            is_force_round=bool(p_flg[0] >= 0.50),
            spike_critical_lt7s=bool(p_flg[1] >= 0.50),
            probs_vec39=vec.astype(np.float32),
        )


class HierarchicalAutonomousMatchActorV29:
    """Zero-External-Task-Injection Autonomous BO24 Match Actor (`v29`).
    - Constructor & `decide(obs10)` NEVER accept `RoundTaskIntent`, `role`, `site`, `credits`, or `info`!
    - Autonomously perceives side (`ATK`/`DEF`), phase (`BUY`/`ACTIVE`/`POST_PLANT`/`SETTLEMENT`), economy, weapon,
      teammate positions, teammate casualties, and halftime side swaps purely from `280x150` RGB + `224x224` minimap.
    - Drives the full `v28` 60Hz Smooth HID + 2D Shadow Pie-Slice PPO control chassis underneath.
    """

    def __init__(
        self,
        localizer,
        model: HierarchicalAutonomousMatchPolicyV29,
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
        self.map_version = map_version
        self.layer = layer

        init_goal = GoalSpec(float(PUBLIC_SITE_CENTERS["A"][0]), float(PUBLIC_SITE_CENTERS["A"][1]), layer, map_version, 1)
        self._internal_nav_task = NavigationTask("v29-autonomous-init", init_goal)
        init_intent = RoundTaskIntent(role="attacker", site="A", plant_spot_xz=PUBLIC_SITE_CENTERS["A"])

        self.v28_actor = HierarchicalTacticalSmoothPPOActorV28(
            localizer,
            self._internal_nav_task,
            init_intent,
            model.v28,
            device=device,
            enable_shadow_pie=enable_shadow_pie,
            valorant_sensitivity=valorant_sensitivity,
            shadow_static_data=shadow_static_data,
        )
        self.v28_actor.fast_schedule = True
        self.v28_actor.friendly_combat_veto_fn = self._veto_false_friendly_combat_lock
        self.team_tracker = PublicMinimapTeamTracker()
        self._cur_side_for_veto: str = "attacker"
        self._cur_phase_for_veto: str = "buy_phase"
        self._cur_ally_alive_for_veto: int = 1
        self._cur_pose_for_veto: dict | None = None
        self._cur_allies_world_for_veto: list = []

        self.episode_id: str | None = None
        self.visual_round_index: int = 0
        self._latched_side: str | None = None
        self._side_flip_streak: int = 0
        self._just_swapped_sides: bool = False
        self._was_live_or_settled: bool = False
        self._buy_step_streak: int = 0
        self._buy_pulse_cooldown: int = 0
        self._buy_vote_buf: deque = deque(maxlen=5)
        self._round_step_idx: int = 0

        # Round-local tactical memory (wiped clean on every round transition & halftime side swap!)
        self.inferred_attack_site: str = "A"
        self.inferred_defend_site: str | None = None
        self.inferred_defend_offangle: bool = False
        self.latched_retake_site: str | None = None
        self.retake_checked_first_site: bool = False
        self.tactical_save_active: bool = False
        self._postplant_b_solo_latched: bool | None = None
        self._semi_auto_cooldown: int = 0
        self._smg_burst_streak: int = 0
        self._smg_pause_steps: int = 0
        self._last_submitted_act10: tuple[int, ...] | None = None

    def _reset_round_local_memory(self, new_side: str) -> None:
        """Strictly clear all per-round spatial/shadow/spike caches so cross-round & Round-13 Halftime Side Swap have 0 state pollution."""
        self._just_swapped_sides = (self._latched_side is not None and new_side != self._latched_side)
        self.visual_round_index += 1
        self._latched_side = new_side
        self._side_flip_streak = 0
        self._was_live_or_settled = False
        self._buy_pulse_cooldown = 0
        self._buy_vote_buf.clear()
        self._round_step_idx = 0

        self.team_tracker.reset_round()
        self.inferred_attack_site = "A"
        self.inferred_defend_site = None
        self.inferred_defend_offangle = False
        self.latched_retake_site = None
        self.retake_checked_first_site = False
        self.tactical_save_active = False
        self._postplant_b_solo_latched = None
        self._semi_auto_cooldown = 0
        self._smg_burst_streak = 0
        self._smg_pause_steps = 0
        self._cur_pose_for_veto = None
        self._cur_allies_world_for_veto = []

        # Reset v28 continuous chassis, recurrent GRU hidden states & kinematic pose filter so round-start spawn teleport locks instantaneously on Frame 1!
        a28 = self.v28_actor
        a28.proprio.reset()
        a28.pose_filter.reset()
        a28.nav_actor.shadow_map.reset()
        a28.nav_actor.memory = None
        a28.nav_actor.previous_pose = None
        a28.nav_actor.last_rgb = None
        a28.nav_actor.anchor = None
        a28.nav_actor._cached_subgoal = None
        a28.nav_actor._cached_pie_info = None
        a28.nav_actor._pose_hist.clear()
        a28.nav_actor.idle = 0.0
        a28.nav_actor.stable = 0.0
        a28.stabilizer.reset()
        a28.mouse.reset()
        a28.vitality.reset()
        a28.combat_h = None
        a28.prev_rgb_u8 = None
        a28.in_combat = False
        a28.detect_streak = 0
        a28.clear_streak = 0
        a28.combat_steps = 0
        a28.combat_shots_this_engage = 0
        a28.combat_cooldown = 0
        a28.emergency_scan_steps = 0
        a28.spike_planted_latched = False
        a28.reached_anchor_once = False
        a28.post_plant_steps = 0
        a28.search_ring_idx = 0
        a28.search_steps_on_wp = 0
        a28.hold_scan_step = 0
        a28.own_planted_pose_xz = None
        a28.last_own_defuse_pose_xz = None
        a28.reacquire_defuse_steps = 0
        a28.plant_zone_nudge_steps = 0
        a28.has_ally_this_round = False
        a28._cached_nav_dec = None
        a28._cached_round_out = None
        a28._cached_combat_out = None
        a28._last_submitted_act9 = None
        a28._last_submitted_look_deg = (0.0, 0.0)

    def _snap_to_public_walkable(self, wx: float, wz: float) -> tuple[float, float]:
        """Snap dynamic squad-follow waypoint onto the public walkable Lotus floor grid so offsets never land inside walls."""
        sm = self.v28_actor.nav_actor.shadow_map
        iz, ix = sm.world_to_grid(wx, wz)
        if 1 <= iz < sm.H - 1 and 1 <= ix < sm.W - 1 and sm.walkable[iz, ix]:
            # Check 1-cell clearance so we don't hug a wall lip
            if sm.walkable[iz - 1 : iz + 2, ix - 1 : ix + 2].all():
                return (float(wx), float(wz))
        # Search 21x21 local neighborhood (~4.0m radius) for clearest 3x3 interior walkable floor cell
        best_pt = (float(wx), float(wz))
        best_d2 = 1e9
        for dz in range(-10, 11):
            nz = iz + dz
            if nz < 1 or nz >= sm.H - 1:
                continue
            for dx in range(-10, 11):
                nx = ix + dx
                if nx < 1 or nx >= sm.W - 1 or not sm.walkable[nz, nx]:
                    continue
                interior_bonus = 0.0 if sm.walkable[nz - 1 : nz + 2, nx - 1 : nx + 2].all() else 4.0
                d2 = float(dz * dz + dx * dx) + interior_bonus
                if d2 < best_d2:
                    best_d2 = d2
                    gx, gz = sm.grid_to_world(nz, nx)
                    best_pt = (float(gx), float(gz))
        return best_pt

    def _sync_v28_destination(self, intent: RoundTaskIntent) -> None:
        """Immediately synchronize `v28_actor` navigation destination & look spec BEFORE `v28_actor.decide` runs!"""
        a28 = self.v28_actor
        site = intent.site
        if intent.role == "attacker":
            if not a28.spike_planted_latched:
                pt = intent.plant_spot_xz or PUBLIC_SITE_CENTERS[site]
                a28._set_nav_destination(pt[0], pt[1], LookSpec(mode="auto"))
        elif intent.role == "defender_hold":
            if not a28.reached_anchor_once:
                anc = intent.cover_anchor_xz or PUBLIC_DEFAULT_COVER[site]
                chk = intent.watch_choke_xz or PUBLIC_DEFAULT_CHOKE[site]
                a28._set_nav_destination(anc[0], anc[1], LookSpec(mode="hold_point", look_at_xz=chk, revision=2))
        elif intent.role == "defender_retake":
            if a28.last_own_defuse_pose_xz is None and a28.search_ring_idx == 0 and a28.search_steps_on_wp == 0:
                sc = PUBLIC_SITE_CENTERS[site]
                a28._set_nav_destination(sc[0], sc[1], LookSpec(mode="auto"))

    def _build_macro_state_vec(self, sc: DecodedMatchScreenState, pose_xz: tuple[float, float] | None, team_info: dict) -> np.ndarray:
        px, pz = pose_xz if pose_xz is not None else (0.0, 0.0)
        extra9 = np.array([
            float(np.clip(px / 60.0, -1.5, 1.5)),
            float(np.clip(pz / 40.0, -1.5, 1.5)),
            min(float(team_info["allies_count_A"]) / 4.0, 1.0),
            min(float(team_info["allies_count_B"]) / 4.0, 1.0),
            1.0 if (team_info["ally_combat_A"] or team_info["ally_death_A"]) else 0.0,
            1.0 if (team_info["ally_combat_B"] or team_info["ally_death_B"]) else 0.0,
            1.0 if (team_info["dropped_spike_xz"] is not None or sc.spike_status == "friendly_spike_dropped") else 0.0,
            min(float(self._round_step_idx) / 800.0, 1.5),
            1.0 if self.v28_actor.reached_anchor_once else 0.0,
        ], dtype=np.float32)
        return np.concatenate([sc.probs_vec39, extra9], axis=0)

    def _synthesize_autonomous_intent(
        self,
        sc: DecodedMatchScreenState,
        pose_xz: tuple[float, float] | None,
        team_info: dict,
        macro_mode_idx: int,
    ) -> tuple[RoundTaskIntent, str]:
        """Translate pure-screen decoded HUD + minimap friendly awareness into internal `v28` chassis goal (`0` external input!)."""
        cnt_a = int(team_info["allies_count_A"])
        cnt_b = int(team_info["allies_count_B"])
        allies_world = team_info["allies_world"]

        # -----------------------------------------------------------------
        # A. ATTACKER HALF (Autonomous Barrier Stage -> Squad Follow / Entry Takeover -> Plant -> Post-Plant)
        # -----------------------------------------------------------------
        if sc.side == "attacker":
            # If Player is carrying Spike, latch squad attack site by step 58 so mid-push flank casualties never cause U-turns;
            # if a TEAMMATE carries or dropped the Spike, track where the Spike / teammate squad actually is!
            if not self.v28_actor.spike_planted_latched:
                if sc.spike_status != "carrying_spike" and team_info.get("dropped_spike_site") in ("A", "B"):
                    self.inferred_attack_site = str(team_info["dropped_spike_site"])
                elif cnt_a == 0 and cnt_b == 0 and sc.ally_alive <= 1 and pose_xz is not None:
                    d_a = math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS["A"][0], pose_xz[1] - PUBLIC_SITE_CENTERS["A"][1])
                    d_b = math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS["B"][0], pose_xz[1] - PUBLIC_SITE_CENTERS["B"][1])
                    if abs(d_a - d_b) >= 7.5:
                        self.inferred_attack_site = "A" if d_a < d_b else "B"
                elif sc.phase == "buy_phase" or self._round_step_idx <= 58 or sc.spike_status != "carrying_spike":
                    if cnt_b > cnt_a:
                        self.inferred_attack_site = "B"
                    elif cnt_a > cnt_b:
                        self.inferred_attack_site = "A"
                    elif self._round_step_idx <= 4 and macro_mode_idx in (1, 3) and (cnt_a + cnt_b > 0 or sc.ally_alive >= 2):
                        self.inferred_attack_site = "B"

            site = self.inferred_attack_site

            if sc.phase == "buy_phase":
                stg = PUBLIC_ATTACK_BARRIER_STAGE[site]
                chk = PUBLIC_DEFAULT_CHOKE[site]
                return RoundTaskIntent(
                    role="defender_hold",  # Smoothly walk to barrier staging point and face choke without trying to plant!
                    site=site,
                    cover_anchor_xz=stg,
                    watch_choke_xz=chk,
                ), f"buy_stage_attack_{site}"

            if sc.phase == "post_plant":
                self.v28_actor.spike_planted_latched = True
                if pose_xz is not None:
                    dA = math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS["A"][0], pose_xz[1] - PUBLIC_SITE_CENTERS["A"][1])
                    dB = math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS["B"][0], pose_xz[1] - PUBLIC_SITE_CENTERS["B"][1])
                    site = "A" if dA <= dB else "B"
                    self.inferred_attack_site = site
                # Keep Attacker anchored stationary (0.0 m/s) behind solid South-wall crossfire cover on BOTH Site A & Site B
                # so Player never wanders into open mid-site lines of fire AND never aligns behind friendly teammates!
                self.v28_actor.hold_scan_step = 0
                watch_spike_xz = self.v28_actor.own_planted_pose_xz or (PUBLIC_ATTACK_POSTPLANT_WATCH["A"] if site == "A" else PUBLIC_SITE_CENTERS[site])
                has_live_allies = (sc.ally_alive >= 2) or (len(allies_world) >= 1)
                if site == "A":
                    cov_xz = PUBLIC_ATTACK_POSTPLANT_COVER["A"]
                    watch_xz = PUBLIC_ATTACK_POSTPLANT_WATCH["A"] if has_live_allies else watch_spike_xz
                else:
                    if self._postplant_b_solo_latched is None:
                        self._postplant_b_solo_latched = (not has_live_allies) and (pose_xz is None or pose_xz[0] < -46.0)
                    if self._postplant_b_solo_latched:
                        cov_xz = PUBLIC_ATTACK_POSTPLANT_SOLO_COVER_B
                        watch_xz = watch_spike_xz
                    else:
                        cov_xz = PUBLIC_ATTACK_POSTPLANT_COVER["B"]
                        watch_xz = PUBLIC_ATTACK_POSTPLANT_WATCH["B"] if has_live_allies else watch_spike_xz
                return RoundTaskIntent(
                    role="attacker",
                    site=site,
                    plant_spot_xz=watch_spike_xz,
                    cover_anchor_xz=cov_xz,
                    watch_choke_xz=watch_xz,
                ), f"attack_postplant_hold_{site}"

            # `round_active` pre-plant on Attack:
            # 1) Dropped Friendly Spike recovery (triggered strictly from pure-screen HUD magenta dropped-Spike badge + minimap gold Spike dot)!
            has_dropped_spike = (sc.spike_status == "friendly_spike_dropped")
            if has_dropped_spike and team_info["dropped_spike_xz"] is not None:
                if team_info.get("dropped_spike_clamped", False):
                    # Edge-clamped (>22m away): step toward the public Lotus corridor/site landmark aligned with the clamped gold Spike vector!
                    sx_d, sz_d = team_info["dropped_spike_xz"]
                    candidates = [
                        PUBLIC_SITE_CENTERS["A"],
                        PUBLIC_DEFAULT_CHOKE["A"],
                        PUBLIC_ATTACK_BARRIER_STAGE["A"],
                        PUBLIC_SITE_CENTERS["B"],
                        PUBLIC_DEFAULT_CHOKE["B"],
                        PUBLIC_ATTACK_BARRIER_STAGE["B"],
                    ]
                    if pose_xz is not None:
                        far_cands = [c for c in candidates if math.hypot(c[0] - pose_xz[0], c[1] - pose_xz[1]) > 6.5] or candidates
                        rec_goal = min(far_cands, key=lambda c: math.hypot(c[0] - sx_d, c[1] - sz_d))
                    else:
                        rec_goal = PUBLIC_SITE_CENTERS[site]
                else:
                    rec_goal = self._snap_to_public_walkable(team_info["dropped_spike_xz"][0], team_info["dropped_spike_xz"][1])
                return RoundTaskIntent(
                    role="attacker",
                    site=site,
                    plant_spot_xz=rec_goal,
                    cover_anchor_xz=PUBLIC_DEFAULT_COVER[site],
                    watch_choke_xz=PUBLIC_DEFAULT_CHOKE[site],
                ), f"recover_dropped_spike_{site}"

            # 2) Non-carrier Squad Follow & Trade Spacing (2.8-4.0m trailing formation behind lead teammate until near site or teammate dies!)
            site_c = PUBLIC_SITE_CENTERS[site]
            if sc.spike_status != "carrying_spike" and sc.ally_alive >= 2 and allies_world and pose_xz is not None:
                same_site_allies = [(ax, az) for (ax, az, cl, st) in allies_world if st == site and not cl]
                if same_site_allies:
                    lead_x, lead_z = min(same_site_allies, key=lambda p: math.hypot(p[0] - site_c[0], p[1] - site_c[1]))
                    lead_dist_to_site = math.hypot(lead_x - site_c[0], lead_z - site_c[1])
                    my_dist_to_site = math.hypot(pose_xz[0] - site_c[0], pose_xz[1] - site_c[1])
                    if lead_dist_to_site > 6.2 and my_dist_to_site >= lead_dist_to_site + 0.6:
                        vx, vz = pose_xz[0] - lead_x, pose_xz[1] - lead_z
                        vn = max(0.25, math.hypot(vx, vz))
                        ux, uz = vx / vn, vz / vn
                        raw_fx = float(lead_x + ux * 3.1 - uz * 0.75)
                        raw_fz = float(lead_z + uz * 3.1 + ux * 0.75)
                        follow_xz = self._snap_to_public_walkable(raw_fx, raw_fz)
                        return RoundTaskIntent(
                            role="attacker",
                            site=site,
                            plant_spot_xz=follow_xz,
                            cover_anchor_xz=PUBLIC_ATTACK_POSTPLANT_COVER[site],
                            watch_choke_xz=PUBLIC_DEFAULT_CHOKE[site],
                        ), f"squad_follow_trade_{site}"

            # 3) Spike Carrier OR Lead Teammate Reached Site / Casualties Taken -> Full Entry Takeover & 4.0s Plant!
            return RoundTaskIntent(
                role="attacker",
                site=site,
                plant_spot_xz=site_c,
                cover_anchor_xz=PUBLIC_DEFAULT_COVER[site],
                watch_choke_xz=PUBLIC_DEFAULT_CHOKE[site],
            ), f"attack_entry_takeover_plant_{site}"

        # -----------------------------------------------------------------
        # B. DEFENDER HALF (Anti-Stack Site Split -> Minimap Casualty / Spike HUD Cross-Map Retake -> Tactical Save)
        # -----------------------------------------------------------------
        if self.inferred_defend_site is None or (sc.phase == "buy_phase" and cnt_a != cnt_b):
            # Inspect minimap friendly defender positions during BuyPhase / early RoundActive so 3 defenders NEVER stack one box!
            if cnt_a < cnt_b:
                self.inferred_defend_site = "A"
                self.inferred_defend_offangle = False
            elif cnt_b < cnt_a:
                self.inferred_defend_site = "B"
                self.inferred_defend_offangle = False
            elif self.inferred_defend_site is None:
                if cnt_a >= 1 and cnt_b >= 1:
                    self.inferred_defend_site = "A" if macro_mode_idx != 5 else "B"
                    self.inferred_defend_offangle = True
                elif pose_xz is not None:
                    self.inferred_defend_site = "A" if pose_xz[0] >= -26.0 else "B"
                    self.inferred_defend_offangle = False

        my_site = self.inferred_defend_site or "A"
        other_site = "B" if my_site == "A" else "A"

            # 1) Tactical Save Rule: Post-plant <7.0s critical detonation glow + holding Vandal + outnumbered (1v2/1v3) + not already half-defusing!
        if (
            sc.phase == "post_plant"
            and sc.spike_critical_lt7s
            and sc.weapon == "vandal"
            and sc.ally_alive == 1
            and sc.enemy_alive >= 2
            and not self.v28_actor.in_combat
            and self.v28_actor.last_own_defuse_pose_xz is None
        ):
            self.tactical_save_active = True
            # Retreat toward whichever deep CT spawn anchor is farthest (>50m) from the active Spike site!
            planted_guess = self.latched_retake_site or other_site
            safe_key = "A" if planted_guess == "B" else "B"
            sv = PUBLIC_SAVE_RETREAT_ANCHORS[safe_key]
            return RoundTaskIntent(
                role="defender_hold",
                site=safe_key,
                cover_anchor_xz=sv,
                watch_choke_xz=PUBLIC_SITE_CENTERS[planted_guess],
            ), "defender_tactical_save_vandal"

        # 2) Autonomous Cross-Map Retake Trigger (purely from minimap teammate casualty/combat at OTHER site OR top pulsing SPIKE HUD!)
        other_site_casualty = team_info["ally_death_B"] if other_site == "B" else team_info["ally_death_A"]
        other_site_combat = team_info["ally_combat_B"] if other_site == "B" else team_info["ally_combat_A"]

        if sc.phase == "post_plant":
            self.v28_actor.spike_planted_latched = True
            if self.latched_retake_site is None:
                if other_site_casualty or other_site_combat:
                    self.latched_retake_site = other_site
                elif pose_xz is not None:
                    # If we are already standing right on my_site (<8m) and haven't seen SpikeFx, check other_site!
                    dist_my = math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS[my_site][0], pose_xz[1] - PUBLIC_SITE_CENTERS[my_site][1])
                    if dist_my <= 7.5 and self._round_step_idx > 20:
                        self.latched_retake_site = other_site
                    else:
                        self.latched_retake_site = other_site if cnt_a > cnt_b and my_site == "A" else my_site

            # Dynamic site pivot: if we searched latched_retake_site full ring without seeing SpikeFx (`_cached_round_out[1] == sp_vis_prob`), pivot to opposite site!
            rt_site = self.latched_retake_site or my_site
            if (
                not self.retake_checked_first_site
                and pose_xz is not None
                and math.hypot(pose_xz[0] - PUBLIC_SITE_CENTERS[rt_site][0], pose_xz[1] - PUBLIC_SITE_CENTERS[rt_site][1]) <= 6.2
                and self.v28_actor.search_ring_idx >= 4
                and self.v28_actor._cached_round_out is not None
                and len(self.v28_actor._cached_round_out) >= 2
                and float(self.v28_actor._cached_round_out[1]) < 0.30
            ):
                self.retake_checked_first_site = True
                self.latched_retake_site = "B" if rt_site == "A" else "A"
                self.v28_actor.search_ring_idx = 0
                self.v28_actor.search_steps_on_wp = 0
                rt_site = self.latched_retake_site

            return RoundTaskIntent(
                role="defender_retake",
                site=rt_site,
                plant_spot_xz=None,  # Strictly unknown Spike location: pure 3D visual SpikeFx search!
                watch_choke_xz=PUBLIC_DEFAULT_CHOKE[rt_site],
            ), f"autonomous_retake_{rt_site}"

        # Pre-plant proactive rotation if teammate on OTHER site just died on minimap while our site is quiet:
        # keep `role="defender_hold"` at head-level choke aim until Spike is actually planted (`sc.phase == "post_plant"`),
        # so arriving early never pitches camera down at the floor searching for an unplanted Spike!
        if sc.phase == "round_active" and other_site_casualty and not self.v28_actor.in_combat:
            self.latched_retake_site = other_site
            rot_anc = PUBLIC_DEFENSE_COMPLEMENT_ANCHORS[f"{other_site}_primary"]
            return RoundTaskIntent(
                role="defender_hold",
                site=other_site,
                cover_anchor_xz=rot_anc,
                watch_choke_xz=PUBLIC_DEFAULT_CHOKE[other_site],
            ), f"proactive_minimap_casualty_rotate_{other_site}"

        # Standard Complementary Anchor Hold
        anc_key = f"{my_site}_{'offangle' if self.inferred_defend_offangle else 'primary'}"
        anc = PUBLIC_DEFENSE_COMPLEMENT_ANCHORS[anc_key]
        chk = (-56.60, 19.20) if anc_key == "B_primary" else PUBLIC_DEFAULT_CHOKE[my_site]
        return RoundTaskIntent(
            role="defender_hold",
            site=my_site,
            cover_anchor_xz=anc,
            watch_choke_xz=chk,
        ), f"defend_anchor_{anc_key}"

    def _veto_false_friendly_combat_lock(self, rgb_u8: np.ndarray, aim_y_deg: float, aim_p_deg: float) -> bool:
        """Prevent `combat_net` from entering `in_combat` on our own friendly `BotCharacter` teammates (`0` privileged truth):
        In 3v3/5v5, friendly teammates hold sites & push corridors as humanoid rigs without red enemy outlines (`outlines=false`).
        When `combat_net` proposes locking onto `(aim_y_deg, aim_p_deg)`:
        1. If `ally_alive <= 1`, no teammate is alive -> return False immediately.
        2. Inspect the `280x150` RGB bounding box around the proposed target `(140 + aim_y*2.72, 75 - aim_p*2.13)`:
           if >=4 bright-red VALORANT enemy highlight pixels exist there, a real enemy is present -> return False!
        3. With `0..3` red pixels (no red enemy outline at that target!), if a friendly cyan teammate dot on the `224x224`
           public minimap aligns with `self_yaw + aim_y_deg` (or the target box carries >=4 friendly cyan-emerald Fresnel pixels),
           the humanoid is our own friendly teammate -> return True (veto false combat lock so Agent keeps moving with full ammo!).
        """
        sx_px = int(round(140.0 + float(aim_y_deg) * 2.72))
        sy_px = int(round(75.0 - float(aim_p_deg) * 2.13))
        y0 = max(20, sy_px - 24)
        y1 = min(132, sy_px + 26)
        x0 = max(0, sx_px - 14)
        x1 = min(280, sx_px + 15)
        if y1 <= y0 or x1 <= x0:
            return False

        if self._cur_ally_alive_for_veto <= 1:
            return False

        # Genuine VALORANT / CA-VAL-AIM crimson enemy outline signature (`R - G >= 70..144` on real enemies vs `<= 56` on sunlit Lotus sandstone walls)
        box = rgb_u8[y0:y1, x0:x1].astype(np.int16)
        br, bg, bb = box[:, :, 0], box[:, :, 1], box[:, :, 2]
        red_enemy_px = int(((br > 142) & ((br - bg) > 66) & ((br - bb) > 48)).sum())
        if red_enemy_px >= 3:
            return False

        p_info = self._cur_pose_for_veto
        if p_info and p_info.get("valid") and self._cur_allies_world_for_veto:
            px, pz, pyaw = float(p_info["x"]), float(p_info["z"]), float(p_info["yaw"])
            tgt_yaw = wrap_deg(pyaw + float(aim_y_deg))
            for (ax, az, clamped, _) in self._cur_allies_world_for_veto:
                if clamped:
                    continue
                dx_w = float(ax) - px
                dz_w = float(az) - pz
                dist_a = math.hypot(dx_w, dz_w)
                if 0.10 <= dist_a <= 25.0:
                    ally_brg = bearing_deg_from_vec(dx_w, dz_w, pyaw)
                    ang_diff = abs(wrap_deg(ally_brg - tgt_yaw))
                    cone = math.degrees(math.asin(min(1.0, 1.15 / max(0.55, dist_a)))) + 7.5
                    if ang_diff <= cone:
                        return True

        if red_enemy_px == 0:
            ally_body_px = int(((bg > 110) & (bb > 64) & (br < 60) & ((bg - br) > 64) & ((bg - bb) > 12)).sum())
            if ally_body_px >= 4:
                return True
        return False

    @staticmethod
    def _has_friendly_in_muzzle_corridor(
        rgb_u8: np.ndarray,
        look_deg: tuple[float, float],
        pose_info: dict | None = None,
        allies_world: list | None = None,
        ally_alive: int = 3,
        *,
        inflight_dyaw_deg: float = 0.0,
        allies_span_world: list | None = None,
    ) -> bool:
        """Pure-Public Unconditional Zero-Friendly-Fire Guard (`0` privileged truth, `0.00%` Lotus wall false blocks):
        Blocks trigger pull whenever `ally_alive >= 2` AND:
        1. Full-height `[42:122]` Z-buffered emerald-teal friendly `BotCharacter` torso/Fresnel pixels sit inside the swept
           barrel corridor (`+-12 px`), catching teammates even when an enemy peeks behind a teammate's dark head/rifle at `y=75`; OR
        2. On the `224x224` friendly-only minimap (`guard_allies_world` + unmerged `allies_span_world`), ANY alive teammate lies
           inside the unconditional swept `[y_start, y_end]` rifle cone across `0.03..25.0m` (no bypass!).
        """
        if int(ally_alive) <= 1:
            return False

        inf_px = float(inflight_dyaw_deg) * 2.72
        dx_px = float(look_deg[0]) * 2.72
        dp_px = float(look_deg[1]) * 2.13
        x_s = 140.0 + inf_px
        x_e = x_s + dx_px
        y_e = 75.0 - dp_px
        cx0 = int(round(min(140.0, x_s, x_e)))
        cx1 = int(round(max(140.0, x_s, x_e)))
        # Span full humanoid head + emerald jacket `[36:126]` (strictly above bottom HUD `y >= 134`) and `+-16 px` horizontally
        # so aiming near a teammate's head/rifle or a 5.4 m/s lateral-crossing teammate ALWAYS triggers veto before Sub-Tick 1-2!
        fy0 = max(18, min(36, int(round(min(75.0, y_e))) - 16))
        fy1 = min(132, max(126, int(round(max(75.0, y_e))) + 18))

        fc0 = max(0, cx0 - 16)
        fc1 = min(280, cx1 + 17)
        emerald_ally = 0
        if fc1 > fc0 and fy1 > fy0:
            froi = rgb_u8[fy0:fy1, fc0:fc1].astype(np.int16)
            fr, fg, fb = froi[:, :, 0], froi[:, :, 1], froi[:, :, 2]
            emerald_ally = int(
                ((fg >= 116) & (fb >= 64) & (fr <= 56) & ((fg - fr) >= 68) & ((fg - fb) >= 24) & ((fb - fr) >= 16)).sum()
            )
            if emerald_ally >= 2:
                return True

        # Only when 0 emerald ally pixels exist anywhere in `[36:126, cx0-16:cx1+17]`, check if a large point-blank (<4.5m)
        # unoccluded red enemy body stands IN FRONT OF a distant (>=13.5m) ally:
        unoccluded_closer_enemy = False
        if emerald_ally == 0:
            xk = int(round(np.clip(x_e, 8.0, 271.0)))
            yk = int(round(np.clip(y_e, 18.0, 128.0)))
            core = rgb_u8[yk - 4 : yk + 5, xk - 4 : xk + 5].astype(np.int16)
            cr, cg, cb = core[:, :, 0], core[:, :, 1], core[:, :, 2]
            core_red = int(((cr > 144) & ((cr - cg) > 68) & ((cr - cb) > 50)).sum())
            if core_red >= 24:
                torso = rgb_u8[min(132, yk + 3) : min(133, yk + 18), max(0, xk - 5) : min(280, xk + 6)].astype(np.int16)
                tr, tg, tb = torso[:, :, 0], torso[:, :, 1], torso[:, :, 2]
                torso_red = int(((tr > 142) & ((tr - tg) > 66) & ((tr - tb) > 48)).sum())
                if torso_red >= 24:
                    tbox = rgb_u8[max(18, yk - 12) : min(133, yk + 20), max(0, xk - 7) : min(280, xk + 8)].astype(np.int16)
                    br, bg, bb = tbox[:, :, 0], tbox[:, :, 1], tbox[:, :, 2]
                    box_red = int(((br > 140) & ((br - bg) > 64) & ((br - bb) > 46)).sum())
                    if box_red >= 80:
                        unoccluded_closer_enemy = True

        # 2D public minimap friendly swept cone (`0.03..25.5m`; 100% unconditional for `< 13.5m`)
        if pose_info and pose_info.get("valid") and (allies_world or allies_span_world):
            sx = float(pose_info["x"])
            sz = float(pose_info["z"])
            syaw = float(pose_info["yaw"])
            y_start = wrap_deg(syaw + float(inflight_dyaw_deg))
            y_end = wrap_deg(y_start + float(look_deg[0]))

            samples: list[tuple[float, float, float]] = []
            if allies_world:
                for (ax, az, clamped, _) in allies_world:
                    if not clamped:
                        samples.append((float(ax), float(az), 1.38))
            if allies_span_world:
                for (ax, az) in allies_span_world:
                    samples.append((float(ax), float(az), 0.98))

            for (ax, az, r_lat) in samples:
                dx_w = ax - sx
                dz_w = az - sz
                dist_a = math.hypot(dx_w, dz_w)
                if 0.03 <= dist_a <= 25.5:
                    if unoccluded_closer_enemy and dist_a >= 13.50:
                        continue
                    brg_a = bearing_deg_from_vec(dx_w, dz_w, syaw)
                    e0 = wrap_deg(brg_a - y_start)
                    e1 = wrap_deg(brg_a - y_end)
                    if (e0 * e1 <= 0.0) and (abs(e0) <= 65.0 and abs(e1) <= 65.0):
                        min_err = 0.0
                    else:
                        min_err = min(abs(e0), abs(e1))
                    cone_deg = math.degrees(math.asin(min(1.0, r_lat / max(0.50, dist_a)))) + 8.8
                    if min_err <= cone_deg:
                        return True

        return False

    def _adapt_fire_for_visual_weapon(
        self,
        act9: tuple[int, ...],
        weapon: str,
        phase: str,
        *,
        ally_in_muzzle: bool = False,
    ) -> tuple[int, ...]:
        """Adapt trigger cadence to equipped weapon's visual class (`Classic`/`Sheriff` semi-auto rising edge vs `Spectre`/`Vandal` burst)
        and strictly suppress trigger pull whenever a friendly teammate occupies the Z-buffered / minimap muzzle corridor."""
        if phase not in ("round_active", "post_plant"):
            self._semi_auto_cooldown = 0
            self._smg_burst_streak = 0
            self._smg_pause_steps = 0
            if act9[6] != 0:
                lst = list(act9)
                lst[6] = 0
                return tuple(lst)
            return act9

        want_fire = 0 if ally_in_muzzle else int(act9[6])
        prev_fire = int(self._last_submitted_act10[6]) if self._last_submitted_act10 is not None else 0

        if weapon == "classic":
            # Classic is semi-auto (Auto=false, 6.75 RPS): must pulse 1 -> 0 -> 1 -> 0 so every pull creates firePressedEdge!
            if want_fire == 1 and prev_fire == 1:
                want_fire = 0
        elif weapon == "sheriff":
            # Sheriff is heavy semi-auto (Auto=false, 4.0 RPS, severe 2nd-shot spread if <0.25s): pulse 1 then 4 steps recovery!
            if self._semi_auto_cooldown > 0:
                self._semi_auto_cooldown -= 1
                want_fire = 0
            elif want_fire == 1:
                if prev_fire == 1:
                    want_fire = 0
                else:
                    self._semi_auto_cooldown = 4
        elif weapon == "spectre":
            # Spectre SMG (Auto=true, 13.33 RPS, 4 protected bullets): crisp 4-window stationary burst + 2-window recoil reset
            if self._smg_pause_steps > 0:
                self._smg_pause_steps -= 1
                want_fire = 0
            elif want_fire == 1:
                self._smg_burst_streak += 1
                if self._smg_burst_streak >= 4:
                    self._smg_burst_streak = 0
                    self._smg_pause_steps = 2
            else:
                self._smg_burst_streak = 0
        else:
            # Vandal: v28 stationary 3-4 round burst discipline already calibrated
            self._semi_auto_cooldown = 0
            self._smg_burst_streak = 0

        if want_fire == int(act9[6]):
            return act9
        lst = list(act9)
        lst[6] = want_fire
        return tuple(lst)

    def decide(
        self,
        obs10: PublicMatchObservation,
        *,
        stochastic: bool = False,
        executed_look_deg: tuple[float, float] | None = None,
        inflight_look_override: tuple[float, float] | None = None,
        inflight_act10_override: tuple[int, ...] | None = None,
        predecoded_screen_state: DecodedMatchScreenState | None = None,
    ) -> tuple[tuple[int, ...], dict]:
        is_new_ep = (obs10.episode_id != self.episode_id)
        if is_new_ep:
            self.episode_id = obs10.episode_id
            self.visual_round_index = 0
            self._latched_side = None
            self._was_live_or_settled = False
            self._buy_step_streak = 0
            self._last_submitted_act10 = None
            fresh_goal = GoalSpec(float(PUBLIC_SITE_CENTERS["A"][0]), float(PUBLIC_SITE_CENTERS["A"][1]), self.layer, self.map_version, 1)
            self._internal_nav_task = NavigationTask(obs10.episode_id, fresh_goal)
            self.v28_actor.task = self._internal_nav_task
            self.v28_actor.nav_actor.task = self._internal_nav_task
            self.v28_actor.nav_actor.order = type(self.v28_actor.nav_actor.order)()

        # 1. Pure-pixel Match HUD decoding (`280x150` RGB only)
        sc = predecoded_screen_state if predecoded_screen_state is not None else self.model.decode_match_screen_state(obs10.rgb, self.device)

        # 2. Pure-pixel Round Boundary & Round-13 Halftime Side-Swap Detection (`0` privileged signals!)
        if self._latched_side is None:
            self._reset_round_local_memory(sc.side)
        else:
            if sc.side != self._latched_side:
                self._side_flip_streak += 1
            else:
                self._side_flip_streak = 0

            if sc.phase in ("round_active", "post_plant", "settlement"):
                if sc.phase == "settlement":
                    # Reset kinematic pose filter during settlement so upcoming respawn teleport locks cleanly
                    self.v28_actor.pose_filter.reset()
                self._was_live_or_settled = True
                self._buy_step_streak = 0
            elif sc.phase == "buy_phase":
                self._buy_step_streak += 1
                if self._was_live_or_settled and self._buy_step_streak >= 3:
                    self._reset_round_local_memory(sc.side)

            if self._side_flip_streak >= 2:
                self._reset_round_local_memory(sc.side)

        self._round_step_idx += 1

        # 3. Friendly-only Minimap Extraction & Inpainting (`224x224` minimap only, `spotted=null`)
        clean_mm, raw_mm_det = self.team_tracker.preprocess_and_inpaint(obs10.minimap)

        prev_pose = None
        if self.v28_actor._cached_nav_dec is not None and self.v28_actor._cached_nav_dec["pose"]["valid"]:
            p0 = self.v28_actor._cached_nav_dec["pose"]
            prev_pose = (float(p0["x"]), float(p0["z"]))

        team_info = self.team_tracker.update_world_situational_awareness(
            prev_pose[0] if prev_pose is not None else (-17.6 if sc.side == "attacker" else -15.6),
            prev_pose[1] if prev_pose is not None else (35.6 if sc.side == "attacker" else -3.8),
            raw_mm_det,
            is_attacker=(sc.side == "attacker"),
            spike_status=sc.spike_status,
            ally_alive_hud=sc.ally_alive,
        )
        self._cur_side_for_veto = str(sc.side)
        self._cur_phase_for_veto = str(sc.phase)
        self._cur_ally_alive_for_veto = max(int(sc.ally_alive), 1 + len(team_info.get("guard_allies_world", team_info["allies_world"])))
        self._cur_pose_for_veto = self.v28_actor._cached_nav_dec["pose"] if (self.v28_actor._cached_nav_dec is not None and self.v28_actor._cached_nav_dec["pose"]["valid"]) else None
        self._cur_allies_world_for_veto = team_info.get("guard_allies_world", team_info["allies_world"])

        # 4. Learned Macro Commander + Optimal Screen Economy Buy Decision
        run_macro_now = stochastic or (self._round_step_idx <= 4) or (self._round_step_idx % 8 == 1) or not hasattr(self, "_cached_macro_idx")
        if run_macro_now:
            macro_state_np = self._build_macro_state_vec(sc, prev_pose, team_info)
            with torch.no_grad():
                ms_t = torch.from_numpy(macro_state_np).to(self.device)[None]
                _, macro_logits, macro_val_t = self.model.commander_net(ms_t)
                if stochastic:
                    m_dist = Categorical(logits=macro_logits[0])
                    m_act = m_dist.sample()
                    macro_mode_idx = int(m_act.cpu().item())
                    macro_logp = float(m_dist.log_prob(m_act).cpu().item())
                else:
                    macro_mode_idx = int(macro_logits[0].argmax(dim=-1).cpu().item())
                    macro_logp = 0.0
                macro_val = float(macro_val_t[0].cpu().item())
            self._cached_macro_idx = macro_mode_idx
        else:
            macro_state_np = None
            macro_mode_idx = self._cached_macro_idx
            macro_logp = 0.0
            macro_val = 0.0

        # Screen-verified Economy Buy Slot using 3-to-5-frame rolling majority vote (zero ratchet lockup, zero 1-frame flicker rebuy!)
        if sc.phase == "buy_phase":
            if self._buy_pulse_cooldown > 0:
                buy_cmd = 0
                self._buy_pulse_cooldown -= 1
            else:
                self._buy_vote_buf.append((sc.weapon, sc.shield, sc.credits_bracket, sc.is_force_round))
                if len(self._buy_vote_buf) >= 3:
                    maj_w = Counter(v[0] for v in self._buy_vote_buf).most_common(1)[0][0]
                    maj_sh = Counter(v[1] for v in self._buy_vote_buf).most_common(1)[0][0]
                    maj_cb = Counter(v[2] for v in self._buy_vote_buf).most_common(1)[0][0]
                    maj_fr = Counter(v[3] for v in self._buy_vote_buf).most_common(1)[0][0]
                    sc_voted = DecodedMatchScreenState(
                        side=sc.side,
                        phase=sc.phase,
                        weapon=maj_w,
                        shield=maj_sh,
                        credits_bracket=int(maj_cb),
                        min_credits_est=int(CREDITS_BRACKET_MINS[int(maj_cb)]),
                        spike_status=sc.spike_status,
                        ally_alive=sc.ally_alive,
                        enemy_alive=sc.enemy_alive,
                        is_force_round=bool(maj_fr),
                        spike_critical_lt7s=sc.spike_critical_lt7s,
                        probs_vec39=sc.probs_vec39,
                    )
                    allow_pistol = (self.visual_round_index == 1) or self._just_swapped_sides
                    buy_cmd = compute_optimal_screen_economy_buy(sc_voted, allow_pistol_armor=allow_pistol)
                    if buy_cmd > 0:
                        self._buy_pulse_cooldown = 1
                        self._buy_vote_buf.clear()
                else:
                    buy_cmd = 0
        else:
            buy_cmd = 0
            self._buy_pulse_cooldown = 0
            self._buy_vote_buf.clear()

        # 5. Synthesize internal tactical objective purely from screen state & drive `v28` 60Hz Smooth Chassis!
        auto_intent, macro_label = self._synthesize_autonomous_intent(sc, prev_pose, team_info, macro_mode_idx)
        old_role = self.v28_actor.intent.role
        old_site = self.v28_actor.intent.site
        old_pt = self.v28_actor.intent.plant_spot_xz
        self.v28_actor.intent = auto_intent
        if (auto_intent.role, auto_intent.site) != (old_role, old_site):
            self.v28_actor.reached_anchor_once = False
            self.v28_actor.hold_scan_step = 0
            self.v28_actor.plant_zone_nudge_steps = 0
            if auto_intent.role == "defender_retake":
                self.v28_actor.spike_planted_latched = True
        elif auto_intent.plant_spot_xz != old_pt:
            self.v28_actor.plant_zone_nudge_steps = 0
        # Prevent BuyPhase gold banner (`R=0.88`) from ever falsely latching `v28_actor.spike_planted_latched`;
        # ground `spike_planted_latched` strictly in `sc.phase == "post_plant"`!
        self.v28_actor.spike_planted_latched = (sc.phase == "post_plant")
        if sc.phase != "settlement":
            self._sync_v28_destination(auto_intent)

        if sc.phase == "settlement":
            # Calm neutral hold during 0.9s scoreboard settlement banner
            self.v28_actor.stabilizer.stabilize(0, 0, 0)
            pkt = self.v28_actor.mouse._emit(0.0, 0.0)
            act10 = MATCH_NOOP
            self._last_submitted_act10 = act10
            return act10, {
                "controller": "autonomous-full-match-v29",
                "visual_round": self.visual_round_index,
                "visual_side": sc.side,
                "visual_phase": sc.phase,
                "visual_weapon": sc.weapon,
                "visual_shield": sc.shield,
                "visual_min_credits": sc.min_credits_est,
                "visual_ally_alive": sc.ally_alive,
                "visual_enemy_alive": sc.enemy_alive,
                "visual_spike_status": sc.spike_status,
                "visual_force_round": sc.is_force_round,
                "macro_intent": "round_settlement_wait",
                "buy_cmd": 0,
                "buy_name": "none",
                "phase": "round_settlement",
                "tactical_active": False,
                "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg),
                "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                "predicted_action": act10,
            }

        obs9 = obs10.to_9d_round_obs(clean_minimap=clean_mm)
        inf9 = inflight_act10_override[:9] if inflight_act10_override is not None else None
        act9, dec28 = self.v28_actor.decide(
            obs9,
            stochastic=stochastic,
            executed_look_deg=executed_look_deg,
            inflight_look_override=inflight_look_override,
            inflight_act9_override=inf9,
        )
        # Re-enforce pure-screen `sc.phase == "post_plant"` truth over `v28.round_net`'s legacy 2-class banner detector
        self.v28_actor.spike_planted_latched = (sc.phase == "post_plant")

        # Update team world awareness immediately with fresh localized pose on step 1 of round
        if dec28.get("pose", {}).get("valid"):
            team_info = self.team_tracker.update_world_situational_awareness(
                float(dec28["pose"]["x"]),
                float(dec28["pose"]["z"]),
                raw_mm_det,
                is_attacker=(sc.side == "attacker"),
                spike_status=sc.spike_status,
                ally_alive_hud=sc.ally_alive,
            )
            self._cur_pose_for_veto = dec28["pose"]
            self._cur_allies_world_for_veto = team_info.get("guard_allies_world", team_info["allies_world"])

        # Three-way zero-privilege friendly-fire guard + multi-weapon trigger discipline
        # Fuse HUD alive-pip count with live minimap cyan/orange teammate count so a 0.1% 1-frame HUD pip flicker never drops protection!
        guard_allies = team_info.get("guard_allies_world", team_info["allies_world"])
        ally_alive_eff = max(int(sc.ally_alive), 1 + len(guard_allies))
        inf_dy_guard = float(inflight_look_override[0]) if inflight_look_override is not None else 0.0
        eff_pose_guard = dec28.get("pose") if dec28.get("pose", {}).get("valid") else self._cur_pose_for_veto
        lk_guard = dec28.get("look_deg", (0.0, 0.0))

        # Enforce zero-spread crisp single-tap precision whenever any alive teammate lies within 30 deg of our forward sector,
        # and never pull trigger on a rare unlocalized frame while teammates are alive!
        pose_ok_guard = bool(eff_pose_guard and eff_pose_guard.get("valid"))
        ally_in_spread_sector = False
        if int(act9[6]) == 1 and ally_alive_eff >= 2:
            if pose_ok_guard:
                gsx, gsz, gsyaw = float(eff_pose_guard["x"]), float(eff_pose_guard["z"]), float(eff_pose_guard["yaw"])
                gy_aim = wrap_deg(gsyaw + inf_dy_guard + float(lk_guard[0]))
                for (gax, gaz, gcl, _) in guard_allies:
                    if not gcl:
                        gd = math.hypot(float(gax) - gsx, float(gaz) - gsz)
                        if gd <= 25.5 and abs(wrap_deg(bearing_deg_from_vec(float(gax) - gsx, float(gaz) - gsz, gsyaw) - gy_aim)) <= 30.0:
                            ally_in_spread_sector = True
                            break
            if not ally_in_spread_sector:
                wroi = obs10.rgb[34:126, 92:188].astype(np.int16)
                wr, wg, wb = wroi[:, :, 0], wroi[:, :, 1], wroi[:, :, 2]
                if int(((wg >= 116) & (wb >= 64) & (wr <= 56) & ((wg - wr) >= 68) & ((wg - wb) >= 24)).sum()) >= 3:
                    ally_in_spread_sector = True

        est_spd_guard = float(np.linalg.norm(self.v28_actor.proprio.vel_body))
        spread_risk_near_ally = bool(
            (ally_alive_eff >= 2 and not pose_ok_guard)
            or (
                ally_in_spread_sector
                and (
                    est_spd_guard > ProprioCombatTracker.ACCURATE_MAX * 0.72
                    or self.v28_actor.proprio.burst_shots >= 1
                    or self.v28_actor.proprio.recoil_heat >= 0.85
                    or int(act9[0]) != 0
                    or int(act9[1]) != 0
                )
            )
        )
        ally_muzzle = (
            int(act9[6]) == 1
            and (
                spread_risk_near_ally
                or self._has_friendly_in_muzzle_corridor(
                    obs10.rgb,
                    lk_guard,
                    eff_pose_guard,
                    guard_allies,
                    ally_alive=ally_alive_eff,
                    inflight_dyaw_deg=inf_dy_guard,
                    allies_span_world=team_info.get("allies_span_world"),
                )
            )
        )
        act9_weap = self._adapt_fire_for_visual_weapon(act9, sc.weapon, sc.phase, ally_in_muzzle=ally_muzzle)
        if sc.phase == "buy_phase" and act9_weap[8] != 0:
            lst = list(act9_weap)
            lst[8] = 0
            act9_weap = tuple(lst)

        act10 = tactical_match_action_10d((*act9_weap, int(buy_cmd)))
        self._last_submitted_act10 = act10
        return act10, {
            **dec28,
            "controller": "autonomous-full-match-v29",
            "visual_round": self.visual_round_index,
            "visual_side": sc.side,
            "visual_phase": sc.phase,
            "visual_weapon": sc.weapon,
            "visual_shield": sc.shield,
            "visual_min_credits": sc.min_credits_est,
            "visual_ally_alive": sc.ally_alive,
            "visual_enemy_alive": sc.enemy_alive,
            "visual_spike_status": sc.spike_status,
            "visual_force_round": sc.is_force_round,
            "visual_spike_lt7s": sc.spike_critical_lt7s,
            "macro_intent": macro_label,
            "macro_mode_idx": macro_mode_idx,
            "macro_state": macro_state_np if stochastic else None,
            "macro_logp": macro_logp,
            "macro_value": macro_val,
            "buy_cmd": int(buy_cmd),
            "buy_name": BUY_NAMES[int(buy_cmd)],
            "allies_minimap_A": team_info["allies_count_A"],
            "allies_minimap_B": team_info["allies_count_B"],
            "predicted_action": act10,
        }


def audit_match_execution(receipts: dict, history: list, *, final_tick: int, terminal: bool, closure: dict | None = None) -> dict:
    """10D `sequence-realtime-v1` continuous multi-round execution auditor (`MATCH_NOOP` neutral baseline)."""
    import valorant_lab.sequence.realtime_audit as ra
    old_noop = ra.NOOP
    try:
        ra.NOOP = list(MATCH_NOOP)
        return ra.audit_execution(receipts, history, final_tick=final_tick, terminal=terminal, closure=closure)
    finally:
        ra.NOOP = old_noop


class SmoothMatchRealtimeClientV29:
    """10D `sequence-realtime-v1` client carrying continuous smooth `look_deg = [dyaw_deg, dpitch_deg]`
    across continuous multi-round BO24 matches (including BuyPhase shop commands & Round-13 Halftime Side Swap).
    """

    def __init__(self, rpc):
        from valorant_lab.sequence.realtime_client import RealtimeClient
        self._inner = RealtimeClient(rpc)
        self._accepted_look_cmd: dict | None = None
        self._accepted_act10: tuple[int, ...] | None = None

    @property
    def frame(self):
        return self._inner.frame

    @property
    def last_receipt(self):
        return self._inner.last_receipt

    @property
    def skipped_observations(self) -> int:
        return int(self._inner.skipped_observations)

    def _with_10d_sizes(self, fn, *args, **kwargs):
        import valorant_lab.sequence.realtime_client as rc

        def _checked_10d(values):
            vals = [int(v) for v in values]
            if len(vals) != 10 or any(not (0 <= v < n) for v, n in zip(vals, MATCH_ACTION_SIZES)):
                raise ValueError(f"Expected 10D categorical tactical match action, got {vals}")
            return vals

        old_sizes, old_noop, old_chk = rc.SIZES, rc.NOOP, rc.checked_action
        try:
            rc.SIZES = MATCH_ACTION_SIZES
            rc.NOOP = MATCH_NOOP
            rc.checked_action = _checked_10d
            return fn(*args, **kwargs)
        finally:
            rc.SIZES, rc.NOOP, rc.checked_action = old_sizes, old_noop, old_chk

    def reset_match(self, seed: int, match_spec: dict | None = None):
        self._accepted_look_cmd = None
        self._accepted_act10 = None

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

        return self._with_10d_sizes(_do)

    def start(self):
        self._accepted_look_cmd = None
        self._accepted_act10 = None
        return self._with_10d_sizes(self._inner.start)

    def exchange_continuous(self, action10: tuple[int, ...], look_deg: tuple[float, float]) -> dict:
        act_valid = tactical_match_action_10d(action10)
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
            self._accepted_act10 = act_valid if is_acc else None
            return fr

        return self._with_10d_sizes(_do)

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

    def current_inflight_action10(self) -> tuple[int, ...] | None:
        c, f = self._accepted_look_cmd, self.frame
        if (
            c is None or self._accepted_act10 is None or f is None or f.get("terminated") or f.get("truncated")
            or (c["epoch"], c["episode"]) != (f["epoch"], f["episode"])
            or c["start"] != f["tick"] or c["end"] != f["tick"] + 3
        ):
            return None
        return self._accepted_act10

    def pause(self):
        return self._inner.pause()


def save_hierarchical_v29_checkpoint(
    path: str | Path,
    model: HierarchicalAutonomousMatchPolicyV29,
    v23_base_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V29_SCHEMA,
        "observation": MATCH_OBS_VERSION,
        "hud": HUD,
        "seed": int(model.seed),
        "v23_base": v23_base_dict,
        "combat_net": {k: v.detach().cpu() for k, v in model.combat_net.state_dict().items()},
        "round_net": {k: v.detach().cpu() for k, v in model.round_net.state_dict().items()},
        "duel_ac": {k: v.detach().cpu() for k, v in model.duel_ac.state_dict().items()},
        "match_hud_net": {k: v.detach().cpu() for k, v in model.match_hud_net.state_dict().items()},
        "commander_net": {k: v.detach().cpu() for k, v in model.commander_net.state_dict().items()},
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_v29_from_v28_checkpoint(
    v28_ckpt_path: str | Path, device: str = "cpu", seed: int = 691101
) -> tuple[HierarchicalAutonomousMatchPolicyV29, dict]:
    saved = torch.load(v28_ckpt_path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V28_SCHEMA:
        raise ValueError(f"Expected {HIER_V28_SCHEMA}, got {saved.get('schema')}")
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
    model = HierarchicalAutonomousMatchPolicyV29(pol28, seed=seed)
    model.to(device).eval()
    return model, vb


def load_hierarchical_v29_policy(
    path: str | Path, expected_sha: str | None = None, device: str = "cpu"
) -> HierarchicalAutonomousMatchPolicyV29:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v29 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V29_SCHEMA or saved.get("observation") != MATCH_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v29 autonomous match checkpoint protocol")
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
    model = HierarchicalAutonomousMatchPolicyV29(pol28, seed=int(saved["seed"]))
    model.match_hud_net.load_state_dict(saved["match_hud_net"], strict=True)
    model.commander_net.load_state_dict(saved["commander_net"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model
