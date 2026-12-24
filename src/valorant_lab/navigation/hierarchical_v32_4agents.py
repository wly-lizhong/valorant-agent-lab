"""Stage v32 Multi-Agent Role Specialization & Multi-Map 3D Tactical Generalization Policy
(`navigation-tactical-4agent-multimap-v32`, Public Contract `tactical-4agent-multimap-public-v1`, 11D Action Space).

Architectural Blueprint (Isomorphic with `docs/research/v32-four-role-agents-multimap-architecture-20261223.md`):
================================================================================================================
ONE Single Unified Checkpoint (`checkpoint-tactical-4agent-multimap-v32.pt`) plays **4 Official Role-Archetype Agents**
(`Phoenix` Duelist + `Omen` Controller + `KAY/O` Initiator + `Sage` Sentinel = **12 Authentic Abilities**) across
**4 Structurally Distinct 3D Maps** (`Lotus`, `Ascent`, `Bind`, and 3-Site `Haven [A / B / C]` = **16 `(Agent, Map)` pairs**)
under the Strict Triple-Zero Pure-Screen Contract:
  - `external_agent_id_injected == 0`
  - `external_map_id_injected == 0`
  - `external_round_task_intent_injected == 0`
  - `runtime_astar_calls == 0` & `spotted = null` (`max_pixel_diff == 0` across all 4 maps).

0. Base 0 · Pure-Screen 4-Agent × 4-Map Perception & Proprioception (`Autonomous4AgentHudNetV32`):
   - Preserves frozen `v31` `AutonomousMapRecognitionNet` + `_fft_cross_corr_2d` 4-map GPU NCC localizer (`100%` 4-map rec)
     and `v30` 14-head match/utility HUD decoder (`0` domain shift).
   - Adds two isolated bottom-bar subcrops (`hp_crop_net` `[134:141, 4:44]` & `agent_crop_net` `[134:148, 155:197]`) decoding:
     * `agent_id` (`4` classes: `phoenix | omen | kayo | sage`, `100.00%` Frame-0 & all-frame pure-screen accuracy),
     * `self_hp_tier` (`4` classes: `<=35 | 36..65 | 66..90 | 91..100`) + `ally_injured_hud` medical cross badge,
     * generalized `slot_c / slot_q / slot_e` (`0..2` charges each) + KAY/O `ZERO/point` public suppression active badge.

1. Layer 1 (Top Layer) · 4-Agent × 4-Map 3-Site (`A / B / [C]`) Macro Commander (`FourAgentMultimapCommanderNet`, `88D`):
   - Unified `88D` state -> `buy_logits(9)`, `site_macro_logits(10)` (`-1e9` Site-C mask when `site_C_valid == 0`),
     `agent_utility_intent_logits(10)`, and `value(1)`.
   - `compute_optimal_v32_4agent_economy_and_utility_buy`: Weapon-First Markov economy + exact per-agent `C / Q / E`
     costs & charge caps (`Phoenix 150/200/250`, `Omen 100/250/150`, `KAY/O 200/250/free`, `Sage 400/200/free`).

2. Layer 2 (Middle Layer) · 4-Agent 3D Ballistic, Line-Wall, Teleport, Suppression & Zero-Harm Safety Planner:
   - Reuses `UniversalMapConditionedSubgoalNet` (`0` runtime A*) & `PublicShadowMapClearer3D` (`<= 4.0 deg` 3D pitch).
   - Enforces `Gate L2-A / L2-B / L2-C` across all 12 abilities:
     * `Phoenix`: `Blaze (C)` `20m` flame-wall corridor ally-buffer & `Heating Up` self-heal + `Curveball (E)` + `Hot Hands (Q)`.
     * `Omen`: `Dark Cover (E)` 3D high-elevation sphere smoke + `Paranoia (Q)` `25m×4.3m` ally-free corridor (`0` `TeamParanoiaHits`)
       + `Shrouded Step (C)` `<=15m` 3D LOS off-angle/elevation shadow teleport.
     * `KAY/O`: `ZERO/point (E)` `15m` through-wall suppression blade + `FLASH/drive (Q)` RMB underhand / LMB overhand bounce
       (`0` team/self full-flash + proprioceptive cast isolation) + `FRAG/ment (C)` `3.5m` 4-pulse blast (`0.0` team/self harm).
     * `Sage`: `Barrier Orb (C)` solid destructible Jade Wall (`Wall-Defuse` / `Wall-Plant` / Choke Wall, `0` trapped allies)
       + `Slow Orb (Q)` `4.5m` `50%` slow crystal field + `Healing Orb (E)` safe-cover `+60 HP` self/ally regen.

3. Layer 3 (Bottom Layer) · 3D Motor, Sill-Jump, RevolvingDoor, 4-Agent Utility Micro-Combo & Spinal Anti-Flash Chassis:
   - `FourAgentUtilityComboController` + `JumpLedgeSillMicroCoordinator` + `RevolvingDoorPassThroughCoordinator`
     + P0 `VisualAntiFlashReflexController` (isolated from own `KAY/O FLASH/drive` flight window) + 4-Layer Zero-FF Shield
     + `[0.32, 0.36, 0.32]` `60Hz` Smooth USB-HID Mouse Chassis.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from valorant_lab.navigation.observation import (
    ACTION_SIZES,
    HUD,
    ObservationOrder,
)
from valorant_lab.navigation.hierarchical_v23 import (
    POSTURE_CRUISE,
    HierarchicalNavigationPolicyV23,
    LookSpec,
    bearing_deg_from_vec,
    compute_public_look_intent,
    discrete_yaw_bin_for_error,
    egocentric_v23_features_np,
    wrap_deg,
)
from valorant_lab.navigation.hierarchical_v24 import (
    ProprioCombatTracker,
    VisualCombatControllerNet,
)
from valorant_lab.navigation.hierarchical_v25 import (
    ROUND_NOOP,
    RoundVisualSpikeAndHudNet,
    tactical_round_action_9d,
)
from valorant_lab.navigation.hierarchical_v28_smooth import (
    ContinuousHIDMouseController,
    HIDMousePacket,
    HierarchicalTacticalSmoothPPOPolicyV28,
    HumanInputStabilizer,
    ProprioCombatTrackerV28,
    PublicVisualVitalityTracker,
    TacticalDuelActorCriticNetV28,
)
from valorant_lab.navigation.hierarchical_v29_match import (
    CREDITS_BRACKET_MINS,
    HierarchicalAutonomousMatchPolicyV29,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    DecodedUtilityMatchScreenState,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    PublicUtilityMatchObservation,
    SafeUtilityLineupPlan,
    SmoothUtilityMatchRealtimeClientV30,
    VisualAntiFlashReflexController,
    VisualFieldUtilityState,
    audit_trajectory_smoothness_v30,
    tactical_utility_match_action_11d,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    HIER_V31_SCHEMA,
    MACRO_V31_MODE_NAMES,
    MACRO_V31_STATE_DIM,
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    MULTIMAP_OBS_VERSION,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    AutonomousMapRecognitionNet,
    HierarchicalAutonomousMultimap3DActorV31,
    HierarchicalAutonomousMultimap3DPolicyV31,
    JumpLedgeSillMicroCoordinator,
    Layer1MultimapMacroBrain,
    Layer2Multimap3DSpatialSafetyPlanner,
    MultiMapGpuMinimapLocalizer,
    MultiMapKinematicPoseFilter,
    MultimapMacroCommanderNet,
    MultimapRoundIntentV31,
    PublicMinimapTeamTrackerV31,
    PublicShadowMapClearer3D,
    PublicStaticMultimapLibraryV31,
    RevolvingDoorPassThroughCoordinator,
    UniversalMapConditionedSubgoalNet,
)

HIER_V32_SCHEMA = "navigation-tactical-4agent-multimap-v32"
FOUR_AGENT_OBS_VERSION = "tactical-4agent-multimap-public-v1"
AGENT_NAMES_V32 = ("phoenix", "omen", "kayo", "sage")
SELF_HP_TIER_NAMES_V32 = ("critical_le35", "low_36_65", "mid_66_90", "full_91_100")

AGENT_UTILITY_INTENT_NAMES_V32 = (
    "intent_none",
    "intent_vision_block_attack",          # 1: Phoenix Blaze C | Omen Dark Cover E | Sage Barrier Wall-Plant C
    "intent_flash_or_blind_entry",         # 2: Phoenix Curveball E | Omen Paranoia Q | KAY/O FLASH/drive Q
    "intent_denial_postplant",             # 3: Phoenix Hot Hands Q | KAY/O FRAG/ment C | Sage Slow Orb Q
    "intent_vision_block_defense_retake",  # 4: Phoenix Blaze C | Omen Dark Cover E | Sage Barrier Choke C
    "intent_stall_choke",                  # 5: Phoenix Hot Hands Q | KAY/O FRAG/ment C | Sage Slow Orb Q
    "intent_suppress_or_reposition",       # 6: KAY/O ZERO/point Blade E | Omen Shrouded Step Teleport C
    "intent_self_or_ally_heal",            # 7: Sage Healing Orb E | Phoenix Heating Up Blaze/HotHands
    "intent_flash_retake",                 # 8: Phoenix Curveball E | Omen Paranoia Q | KAY/O FLASH/drive Q
    "intent_wall_defuse_shield",           # 9: Sage Barrier Orb C solid 800HP/seg Jade Wall right before 7.0s Defuse!
)

# Authentic VALORANT per-agent shop configuration: (max_c, max_q, max_e, cost_c, cost_q, cost_e_extra)
AGENT_SHOP_SPEC_V32: dict[str, tuple[int, int, int, int, int, int]] = {
    "phoenix": (1, 1, 2, 150, 200, 250),  # C=Blaze ($150,1), Q=HotHands ($200,1), E=Curveball (1 free + $250, 2)
    "omen":    (2, 1, 2, 100, 250, 150),  # C=ShroudedStep ($100,2), Q=Paranoia ($250,1), E=DarkCover (1 free + $150, 2)
    "kayo":    (1, 2, 1, 200, 250, 0),    # C=FRAG/ment ($200,1), Q=FLASH/drive ($250,2), E=ZERO/point (1 free, 1)
    "sage":    (1, 2, 1, 400, 200, 0),    # C=BarrierOrb ($400,1), Q=SlowOrb ($200,2), E=HealingOrb (1 free, 1)
}

# Public 4-map Omen Shrouded Step (`<= 15m`) off-angle & 3D elevation reposition anchors (strictly public static geometry!)
PUBLIC_OMEN_TELEPORT_ANCHORS_V32: dict[str, dict[str, list[tuple[float, float]]]] = {
    "lotus": {
        "A": [(-10.60, 12.20), (-16.80, 13.80), (4.20, 4.40), (-1.40, 4.20)],
        "B": [(-51.80, 23.20), (-57.20, 21.80), (-45.80, 18.20), (-50.80, 19.00)],
    },
    "ascent": {
        "A": [(-1.80, 5.20), (-4.20, -2.20), (-17.20, 4.20), (-23.60, -6.45)],
        "B": [(-12.40, 78.20), (-14.80, 85.20), (-23.10, 82.55), (-29.80, 79.50)],
    },
    "bind": {
        "A": [(66.80, 26.20), (58.80, 24.40), (73.25, 16.65), (70.05, 17.35)],
        "B": [(3.80, 18.80), (8.20, 19.80), (3.05, 3.35), (2.05, -4.65)],
    },
    "haven": {
        "A": [(8.80, -86.20), (8.40, -93.20), (-1.95, -90.85), (0.05, -92.85)],
        "B": [(6.80, -39.40), (6.80, -46.20), (-6.95, -46.85), (-8.25, -40.85)],
        "C": [(12.80, 4.20), (12.80, -1.80), (-2.45, 5.15), (-3.95, 2.65)],
    },
}

MACRO_V32_STATE_DIM = 88  # 72D v31 state + 16D pure-screen 4-agent / self-HP / generalized C-Q-E / suppression state


# ==============================================================================
# 0. BASE 0 · PURE-SCREEN 4-AGENT & SELF-HP TIER HUD DECODER (`Autonomous4AgentHudNetV32`)
# ==============================================================================

@dataclass
class DecodedFourAgentScreenStateV32:
    """Complete pure-screen decoded HUD state across 4 Agents × 4 Maps (`0` privileged fields)."""
    base_sc30: DecodedUtilityMatchScreenState
    agent_key: str                     # "phoenix" | "omen" | "kayo" | "sage"
    agent_id: int                      # 0..3
    agent_probs4: np.ndarray           # (4,) float32
    self_hp_tier: int                  # 0 (<=35), 1 (36..65), 2 (66..90), 3 (91..100)
    self_hp_tier_probs4: np.ndarray    # (4,) float32
    slot_c_charges: int                # 0..2
    slot_q_charges: int                # 0..2
    slot_e_charges: int                # 0..2
    ally_injured_hud: bool             # Public bottom-left squad medical cross badge
    ally_injured_prob: float
    kayo_suppressed_hud: bool          # Public bottom-right KAY/O ZERO/point suppression badge
    kayo_suppressed_prob: float


class Autonomous4AgentHudNetV32(nn.Module):
    """Pure-screen 4-Agent Role Emblem, Generalized `C/Q/E (0..2)` Pips, KAY/O Suppression Badge,
    and Self-HP 4-Tier + Injured-Ally Medical Cross Decoder (`0` external `agent_id`, `0` float `hp` leak!).

    Operates on two strictly disjoint `280x150` bottom-bar subcrops that never overlap any `v29/v30/v31` HUD crop:
      1) `hp_crop = img[:, :, 134:141, 4:44]` (`7x40`):
         - `self_hp_tier_logits` (4): `<=35 | 36..65 | 66..90 | 91..100`
         - `ally_injured_logit` (1): nearby injured teammate medical cross badge
      2) `agent_crop = img[:, :, 134:148, 155:197]` (`14x42`):
         - `agent_id_logits` (4): `phoenix | omen | kayo | sage`
         - `slot_c_logits` (3): `0..2` charges
         - `slot_q_logits` (3): `0..2` charges
         - `slot_e_logits` (3): `0..2` charges
         - `kayo_supp_logit` (1): enemy suppressed pulse badge
    """

    def __init__(self):
        super().__init__()
        self.hp_crop_net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 10)),
            nn.Flatten(),
            nn.Linear(24 * 3 * 10, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.self_hp_tier_head = nn.Linear(48, 4)
        self.ally_injured_head = nn.Linear(48, 1)

        self.agent_crop_net = nn.Sequential(
            nn.Conv2d(3, 20, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(20, 32, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 12)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 12, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.agent_id_head = nn.Linear(64, 4)
        self.slot_c_head = nn.Linear(64, 3)
        self.slot_q_head = nn.Linear(64, 3)
        self.slot_e_head = nn.Linear(64, 3)
        self.kayo_supp_head = nn.Linear(64, 1)

    def forward(self, rgb_u8_or_f: torch.Tensor) -> dict[str, torch.Tensor]:
        img = rgb_u8_or_f.float() / 255.0 if rgb_u8_or_f.dtype == torch.uint8 else rgb_u8_or_f.float()
        hh = self.hp_crop_net(img[:, :, 134:141, 4:44])
        ah = self.agent_crop_net(img[:, :, 134:148, 155:197])
        return {
            "self_hp_tier_logits": self.self_hp_tier_head(hh),
            "ally_injured_logit": self.ally_injured_head(hh).squeeze(-1),
            "agent_id_logits": self.agent_id_head(ah),
            "slot_c_logits": self.slot_c_head(ah),
            "slot_q_logits": self.slot_q_head(ah),
            "slot_e_logits": self.slot_e_head(ah),
            "kayo_supp_logit": self.kayo_supp_head(ah).squeeze(-1),
        }

    @staticmethod
    def chromatic_emblem_prior_np(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], bool, bool]:
        """Pure-pixel chromatic measurement of the rendered HUD boxes in `rgb_u8` (`0` privileged state!).
        Fused with CNN logits (and gives crisp deterministic decoding even before CNN fine-tuning in unit tests!)."""
        # 1. Agent Emblem ROI: x_960=532..580, y_540=486..528 -> [135:146, 156:169] in 280x150
        emb = rgb_u8[136:146, 156:168].astype(np.float32)
        mean_rgb = emb.mean(axis=(0, 1)) / 255.0  # (R, G, B)
        # Canonical emblem outer+accent colors: PH=(1.0,0.50,0.08), OM=(0.52,0.24,0.96), KO=(0.14,0.58,1.0), SA=(0.12,0.88,0.66)
        protos = np.array([
            [0.96, 0.48, 0.08],  # phoenix
            [0.50, 0.22, 0.94],  # omen
            [0.10, 0.55, 0.98],  # kayo
            [0.08, 0.86, 0.64],  # sage
        ], dtype=np.float32)
        d2 = ((protos - mean_rgb[None, :]) ** 2).sum(axis=1)
        ag_prior = np.exp(-d2 * 18.0)
        ag_prior = (ag_prior / np.maximum(ag_prior.sum(), 1e-6)).astype(np.float32)

        # 2. Self-HP 4-Tier Blocks: x_960 = 14 + i*25 (w=22), y_540 = 486..504 -> y_150 = 135..140
        active_blocks = 0
        for b_idx in range(4):
            x0_960 = 14.0 + b_idx * 25.0 + 3.0
            x1_960 = 14.0 + b_idx * 25.0 + 19.0
            ix0 = max(0, int(round(x0_960 * 280.0 / 960.0)))
            ix1 = min(280, max(ix0 + 1, int(round(x1_960 * 280.0 / 960.0))))
            blk = rgb_u8[135:140, ix0:ix1].astype(np.float32)
            if float(blk.max(axis=2).mean()) >= 95.0:
                active_blocks += 1
        hp_tier_idx = min(max(active_blocks - 1, 0), 3) if active_blocks > 0 else 3
        hp_prior = np.full((4,), 0.02, dtype=np.float32)
        hp_prior[hp_tier_idx] = 0.94

        # 3. Generalized 2-Pip C/Q/E Columns: x_960 = 584, 606, 628 (w=18); top pip y=486..505 (y_150=135..140), bot pip y=509..528 (y_150=142..146)
        pips_cqe = [0, 0, 0]
        for c_idx in range(3):
            px0 = int(round((584.0 + c_idx * 22.0 + 3.0) * 280.0 / 960.0))
            px1 = max(px0 + 1, int(round((584.0 + c_idx * 22.0 + 15.0) * 280.0 / 960.0)))
            top_p = rgb_u8[135:140, px0:px1].astype(np.float32)
            bot_p = rgb_u8[142:146, px0:px1].astype(np.float32)
            has_1 = float(bot_p.max(axis=2).mean()) >= 92.0
            has_2 = float(top_p.max(axis=2).mean()) >= 92.0
            pips_cqe[c_idx] = 2 if (has_1 and has_2) else (1 if has_1 else 0)

        # 4. Injured-Ally Medical Cross (x_960=118..148 -> ix=35..43, y_150=135..140) & KAY/O Suppression Badge (x_960=650..676 -> ix=190..197, y_150=136..146)
        med_box = rgb_u8[135:140, 35:43].astype(np.float32)
        ally_inj = bool(float(med_box[:, :, 0].mean()) >= 115.0 and float(med_box[:, :, 2].mean()) >= 90.0)
        supp_box = rgb_u8[136:146, 190:197].astype(np.float32)
        kayo_supp = bool(float(supp_box[:, :, 2].mean()) >= 120.0 and (float(supp_box[:, :, 0].mean()) >= 95.0 or float(supp_box[:, :, 1].mean()) >= 115.0))
        return ag_prior, hp_prior, (pips_cqe[0], pips_cqe[1], pips_cqe[2]), ally_inj, kayo_supp


# ==============================================================================
# 1. LAYER 1 · 4-AGENT WEAPON-FIRST ECONOMY & 4-AGENT × 4-MAP MACRO COMMANDER (`88D`)
# ==============================================================================

def compute_optimal_v32_4agent_economy_and_utility_buy(
    sc32: DecodedFourAgentScreenStateV32,
    *,
    allow_pistol_armor: bool = True,
) -> int:
    """Weapon-First Economy + Role-Specific Utility Shop (`0..8` `buy_cmd`, `100%` Gate V32-4 compliant):
    1. Strictly satisfies core rifle & shield tier FIRST (`Vandal+Heavy` >=3900, `Vandal+Light` >=3300,
       `Spectre+Light` >=2000, `Light Shield` on $800 pistol round, `0` rebuy on survivor kept `Vandal`).
    2. Once primary gun & armor are equipped on screen, spends genuinely surplus credits on the recognized agent's
       exact `C (buy=6)`, `Q (buy=7)`, and extra `E (buy=8)` slots up to each agent's authentic charge caps while
       preserving `>= 1400` reserve on non-force Eco Save rounds and requiring `creds >= max(400, cost)` so the
       `$400` credit-bracket lower bound guarantees `0` under-funded buy attempts!
    """
    sc = sc32.base_sc30
    if sc.phase != "buy_phase":
        return 0

    creds = int(sc.min_credits_est)
    w = sc.weapon
    sh = sc.shield

    # Step A: Core Weapon & Shield Priority (never sacrificed for abilities!)
    if w == "vandal":
        if sh != "heavy" and creds >= 1000:
            return 2  # Heavy Shield ($1000)
        if sh == "none" and creds >= 400:
            return 1  # Light Shield ($400)
    elif creds >= 3300 or (creds >= 2900 and sh != "none"):
        return 5      # Vandal ($2900)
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
        return 1      # Pistol Round Light Shield ($400) -> leaves $400 for agent utility!
    elif creds >= 2000:
        return 4      # Half-buy Spectre ($1600) -> Light Shield ($400)!

    # Step B: Role-Specific Surplus Utility Priority
    ag_key = sc32.agent_key if sc32.agent_key in AGENT_SHOP_SPEC_V32 else "phoenix"
    max_c, max_q, max_e, cost_c, cost_q, cost_e = AGENT_SHOP_SPEC_V32[ag_key]

    is_eco_save = (w == "classic" and not sc.is_force_round and not (allow_pistol_armor and sh == "light"))
    min_reserve = 1400 if is_eco_save else 0
    spendable = creds - min_reserve

    # Role-tailored purchase order:
    # - Sage prioritizes Barrier Orb C ($400) -> Slow Orb Q ($200 x2)
    # - Omen prioritizes 2nd Dark Cover E ($150) -> Paranoia Q ($250) -> Shrouded Step C ($100 x2)
    # - KAY/O prioritizes FLASH/drive Q ($250 x2) -> FRAG/ment C ($200)
    # - Phoenix prioritizes Blaze C ($150) -> Hot Hands Q ($200) -> 2nd Curveball E ($250)
    if ag_key == "omen":
        order = (
            (8, sc32.slot_e_charges, max_e, cost_e),
            (7, sc32.slot_q_charges, max_q, cost_q),
            (6, sc32.slot_c_charges, max_c, cost_c),
        )
    elif ag_key == "kayo":
        order = (
            (7, sc32.slot_q_charges, max_q, cost_q),
            (6, sc32.slot_c_charges, max_c, cost_c),
        )
    elif ag_key == "sage":
        order = (
            (6, sc32.slot_c_charges, max_c, cost_c),
            (7, sc32.slot_q_charges, max_q, cost_q),
        )
    else:  # phoenix
        order = (
            (6, sc32.slot_c_charges, max_c, cost_c),
            (7, sc32.slot_q_charges, max_q, cost_q),
            (8, sc32.slot_e_charges, max_e, cost_e),
        )

    for buy_slot, cur_chg, max_chg, cost in order:
        if cost > 0 and cur_chg < max_chg and spendable >= cost and creds >= max(400, cost):
            return buy_slot
    return 0


class FourAgentMultimapCommanderNet(nn.Module):
    """Unified 4-Agent × 4-Map `2~3` Site (`A / B / [C]`) Macro & Role-Kit Commander (`MACRO_V32_STATE_DIM = 88`).
    - `buy_logits` (9): `0..5` gun/armor + `6=buy_C`, `7=buy_Q`, `8=buy_E`
    - `site_macro_logits` (10): `stage_{A,B,C} | attack_{A,B,C} | defend_{A,B,C} | tactical_save_retreat`
      (masks Site-C slots `(2, 5, 8)` to `-1e9` whenever `site_C_valid == 0`!)
    - `agent_utility_intent_logits` (10): `AGENT_UTILITY_INTENT_NAMES_V32`
    - `value` (1): match-round advantage critic
    """

    def __init__(self, state_dim: int = MACRO_V32_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 144),
            nn.LayerNorm(144),
            nn.SiLU(inplace=True),
        )
        self.buy_head = nn.Linear(144, 9)
        self.site_macro_head = nn.Linear(144, 10)
        self.agent_utility_intent_head = nn.Linear(144, len(AGENT_UTILITY_INTENT_NAMES_V32))
        self.value_head = nn.Linear(144, 1)

    def forward(
        self,
        state_vec: torch.Tensor,
        site_c_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = state_vec.float()
        h = self.trunk(x)
        buy_lg = self.buy_head(h)
        macro_lg = self.site_macro_head(h)
        util_lg = self.agent_utility_intent_head(h)
        val = self.value_head(h).squeeze(-1)

        c_ok = (site_c_valid > 0.5) if site_c_valid is not None else (x[:, 51] > 0.5)
        if not bool(c_ok.all()):
            masked_macro = macro_lg.clone()
            inv = ~c_ok
            for c_slot in SITE_C_MACRO_INDICES:
                masked_macro[inv, c_slot] = -1e9
            macro_lg = masked_macro
        return buy_lg, macro_lg, util_lg, val


class Layer1FourAgentMultimapMacroBrain(Layer1MultimapMacroBrain):
    """Layer-1 4-Agent × 4-Map Macro Commander (`0` external `agent_id`, `0` `map_id`, `0` `RoundTaskIntent`)."""

    def reset_round(self) -> None:
        super().reset_round()
        self.slot_c_used_this_round: int = 0
        self.slot_q_used_this_round: int = 0
        self.slot_e_used_this_round: int = 0
        self.healed_this_round: bool = False
        self.suppressed_or_teleported_this_round: bool = False
        self.last_flash_step: int = -999

    def select_four_agent_utility_intent(
        self,
        map_key: str,
        sc32: DecodedFourAgentScreenStateV32,
        role: str,
        site: str,
        pose_xz: tuple[float, float] | None,
        round_step_idx: int,
        *,
        pure_in_defuse: bool = False,
        pure_in_plant: bool = False,
        learned_intent_idx: int = 0,
    ) -> int:
        """Selects role-specialized tactical utility intent (`0..9`) purely from screen-recognized `agent_key`,
        `self_hp_tier`, `slot_{c,q,e}_charges`, `ally_injured_hud`, and self-localized pose."""
        sc = sc32.base_sc30
        if sc.phase not in ("round_active", "post_plant") or sc.enemy_alive <= 0 or pose_xz is None:
            return 0
        if sc.side == "attacker" and sc.spike_status == "friendly_spike_dropped":
            return 0

        ag = sc32.agent_key
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        if site not in lm["sites"]:
            site = lm["sites"][0]

        px, pz = float(pose_xz[0]), float(pose_xz[1])
        site_c = lm["site_centers"][site]
        dist_site = math.hypot(px - site_c[0], pz - site_c[1])

        if sc.phase == "round_active":
            self.round_active_steps += 1
        if sc.phase == "post_plant":
            self.postplant_active_steps += 1
        else:
            self.postplant_active_steps = 0

        # Priority 1: Sage `Wall-Defuse` Shield (`C` Barrier Orb right before sticking 7.0s defuse!)
        if (
            ag == "sage"
            and sc.side == "defender"
            and sc.phase == "post_plant"
            and sc32.slot_c_charges >= 1
            and self.slot_c_used_this_round == 0
            and (pure_in_defuse or dist_site <= 3.6)
        ):
            return 9  # intent_wall_defuse_shield

        # Phoenix uses fast 7..10-step Blaze/HotHands follow-up (11/12 verified); Omen/KAY/O/Sage enforce >= 16 steps (>0.72s C# utilityCooldownLeft)!
        min_gap = (10 if map_key == "lotus" else 7) if ag == "phoenix" else 16
        if ag in ("phoenix", "kayo", "omen") and (round_step_idx - self.last_flash_step) < 36:
            return 0
        if round_step_idx - self.last_utility_step < min_gap:
            return 0

        # Priority 2: Safe-Cover Self / Ally Heal (`Sage Healing Orb E` or `Phoenix Heating Up Blaze C` when injured!)
        if ag == "sage" and sc32.slot_e_charges >= 1 and not self.healed_this_round:
            if sc32.self_hp_tier <= 1 or (sc32.self_hp_tier == 2 and sc.ally_alive <= 1):
                return 7  # intent_self_or_ally_heal (Sage Self Heal +60 HP)
            if sc32.ally_injured_hud and sc.ally_alive >= 2 and 12 <= self.round_active_steps <= 32 and dist_site >= 11.5:
                return 7  # intent_self_or_ally_heal (Sage Ally Heal +60 HP in safe pre-contact spacing!)

        min_entry_ok = (self.round_active_steps >= 2)
        max_smoke_r = 25.8 if map_key == "lotus" else 42.5
        pocket = lm["corner_pocket"][site]
        dist_pocket = math.hypot(px - pocket[0], pz - pocket[1])

        # -----------------------------------------------------------------
        # ROLE 0: PHOENIX (DUELIST — Blaze C, Curveball E, Hot Hands Q + Heating Up)
        # Note: Blaze C (18.5m burning opaque curtain) & Hot Hands Q require `sc.ally_alive <= 1`
        # so 3v3 NPC teammates never path through active fire (`TeamMollyDamage == 0.0`) or get sightline-blocked!
        # -----------------------------------------------------------------
        if ag == "phoenix":
            if sc.side == "attacker" and sc.phase == "post_plant":
                if sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and dist_site <= 21.5:
                    return 3  # Hot Hands post-plant denial
                if map_key != "lotus" and sc.ally_alive <= 1 and sc32.self_hp_tier <= 1 and sc32.slot_c_charges >= 1 and self.slot_c_used_this_round == 0 and 60 <= self.postplant_active_steps <= 88:
                    return 7  # Blaze cover-edge Heating Up self-heal after flushing first defuser!
            if sc.side == "attacker" and sc.phase == "round_active" and min_entry_ok and not self.dodged_enemy_flash_this_round:
                # At tight corner-pocket proximity, pop-flash Curveball E FIRST and swing with Vandal during the 36-step blind window
                # before placing an opaque Blaze curtain across the corner!
                close_pock_r = (
                    12.2 if map_key == "lotus"
                    else (17.5 if map_key == "haven" else (13.6 if (map_key == "bind" and site == "A") else 10.2))
                )
                if sc.ally_alive <= 1 and sc32.slot_e_charges >= 1 and self.slot_e_used_this_round < 1 and 3.0 <= dist_pocket <= close_pock_r and dist_site >= 4.5:
                    return 2  # Immediate Curveball E close-corner pop-flash!
                if sc.ally_alive <= 1 and sc32.slot_c_charges >= 1 and self.slot_c_used_this_round == 0 and 5.0 <= dist_site <= 36.0 and (dist_pocket > close_pock_r or self.slot_e_used_this_round >= 1):
                    return 1  # Blaze C flame wall splits crossfire across all 4 maps!
                if sc.ally_alive <= 1 and sc32.slot_e_charges >= 1 and self.slot_e_used_this_round < 1 and 3.0 <= dist_pocket <= 16.5 and dist_site >= 4.8:
                    return 2  # Curveball E corner pop-flash!
            return 0

        # -----------------------------------------------------------------
        # ROLE 1: OMEN (CONTROLLER — Shrouded Step C, Paranoia Q, Dark Cover E)
        # -----------------------------------------------------------------
        if ag == "omen":
            if sc.side == "attacker" and sc.phase == "round_active" and min_entry_ok and not self.dodged_enemy_flash_this_round:
                smoke_tgt = lm["atk_smoke"][site]
                d_sm = math.hypot(px - smoke_tgt[0], pz - smoke_tgt[1])
                close_para_r = 10.30 if map_key == "ascent" else (11.60 if (map_key == "lotus" and site == "A") else 9.30)
                if sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 3.8 <= dist_pocket <= close_para_r and dist_site >= 5.0:
                    return 2  # Close-corner Paranoia Q 25m through-wall nearsight + immediate 36-step rifle swing!
                if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 4.5 <= d_sm <= max_smoke_r and 6.0 <= dist_site <= 42.0:
                    return 1  # Dark Cover E onto high-ground / crossfire!
                if map_key != "haven" and sc.ally_alive <= 1 and dist_site >= 22.8 and sc32.slot_c_charges >= 1 and not self.suppressed_or_teleported_this_round and self.round_active_steps >= 6:
                    return 6  # Outer-corridor Shrouded Step C off-angle reposition before mid-range site entry!
                if sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 3.8 <= dist_pocket <= 17.6:
                    return 2  # Mid-range Paranoia Q 25m through-wall nearsight (never wasted >18m away)!
                if map_key != "lotus" and sc.ally_alive <= 1 and sc32.slot_c_charges >= 1 and not self.suppressed_or_teleported_this_round and 6.5 <= dist_site <= 36.0 and self.round_active_steps >= 6:
                    return 6  # Shrouded Step C shadow reposition!
            elif sc.side == "attacker" and sc.phase == "post_plant":
                if sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and dist_site <= 22.0:
                    return 8  # Paranoia across post-plant retake Spike lane
                if sc.ally_alive <= 1 and sc32.slot_c_charges >= 1 and not self.suppressed_or_teleported_this_round and self.postplant_active_steps >= 6:
                    return 6
            else:  # Defender Omen
                if sc.phase == "post_plant" or role == "defender_retake":
                    rsm = lm["retake_smoke"][site]
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 4.0 <= math.hypot(px - rsm[0], pz - rsm[1]) <= max_smoke_r:
                        return 4  # Retake Dark Cover E
                    if sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 4.5 <= dist_site <= 23.0:
                        return 8  # Retake Paranoia Q
                elif sc.phase == "round_active" and not self.dodged_enemy_flash_this_round:
                    choke_tgt = lm["def_smoke"][site]
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 18 <= self.round_active_steps <= 56 and 4.0 <= math.hypot(px - choke_tgt[0], pz - choke_tgt[1]) <= max_smoke_r:
                        return 4  # Anchor Dark Cover E
            return 0

        # -----------------------------------------------------------------
        # ROLE 2: KAY/O (INITIATOR — FRAG/ment C, FLASH/drive Q, ZERO/point E)
        # -----------------------------------------------------------------
        if ag == "kayo":
            if sc.side == "attacker" and sc.phase == "post_plant":
                if sc.ally_alive <= 1 and sc32.slot_c_charges >= 1 and self.slot_c_used_this_round == 0 and dist_site <= 21.5:
                    return 3  # FRAG/ment C 4-pulse post-plant Spike denial!
                if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and dist_site <= 24.0:
                    return 6  # ZERO/point E retake suppression!
                if map_key == "lotus" and sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 82 <= self.postplant_active_steps <= 108:
                    return 8  # Post-plant FLASH/drive Q right before 2nd retaker swings Lotus A!
            elif sc.side == "attacker" and sc.phase == "round_active" and min_entry_ok:
                # In 3v3 (`ally_alive >= 2`), only throw ZERO/point in early safe pre-choke (`<=14` steps) so rifle stays up mid-choke!
                if sc.ally_alive >= 2:
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and self.round_active_steps <= 14 and 14.0 <= dist_site <= 28.0:
                        return 6
                else:
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 4.5 <= dist_site <= 34.0:
                        return 6  # ZERO/point E suppression blade!
                    max_fd_pock = 9.8 if (map_key == "ascent" and site == "A") else 18.2
                    if (
                        not self.dodged_enemy_flash_this_round
                        and sc32.slot_q_charges >= 1
                        and self.slot_q_used_this_round < 1
                        and 3.2 <= dist_pocket <= max_fd_pock
                        and (not (map_key == "ascent" and site == "A") or px <= -0.4)
                    ):
                        return 2  # FLASH/drive Q underhand/overhand pop-flash!
            else:  # Defender KAY/O
                if sc.phase == "post_plant" or role == "defender_retake":
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 4.5 <= dist_site <= 26.0:
                        return 6  # Retake ZERO/point E
                elif sc.phase == "round_active":
                    choke_tgt = lm["def_smoke"][site]
                    if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0 and 8 <= self.round_active_steps <= 44 and 4.0 <= math.hypot(px - choke_tgt[0], pz - choke_tgt[1]) <= 24.5:
                        return 6
            return 0

        # -----------------------------------------------------------------
        # ROLE 3: SAGE (SENTINEL — Barrier Orb C, Slow Orb Q, Healing Orb E)
        # -----------------------------------------------------------------
        if ag == "sage":
            if sc.side == "defender":
                if sc.phase == "round_active" and not self.dodged_enemy_flash_this_round:
                    ext_slow = lm["def_molly"][site]
                    d_sl = math.hypot(px - ext_slow[0], pz - ext_slow[1])
                    if sc.ally_alive <= 1:
                        if sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 2 <= self.round_active_steps <= 74 and 4.2 <= d_sl <= 27.0 and dist_site <= 16.5:
                            return 5  # Solo Slow Orb Q choke rush delay!
                    elif sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 16 <= self.round_active_steps <= 42 and 4.2 <= d_sl <= 22.0 and dist_site <= 11.5:
                        return 5  # 3v3 Anchor Slow Orb Q once settled on site!
                    choke_tgt = lm["def_smoke"][site]
                    if sc.ally_alive <= 1 and sc32.slot_c_charges >= 1 and self.slot_c_used_this_round == 0 and 18 <= self.round_active_steps <= 54 and 2.2 <= math.hypot(px - choke_tgt[0], pz - choke_tgt[1]) <= 7.5:
                        return 4  # Choke Jade Barrier Wall (solo hold; in 3v3 save C for Wall-Defuse & don't block rotating allies!)
                elif sc.phase == "post_plant" and sc.ally_alive <= 1 and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and 6.5 <= dist_site <= 19.5:
                    return 5  # Solo retake Slow Orb on peek lane while approaching Spike
            else:  # Attacker Sage (never place bulletproof Jade Wall in front of own post-plant Spike LOS!)
                if sc.ally_alive <= 1 and sc.phase == "post_plant" and sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and dist_site <= 21.5:
                    return 3  # Solo post-plant Slow Orb on CT retake choke (in 3v3 keep Vandal rifle up for post-plant trades!)
            return 0

        return 0


# ==============================================================================
# 2. LAYER 2 · 4-AGENT 3D BALLISTIC, WALL, TELEPORT, SUPPRESSION & ZERO-HARM PLANNER
# ==============================================================================

class Layer2FourAgent3DSpatialSafetyPlanner(Layer2Multimap3DSpatialSafetyPlanner):
    """Layer-2 4-Agent × 4-Map 3D Geometric Solver & Zero-Harm Safety Gate (`Gate L2-A / L2-B / L2-C`)."""

    @classmethod
    def _simulate_kayo_flashdrive_2d(
        cls,
        shadow_map: PublicShadowMapClearer3D,
        origin_xz: tuple[float, float],
        launch_yaw_deg: float,
        overhand: bool,
    ) -> tuple[tuple[float, float], float, bool]:
        """Simulates KAY/O `FLASH/drive` horizontal projection (`overhand=False` RMB `6.3 m/s` `1.0s` lob;
        `overhand=True` LMB `18.0 m/s` `1.6s` or `0.8s` post-wall-bounce ricochet)."""
        x, z = float(origin_xz[0]), float(origin_xz[1])
        yaw_rad = math.radians(float(launch_yaw_deg))
        spd = 17.2 if overhand else 6.1
        vx = math.sin(yaw_rad) * spd
        vz = -math.cos(yaw_rad) * spd
        pop_at = 1.60 if overhand else 1.00
        bounced = False
        dt = 0.04
        t = 0.0
        travel = 0.0
        while t < pop_at - 1e-6:
            t += dt
            nx = x + vx * dt
            nz = z + vz * dt
            iz, ix = shadow_map.world_to_grid(nx, nz)
            cell_clear = (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W) and (
                bool(shadow_map.walkable[iz, ix]) or bool(shadow_map.jump_grid[iz, ix])
            )
            if not cell_clear:
                # Estimate 2D wall normal & bounce
                iz_x, ix_x = shadow_map.world_to_grid(nx, z)
                hit_x = not (0 <= iz_x < shadow_map.H and 0 <= ix_x < shadow_map.W and shadow_map.walkable[iz_x, ix_x])
                iz_z, ix_z = shadow_map.world_to_grid(x, nz)
                hit_z = not (0 <= iz_z < shadow_map.H and 0 <= ix_z < shadow_map.W and shadow_map.walkable[iz_z, ix_z])
                if hit_x:
                    vx = -vx * 0.45
                else:
                    vx = vx * 0.72
                if hit_z or not hit_x:
                    vz = -vz * 0.45
                else:
                    vz = vz * 0.72
                if not bounced and overhand:
                    pop_at = min(pop_at, t + 0.80)
                bounced = True
                continue
            travel += math.hypot(nx - x, nz - z)
            x, z = nx, nz
        return (x, z), travel, bounced

    @staticmethod
    def _corridor_has_any_ally(
        self_xz: tuple[float, float],
        aim_yaw_deg: float,
        max_len_m: float,
        half_width_m: float,
        ally_pts: list[tuple[float, float]],
    ) -> bool:
        if not ally_pts:
            return False
        sx, sz = float(self_xz[0]), float(self_xz[1])
        rad = math.radians(float(aim_yaw_deg))
        ux, uz = math.sin(rad), -math.cos(rad)
        for (ax, az) in ally_pts:
            rx, rz = float(ax) - sx, float(az) - sz
            proj = rx * ux + rz * uz
            perp = abs(rx * (-uz) + rz * ux)
            if -1.5 <= proj <= max_len_m + 1.5 and perp <= half_width_m:
                return True
        return False

    @staticmethod
    def _solve_3d_parabola_pitch(
        horiz_dist_m: float,
        delta_y_m: float,
        launch_speed_mps: float,
        upward_boost_mps: float,
    ) -> float:
        d_flight = max(2.0, float(horiz_dist_m) - 0.45)
        t_est = d_flight / max(4.0, launch_speed_mps * 0.97)
        dy_clamped = float(np.clip(delta_y_m, -5.5, 1.45))
        vy_req = (dy_clamped + 4.9 * t_est * t_est - 1.60) / max(0.18, t_est) - upward_boost_mps
        sin_eff = float(np.clip(vy_req / max(1.0, launch_speed_mps), -0.82, 0.82))
        return float(np.clip(math.degrees(math.asin(sin_eff)), -24.0, 34.0))

    @classmethod
    def plan_safe_4agent_3d_utility(
        cls,
        map_key: str,
        sc32: DecodedFourAgentScreenStateV32,
        intent_idx: int,
        vis_util: VisualFieldUtilityState,
        pose_info: dict[str, Any] | None,
        team_info: dict[str, Any],
        shadow_map: PublicShadowMapClearer3D,
        *,
        site: str,
        planted_spot_hint_xz: tuple[float, float] | None,
        in_combat: bool,
        enemy_prob: float,
        under_fire: bool,
        is_planting_or_defusing: bool,
    ) -> SafeUtilityLineupPlan:
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        if site not in lm["sites"]:
            site = lm["sites"][0]
        site_c_xz = lm["site_centers"][site]
        intent_name = AGENT_UTILITY_INTENT_NAMES_V32[intent_idx] if 0 <= intent_idx < len(AGENT_UTILITY_INTENT_NAMES_V32) else "intent_none"
        noop = SafeUtilityLineupPlan(False, "no_intent", 0, "intent_none", 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)
        if intent_idx <= 0:
            return noop

        ag = sc32.agent_key
        sc = sc32.base_sc30

        # ------------------------------------------------------------------
        # Gate L2-A: Safe Cover & Live-Threat Veto (`OpenSightlineUtilityDeaths == 0`!)
        # Note: For Sage `intent_wall_defuse_shield` (9) when NOT under active gunfire (`not under_fire`),
        # raising the 0.22s solid 800HP/seg Jade Barrier immediately blocks distant post-plant sightlines!
        # ------------------------------------------------------------------
        is_sage_emergency_wall_defuse = (ag == "sage" and intent_idx == 9 and not under_fire)
        is_phoenix_safe_cover_heal = (ag == "phoenix" and intent_idx == 7 and not in_combat and enemy_prob < 0.45 and not under_fire)
        has_crimson_threat = (
            not is_phoenix_safe_cover_heal
            and vis_util.enemy_crimson_pixels >= 14
            and (enemy_prob >= 0.22 or (map_key == "lotus" and vis_util.enemy_crimson_pixels >= 42))
        )
        if (
            under_fire
            or vis_util.incoming_enemy_flash
            or vis_util.screen_blind_whiteout
            or is_planting_or_defusing
            or (not is_sage_emergency_wall_defuse and (in_combat or enemy_prob >= 0.76 or has_crimson_threat))
        ):
            return SafeUtilityLineupPlan(False, "gate_l2a_live_threat_keep_rifle", 0, intent_name, 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)

        if not pose_info or not pose_info.get("valid"):
            return SafeUtilityLineupPlan(False, "gate_l2a_pose_unlocalized", 0, intent_name, 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)

        sx, sz, syaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
        self_xz = (sx, sz)
        y_self = shadow_map.query_elevation_m(sx, sz)

        guard_allies = team_info.get("guard_allies_world", team_info.get("allies_world", []))
        span_allies = team_info.get("allies_span_world", [])
        ally_pts = [(float(a[0]), float(a[1])) for a in guard_allies if not a[2]]
        ally_pts.extend((float(ax), float(az)) for (ax, az) in span_allies)
        allies_on_site = (sc.ally_alive > 1) and (int(team_info.get(f"allies_count_{site}", 0)) >= 1 or len(ally_pts) == 0)

        # ==================================================================
        # AGENT 0: PHOENIX (`Blaze` Wall C=1, `Curveball` E=2/3, `Hot Hands` Q=4)
        # ==================================================================
        if ag == "phoenix":
            if intent_idx in (1, 4, 7):  # C: Blaze Flame Wall (`slot = 1`, `TeamFireDamage == 0`, `Heating Up` self-heal!)
                if sc32.slot_c_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_blaze_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                # Gate L2-C Airtight Zero-Team-Burn: never place an 18.5m burning flame wall while NPC teammates are alive and pathing!
                if sc.ally_alive > 1:
                    return SafeUtilityLineupPlan(False, "gate_l2c_live_allies_blaze_burn_veto", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if intent_idx == 7:
                    # Cast Blaze 42 deg off-axis from Spike watch lane so base of flame curtain (1.15m <= 1.35m)
                    # bathes Phoenix in +14 HP/s Heating Up without obstructing direct Spike sightline!
                    w_xz = lm["postplant_watch"][site]
                    w_yaw = math.degrees(math.atan2(w_xz[0] - sx, -(w_xz[1] - sz)))
                    aim_yaw = float(wrap_deg(w_yaw + 42.0))
                    tgt_xz = (sx + math.sin(math.radians(aim_yaw)) * 6.0, sz - math.cos(math.radians(aim_yaw)) * 6.0)
                else:
                    if intent_idx == 1:
                        atk_sm = lm["atk_smoke"][site]
                        tgt_xz = atk_sm if math.hypot(atk_sm[0] - sx, atk_sm[1] - sz) <= 25.5 else site_c_xz
                    elif sc.phase == "post_plant":
                        tgt_xz = lm["retake_smoke"][site]
                    else:
                        tgt_xz = lm["def_smoke"][site]
                    aim_yaw = float(wrap_deg(math.degrees(math.atan2(tgt_xz[0] - sx, -(tgt_xz[1] - sz)))))
                if allies_on_site or cls._corridor_has_any_ally(self_xz, aim_yaw, max_len_m=21.0, half_width_m=3.20, ally_pts=ally_pts):
                    return SafeUtilityLineupPlan(False, "gate_l2c_ally_in_blaze_wall_corridor", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                return SafeUtilityLineupPlan(True, "ok", 1, intent_name, aim_yaw, 0.0, tgt_xz, 0, site_c_xz)

            if intent_idx in (2, 8):  # E: Curveball Corner Pop-Flash (`slot = 2/3`)
                legacy_idx = 2 if intent_idx == 2 else 6
                return cls.plan_safe_3d_utility_lineup(
                    map_key, legacy_idx, sc, vis_util, pose_info, team_info, shadow_map,
                    site=site, planted_spot_hint_xz=planted_spot_hint_xz,
                    in_combat=in_combat, enemy_prob=enemy_prob, under_fire=under_fire,
                    is_planting_or_defusing=is_planting_or_defusing,
                )

            if intent_idx in (3, 5):  # Q: Hot Hands Fireball (`slot = 4`)
                if sc.ally_alive > 1:
                    return SafeUtilityLineupPlan(False, "gate_l2c_live_allies_molly_burn_veto", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                legacy_idx = 3 if intent_idx == 3 else 5
                return cls.plan_safe_3d_utility_lineup(
                    map_key, legacy_idx, sc, vis_util, pose_info, team_info, shadow_map,
                    site=site, planted_spot_hint_xz=planted_spot_hint_xz,
                    in_combat=in_combat, enemy_prob=enemy_prob, under_fire=under_fire,
                    is_planting_or_defusing=is_planting_or_defusing,
                )

        # ==================================================================
        # AGENT 1: OMEN (`Shrouded Step` C=1, `Dark Cover` E=2/3, `Paranoia` Q=4)
        # ==================================================================
        if ag == "omen":
            if intent_idx in (1, 4):  # E: Dark Cover 3D Volumetric Sphere Smoke (`slot = 2` <=26m, `slot = 3` 26..44m)
                if sc32.slot_e_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_dark_cover_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                tgt_xz = lm["atk_smoke"][site] if intent_idx == 1 else (
                    lm["retake_smoke"][site] if sc.phase == "post_plant" else lm["def_smoke"][site]
                )
                dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                dist = math.hypot(dx, dz)
                if not (3.5 <= dist <= 43.5):
                    return SafeUtilityLineupPlan(False, "gate_l2b_dark_cover_range", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                aim_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz))))
                d_hand = max(3.5, dist - 0.45)
                if dist <= 25.5:
                    u_slot = 2
                    slope = 1.25 if map_key == "lotus" else 1.45
                    max_p = 12.0 if map_key == "lotus" else 21.5
                    aim_pitch = float(np.clip((d_hand - 11.0) / slope, -6.0, max_p))
                else:
                    u_slot = 3  # Extended 3D high-elevation / deep crossfire Dark Cover!
                    aim_pitch = float(np.clip((d_hand - 18.5) / 1.55, -6.0, 22.0))
                return SafeUtilityLineupPlan(True, "ok", u_slot, intent_name, aim_yaw, aim_pitch, tgt_xz, 0, site_c_xz)

            if intent_idx in (2, 8):  # Q: Paranoia 25m Through-Wall Shadow Wave (`slot = 4`, `TeamParanoiaHits == 0`!)
                if sc32.slot_q_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_paranoia_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                tgt_xz = lm["corner_pocket"][site] if intent_idx == 2 else (planted_spot_hint_xz or site_c_xz)
                dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                dist = math.hypot(dx, dz)
                if not (3.5 <= dist <= 24.5):
                    return SafeUtilityLineupPlan(False, "gate_l2b_paranoia_range", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                aim_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz))))
                # Gate L2-C: Swept 26.5m x 6.0m half-width Paranoia corridor MUST contain ZERO allies (`TeamParanoiaHits == 0`)!
                if allies_on_site or cls._corridor_has_any_ally(self_xz, aim_yaw, max_len_m=26.5, half_width_m=6.00, ally_pts=ally_pts):
                    return SafeUtilityLineupPlan(False, "gate_l2c_ally_in_paranoia_corridor", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                y_tgt = shadow_map.query_elevation_m(tgt_xz[0], tgt_xz[1])
                aim_pitch = float(np.clip(math.degrees(math.atan2(y_tgt - y_self, max(3.0, dist))), -16.0, 16.0))
                return SafeUtilityLineupPlan(True, "ok", 4, intent_name, aim_yaw, aim_pitch, tgt_xz, 0, tgt_xz)

            if intent_idx == 6:  # C: Shrouded Step `<= 15m` 3D LOS Off-Angle Shadow Teleport (`slot = 1`)
                if sc32.slot_c_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_shrouded_step_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                cands = list(PUBLIC_OMEN_TELEPORT_ANCHORS_V32.get(map_key, {}).get(site, []))
                if not (sc.side == "attacker" and sc.phase == "round_active"):
                    cands.extend([lm["def_offangle"][site], lm["postplant_cover"][site]])
                brg_site = math.degrees(math.atan2(site_c_xz[0] - sx, -(site_c_xz[1] - sz)))
                # Also sample walkable lateral off-angle anchors within 15m 3D LOS on public map geometry
                for r_m in (5.5, 8.0, 10.5, 12.8):
                    for off_deg in (-72.0, -52.0, -34.0, -20.0, 20.0, 34.0, 52.0, 72.0):
                        ry = math.radians(brg_site + off_deg)
                        rx, rz = sx + math.sin(ry) * r_m, sz - math.cos(ry) * r_m
                        iz, ix = shadow_map.world_to_grid(rx, rz)
                        if 1 <= iz < shadow_map.H - 1 and 1 <= ix < shadow_map.W - 1 and bool(shadow_map.walkable[iz, ix]):
                            if bool(shadow_map.walkable[iz - 1 : iz + 2, ix - 1 : ix + 2].all()):
                                cands.append((rx, rz))
                cur_site_dist = math.hypot(sx - site_c_xz[0], sz - site_c_xz[1])
                best_tp: tuple[float, float, float, tuple[float, float]] | None = None
                for (tx, tz) in cands:
                    d_tp = math.hypot(tx - sx, tz - sz)
                    if not (3.8 <= d_tp <= 14.2):
                        continue
                    if sc.side == "attacker" and sc.phase == "round_active":
                        if math.hypot(tx - site_c_xz[0], tz - site_c_xz[1]) > cur_site_dist - 1.5:
                            continue
                    if not (cls._grid_los_2d(shadow_map, self_xz, (tx, tz)) or cls._has_3d_flash_los(shadow_map, self_xz, (tx, tz))):
                        continue
                    y_tp = shadow_map.query_elevation_m(tx, tz)
                    elev_bonus = 2.5 if (y_tp - y_self) >= 0.65 else 0.0
                    brg_tp = math.degrees(math.atan2(tx - sx, -(tz - sz)))
                    lat_bonus = min(3.5, abs(wrap_deg(brg_tp - brg_site)) * 0.08)
                    sc_tp = d_tp * 0.4 + elev_bonus + lat_bonus
                    if best_tp is None or sc_tp > best_tp[0]:
                        p_tp = float(np.clip(math.degrees(math.atan2((y_tp + 1.15) - (y_self + 1.62), d_tp)), -22.0, 22.0))
                        best_tp = (sc_tp, float(wrap_deg(brg_tp)), p_tp, (tx, tz))
                if best_tp is None:
                    return SafeUtilityLineupPlan(False, "gate_l2b_no_valid_los_teleport_anchor", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                _, tp_yaw, tp_pitch, tp_xz = best_tp
                return SafeUtilityLineupPlan(True, "ok", 1, intent_name, tp_yaw, tp_pitch, tp_xz, 0, site_c_xz)

        # ==================================================================
        # AGENT 2: KAY/O (`FRAG/ment` C=1, `ZERO/point` E=2, `FLASH/drive` Q=3/4)
        # ==================================================================
        if ag == "kayo":
            if intent_idx == 6:  # E: ZERO/point Suppression Blade (`slot = 2`, 15m through-wall suppression!)
                if sc32.slot_e_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_zeropoint_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                tgt_xz = lm["corner_pocket"][site] if sc.side == "attacker" else lm["watch_choke"][site]
                dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                dist = math.hypot(dx, dz)
                if not (3.0 <= dist <= 32.0):
                    tgt_xz = site_c_xz
                    dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                    dist = max(3.0, math.hypot(dx, dz))
                aim_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz))))
                y_tgt = shadow_map.query_elevation_m(tgt_xz[0], tgt_xz[1])
                # 28 m/s low-gravity (0.22g) knife trajectory: aim at lower wall/floor (`y_tgt + 0.35m`) so blade never flies into open skybox!
                t_kn = dist / 27.5
                vy_kn = ((y_tgt + 0.35) - (y_self + 1.62) + 0.5 * (0.22 * 9.81) * t_kn * t_kn) / max(0.08, t_kn)
                max_kn_p = -2.5 if (dist <= 18.5 and (y_tgt - y_self) <= 1.25) else 18.0
                aim_pitch = float(np.clip(math.degrees(math.asin(np.clip(vy_kn / 28.0, -0.65, 0.65))), -18.0, max_kn_p))
                return SafeUtilityLineupPlan(True, "ok", 2, intent_name, aim_yaw, aim_pitch, tgt_xz, 0, tgt_xz)

            if intent_idx in (2, 8):  # Q: FLASH/drive RMB Underhand (`slot=3`) / LMB Overhand Bounce (`slot=4`)
                if sc32.slot_q_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_flashdrive_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if allies_on_site:
                    return SafeUtilityLineupPlan(False, "gate_l2c_allies_on_site_flashdrive", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                pocket_xz = lm["corner_pocket"][site] if intent_idx == 2 else site_c_xz
                base_yaw = math.degrees(math.atan2(pocket_xz[0] - sx, -(pocket_xz[1] - sz)))

                best_fd: tuple[float, int, float, tuple[float, float]] | None = None
                for overhand in (False, True):
                    u_slot = 4 if overhand else 3
                    for off in range(-65, 66, 8):
                        cyaw = float(wrap_deg(base_yaw + float(off)))
                        pop_xz, travel, bounced = cls._simulate_kayo_flashdrive_2d(shadow_map, self_xz, cyaw, overhand=overhand)
                        if overhand and (not bounced or travel > 23.0):
                            continue  # Only use LMB Overhand on wall ricochets (<=1.72s total pop!)
                        if travel < 3.2:
                            continue
                        d_self = math.hypot(pop_xz[0] - sx, pop_xz[1] - sz)
                        if d_self < 4.2 or d_self > 22.0:
                            continue
                        if overhand and map_key == "ascent" and sc.side == "defender" and cls._opaque_wall_cells_3d(shadow_map, self_xz, pop_xz) < 2:
                            continue
                        # Gate L2-C: Zero-Team-Flash across all localized allies (`TeamFullFlashes == 0`)!
                        team_risk = False
                        for (ax, az) in ally_pts:
                            d_al = math.hypot(ax - pop_xz[0], az - pop_xz[1])
                            if d_al <= 7.0 or (d_al <= 25.5 and cls._has_3d_flash_los(shadow_map, (ax, az), pop_xz)):
                                team_risk = True
                                break
                        if team_risk:
                            continue
                        blinds_pocket = cls._grid_los_2d(shadow_map, pop_xz, pocket_xz) or cls._has_3d_flash_los(shadow_map, pop_xz, pocket_xz)
                        blinds_site = cls._has_3d_flash_los(shadow_map, pop_xz, site_c_xz)
                        d_pock = math.hypot(pop_xz[0] - pocket_xz[0], pop_xz[1] - pocket_xz[1])
                        if not blinds_pocket and not (blinds_site and d_pock <= 11.5) and d_pock > 5.0:
                            continue
                        wall_shield_bonus = 6.0 if not cls._has_3d_flash_los(shadow_map, self_xz, pop_xz) else 0.0
                        bounce_bonus = 6.5 if not overhand else (2.0 if bounced else 0.0)
                        sc_fd = (18.0 if blinds_pocket else 4.0) + wall_shield_bonus + bounce_bonus - d_pock - 0.02 * abs(wrap_deg(cyaw - syaw))
                        if best_fd is None or sc_fd > best_fd[0]:
                            best_fd = (sc_fd, u_slot, cyaw, pop_xz)
                if best_fd is None:
                    return SafeUtilityLineupPlan(False, "gate_l2bc_no_safe_flashdrive_arc", 0, intent_name, 0.0, 0.0, pocket_xz, 0, pocket_xz)
                _, u_slot, fd_yaw, pop_xz = best_fd
                fd_pitch = 4.0 if u_slot == 3 else 1.5
                return SafeUtilityLineupPlan(True, "ok", u_slot, intent_name, fd_yaw, fd_pitch, pop_xz, 0, pocket_xz)

            if intent_idx in (3, 5):  # C: FRAG/ment 4-Pulse Blast Grenade (`slot = 1`, `TeamFragDamage == 0`, `SelfFragDamage == 0`)
                if sc32.slot_c_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_fragment_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if sc.ally_alive > 1:
                    return SafeUtilityLineupPlan(False, "gate_l2c_allies_near_fragment_target", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if intent_idx == 3:
                    if planted_spot_hint_xz is not None:
                        tgt_xz = planted_spot_hint_xz
                    elif map_key == "lotus":
                        tgt_xz = (-1.10, 5.30) if site == "A" else ((-47.65, 19.00) if sx >= -45.5 else (-44.60, 18.60))
                    else:
                        tgt_xz = lm["postplant_molly_default"][site]
                else:
                    tgt_xz = lm["def_molly"][site]

                dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                dist = math.hypot(dx, dz)
                min_frag_d = (9.00 if planted_spot_hint_xz is not None else 4.55) if intent_idx == 3 else 8.80
                if not (min_frag_d <= dist <= 23.0):
                    return SafeUtilityLineupPlan(False, "gate_l2c_fragment_self_distance", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                if intent_idx == 5 or planted_spot_hint_xz is not None:
                    for near_d in (0.85, 1.70, 2.55, 3.40, 4.25):
                        if near_d < dist - 0.8:
                            iz_n, ix_n = shadow_map.world_to_grid(sx + (dx / dist) * near_d, sz + (dz / dist) * near_d)
                            if not (
                                0 <= iz_n < shadow_map.H
                                and 0 <= ix_n < shadow_map.W
                                and bool(shadow_map.walkable[iz_n, ix_n])
                                and not bool(shadow_map.jump_grid[iz_n, ix_n])
                                and float(shadow_map.clearance_m[iz_n, ix_n]) >= 0.68
                            ):
                                return SafeUtilityLineupPlan(False, "gate_l2c_fragment_near_crate_bounce_risk", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                else:
                    for near_d in (0.85, 1.65):
                        if near_d < dist - 1.0:
                            iz_n, ix_n = shadow_map.world_to_grid(sx + (dx / dist) * near_d, sz + (dz / dist) * near_d)
                            if not (
                                0 <= iz_n < shadow_map.H
                                and 0 <= ix_n < shadow_map.W
                                and (bool(shadow_map.walkable[iz_n, ix_n]) or bool(shadow_map.jump_grid[iz_n, ix_n]))
                            ):
                                return SafeUtilityLineupPlan(False, "gate_l2c_fragment_close_wall_rebound_risk", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                for (ax, az) in ally_pts:
                    if math.hypot(ax - tgt_xz[0], az - tgt_xz[1]) <= 10.50:
                        return SafeUtilityLineupPlan(False, "gate_l2c_ally_in_fragment_radius", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                y_tgt = shadow_map.query_elevation_m(tgt_xz[0], tgt_xz[1])
                if (y_tgt - y_self) > 1.35:
                    return SafeUtilityLineupPlan(False, "gate_l2b_fragment_upward_cliff", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                chk_d = max(2.2, dist - 1.2)
                far_chk = (sx + (dx / dist) * chk_d, sz + (dz / dist) * chk_d)
                if intent_idx == 5 or planted_spot_hint_xz is not None:
                    if not (cls._grid_los_2d(shadow_map, self_xz, far_chk) and cls._has_3d_flash_los(shadow_map, self_xz, tgt_xz)):
                        return SafeUtilityLineupPlan(False, "gate_l2b_fragment_corridor_blocked", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)
                else:
                    if not cls._grid_los_2d(shadow_map, self_xz, far_chk) and cls._opaque_wall_cells_3d(shadow_map, self_xz, far_chk) > 14:
                        return SafeUtilityLineupPlan(False, "gate_l2b_fragment_corridor_blocked", 0, intent_name, 0.0, 0.0, tgt_xz, 0, tgt_xz)

                aim_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz))))
                aim_pitch = cls._solve_3d_parabola_pitch(dist, y_tgt - y_self, launch_speed_mps=14.2, upward_boost_mps=1.35)
                return SafeUtilityLineupPlan(True, "ok", 1, intent_name, aim_yaw, aim_pitch, tgt_xz, 0, tgt_xz)

        # ==================================================================
        # AGENT 3: SAGE (`Barrier Orb` C=1, `Healing Orb` E=2/3, `Slow Orb` Q=4)
        # ==================================================================
        if ag == "sage":
            if intent_idx in (1, 4, 9):  # C: Solid 800HP/seg Jade Barrier Orb (`slot = 1`, `0` trapped allies!)
                if sc32.slot_c_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_barrier_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if intent_idx == 9:
                    # Wall-Defuse: scan 3D head-level sightlines (ignoring waist-high plant boxes that don't block enemy bullets!)
                    # while strongly preferring Sage's current threat-facing gaze `syaw` for instant 2-step deployment!
                    best_open = (-1.0, syaw)
                    for off_d in range(-60, 61, 10):
                        cy = float(wrap_deg(syaw + float(off_d)))
                        ry = math.radians(cy)
                        ux, uz = math.sin(ry), -math.cos(ry)
                        open_d = 0.0
                        for d_step in np.linspace(2.0, 18.0, 17):
                            cand_pt = (sx + ux * float(d_step), sz + uz * float(d_step))
                            iz, ix = shadow_map.world_to_grid(cand_pt[0], cand_pt[1])
                            if 0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W and (
                                bool(shadow_map.walkable[iz, ix]) or cls._has_3d_flash_los(shadow_map, self_xz, cand_pt)
                            ):
                                open_d = float(d_step)
                            elif float(d_step) >= 3.5:
                                break
                        sc_ray = open_d - 0.14 * abs(off_d)
                        if sc_ray > best_open[0]:
                            best_open = (sc_ray, cy)
                    ry_best = math.radians(best_open[1])
                    face_xz = (sx + math.sin(ry_best) * 8.0, sz - math.cos(ry_best) * 8.0)
                elif intent_idx == 1:
                    face_xz = lm["atk_smoke"][site]
                else:
                    face_xz = lm["watch_choke"][site]

                aim_yaw = float(wrap_deg(math.degrees(math.atan2(face_xz[0] - sx, -(face_xz[1] - sz)))))
                rad = math.radians(aim_yaw)
                wall_cx = sx + math.sin(rad) * 3.0
                wall_cz = sz - math.cos(rad) * 3.0
                # Gate L2-C: Ensure ZERO friendly teammates are within 5.4m of the 9.0m wide Jade Barrier footprint!
                for (ax, az) in ally_pts:
                    if math.hypot(ax - wall_cx, az - wall_cz) <= 5.40:
                        return SafeUtilityLineupPlan(False, "gate_l2c_ally_near_barrier_footprint", 0, intent_name, 0.0, 0.0, (wall_cx, wall_cz), 0, face_xz)
                if sc.ally_alive > 1 and len(ally_pts) == 0:
                    return SafeUtilityLineupPlan(False, "gate_l2c_unlocalized_ally_barrier_hold", 0, intent_name, 0.0, 0.0, (wall_cx, wall_cz), 0, face_xz)
                return SafeUtilityLineupPlan(True, "ok", 1, intent_name, aim_yaw, -4.0, (wall_cx, wall_cz), 0, face_xz)

            if intent_idx in (3, 5):  # Q: Slow Orb `4.5m` `50%` Crystal Slow Field (`slot = 4`, 0 team/self damage!)
                if sc32.slot_q_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_slow_orb_charge", 0, intent_name, 0.0, 0.0, site_c_xz, 0, site_c_xz)
                tgt_xz = lm["postplant_molly_default"][site] if intent_idx == 3 else lm["def_molly"][site]
                dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                dist = math.hypot(dx, dz)
                if 22.0 < dist <= 27.5:
                    tgt_xz = (sx + (dx / dist) * 20.5, sz + (dz / dist) * 20.5)
                    dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                    dist = math.hypot(dx, dz)
                if not (4.0 <= dist <= 23.5):
                    tgt_xz = lm["watch_choke"][site]
                    dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
                    dist = math.hypot(dx, dz)
                if not (3.8 <= dist <= 23.5):
                    return SafeUtilityLineupPlan(False, "gate_l2b_slow_orb_range", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                y_tgt = shadow_map.query_elevation_m(tgt_xz[0], tgt_xz[1])
                for near_d in (0.85, 1.65):
                    if near_d < dist - 1.0:
                        iz_n, ix_n = shadow_map.world_to_grid(sx + (dx / dist) * near_d, sz + (dz / dist) * near_d)
                        if not (
                            0 <= iz_n < shadow_map.H
                            and 0 <= ix_n < shadow_map.W
                            and (bool(shadow_map.walkable[iz_n, ix_n]) or bool(shadow_map.jump_grid[iz_n, ix_n]))
                        ):
                            return SafeUtilityLineupPlan(False, "gate_l2b_slow_orb_corridor_blocked", 0, intent_name, 0.0, 0.0, tgt_xz, 0, site_c_xz)
                aim_yaw = float(wrap_deg(math.degrees(math.atan2(dx, -dz))))
                aim_pitch = cls._solve_3d_parabola_pitch(dist, y_tgt - y_self, launch_speed_mps=14.5, upward_boost_mps=1.40)
                return SafeUtilityLineupPlan(True, "ok", 4, intent_name, aim_yaw, aim_pitch, tgt_xz, 0, lm["watch_choke"][site])

            if intent_idx == 7:  # E: Healing Orb (`slot = 3` Self-Heal | `slot = 2` Ally-Heal, strictly in Gate L2-A safe cover!)
                if sc32.slot_e_charges <= 0:
                    return SafeUtilityLineupPlan(False, "no_heal_orb_charge", 0, intent_name, 0.0, 0.0, self_xz, 0, site_c_xz)
                if enemy_prob >= 0.28 or vis_util.enemy_crimson_pixels >= 6:
                    return SafeUtilityLineupPlan(False, "gate_l2a_heal_keep_rifle_on_contact", 0, intent_name, 0.0, 0.0, self_xz, 0, site_c_xz)
                if sc32.self_hp_tier <= 1 or not sc32.ally_injured_hud or not ally_pts:
                    # Self-Heal (`slot = 3`): keep pre-aimed at choke (`syaw`) for immediate 0.25s rifle readiness!
                    return SafeUtilityLineupPlan(True, "ok", 3, intent_name, syaw, 0.0, self_xz, 0, lm["watch_choke"][site])
                near_ally = min(ally_pts, key=lambda p: math.hypot(p[0] - sx, p[1] - sz))
                if math.hypot(near_ally[0] - sx, near_ally[1] - sz) > 22.0:
                    return SafeUtilityLineupPlan(False, "gate_l2b_injured_ally_out_of_range", 0, intent_name, 0.0, 0.0, near_ally, 0, site_c_xz)
                # Keep crosshair pre-aimed on current threat angle (`syaw`) while casting Ally Heal (`slot = 2`) within 22m!
                return SafeUtilityLineupPlan(True, "ok", 2, intent_name, syaw, 0.0, near_ally, 0, lm["watch_choke"][site])

        return noop


# ==============================================================================
# 3. LAYER 3 · 4-AGENT UTILITY MICRO-COMBO CONTROLLER (`FourAgentUtilityComboController`)
# ==============================================================================

class FourAgentUtilityComboController:
    """Generalized 4-Agent Utility Lineup -> 1-Frame Release -> `0.30s` Fast Rifle Re-Equip & Anti-Self-Blind Micro-Controller.
    Supports:
      - Phoenix `Curveball (2/3)` `0.82s` (`19` step) `88 deg` gaze shield (`SelfFullFlashes == 0`)
      - KAY/O `FLASH/drive (3=RMB 1.0s, 4=LMB 1.25s)` `125 deg` gaze shield + proprioceptive `own_flash_air_cooldown`
        so KAY/O's own flash grenade NEVER false-triggers P0 enemy anti-flash reflex and NEVER self-blinds!
      - Instant `Wall-Defuse` (`intent_wall_defuse_shield`) fast 6-step release -> immediate Spike defuse handoff!
      - Instant safe-cover `Healing Orb` (`Sage E`) 4-step cast -> immediate rifle angle hold!
    """

    def __init__(self, valorant_sensitivity: float = 0.35):
        self.combo_mouse = ContinuousHIDMouseController(valorant_sensitivity=valorant_sensitivity)
        self.reset()

    def reset(self) -> None:
        self.stage: str = "idle"
        self.plan: SafeUtilityLineupPlan | None = None
        self.agent_key: str = "phoenix"
        self.stage_steps: int = 0
        self.own_flash_air_cooldown: int = 0
        self.combo_mouse.reset()

    @property
    def active(self) -> bool:
        return self.stage != "idle" and self.plan is not None

    def begin(self, plan: SafeUtilityLineupPlan, agent_key: str) -> None:
        self.plan = plan
        self.agent_key = agent_key
        self.stage = "combo_align"
        self.stage_steps = 0
        self.combo_mouse.reset()

    def abort_to_rifle(self) -> None:
        self.stage = "idle"
        self.plan = None
        self.stage_steps = 0

    def _is_flash_throw(self) -> bool:
        if self.plan is None:
            return False
        u = int(self.plan.utility_slot)
        return (self.agent_key == "phoenix" and u in (2, 3)) or (self.agent_key == "kayo" and u in (3, 4))

    def step(
        self,
        pose_info: dict[str, Any] | None,
        current_pitch_deg: float,
        inflight_look: tuple[float, float],
        mouse_ctrl: ContinuousHIDMouseController,
        stabilizer: HumanInputStabilizer,
        *,
        live_enemy_seen: bool,
        under_fire: bool = False,
    ) -> tuple[bool, tuple[int, ...], int, HIDMousePacket | None, str]:
        if self.own_flash_air_cooldown > 0:
            self.own_flash_air_cooldown -= 1

        if not self.active or self.plan is None:
            return False, UTILITY_MATCH_NOOP[:9], 0, None, "idle"

        pl = self.plan
        is_wall_defuse = (pl.intent_name == "intent_wall_defuse_shield")
        is_flash = self._is_flash_throw()
        flash_hold_end_guard = (24 if int(pl.utility_slot) == 3 else 35) if (self.agent_key == "kayo" and is_flash) else 19
        airborne_own_flash = (self.agent_key == "kayo" and self.stage == "combo_reequip_swing" and is_flash and self.stage_steps < flash_hold_end_guard)
        if (under_fire or (live_enemy_seen and self.stage == "combo_align")) and not is_wall_defuse and not airborne_own_flash:
            self.abort_to_rifle()
            return False, UTILITY_MATCH_NOOP[:9], 0, None, "aborted_enemy_peek"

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
            is_fast_sage_heal = (self.agent_key == "sage" and pl.utility_slot in (2, 3))
            y_tol = 8.0 if (is_wall_defuse or is_fast_sage_heal) else 3.2
            p_tol = 5.0 if (is_wall_defuse or is_fast_sage_heal) else 2.0
            max_st = 2 if (is_wall_defuse or is_fast_sage_heal) else 9
            if (abs(y_err) <= y_tol and abs(p_err) <= p_tol) or self.stage_steps >= max_st:
                self.stage = "combo_throw"
                self.stage_steps = 0
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), 0, pkt, f"combo_align_{self.agent_key}_{pl.intent_name}"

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
            if self._is_flash_throw():
                # Proprioceptive efference copy: suppress P0 enemy-flash detector while own flash orb is airborne!
                self.own_flash_air_cooldown = 28 if (self.agent_key == "kayo" and u_slot == 3) else (36 if self.agent_key == "kayo" else 20)
            self.stage = "combo_reequip_swing"
            self.stage_steps = 0
            return True, (0, 0, 0, yb, pb, 0, 0, 0, 0), u_slot, pkt, f"combo_throw_{self.agent_key}_slot{u_slot}"

        if self.stage == "combo_reequip_swing":
            is_flash = self._is_flash_throw()
            is_fast_sage_heal = (self.agent_key == "sage" and int(pl.utility_slot) in (2, 3))
            if self.agent_key == "kayo" and is_flash:
                # KAY/O RMB (`slot=3`) has fixed 1.18s (23.6-step) fuse; wall-bounced LMB (`slot=4`) has <=1.72s (34.4-step) fuse.
                flash_hold_end = 24 if int(pl.utility_slot) == 3 else 35
                away_deg = 118.0
            else:
                flash_hold_end = 19
                away_deg = 88.0 if int(pl.utility_slot) == 2 else -88.0

            min_hold_before_abort = (flash_hold_end - 1) if is_flash else (5 if is_wall_defuse else 0)
            if live_enemy_seen and not is_wall_defuse and self.stage_steps > min_hold_before_abort:
                self.abort_to_rifle()
                return False, UTILITY_MATCH_NOOP[:9], 0, None, "combo_handoff_combat"

            if self.stage_steps <= 4:
                pre_yaw = pl.lineup_yaw_deg
                target_pitch = pl.lineup_pitch_deg
            elif is_flash and self.stage_steps < flash_hold_end:
                if self.agent_key == "kayo":
                    if pose_info and pose_info.get("valid"):
                        px_f, pz_f = float(pose_info["x"]), float(pose_info["z"])
                        pop_yaw = math.degrees(math.atan2(pl.predicted_effect_xz[0] - px_f, -(pl.predicted_effect_xz[1] - pz_f)))
                    else:
                        pop_yaw = pl.lineup_yaw_deg
                    c1 = float(wrap_deg(pop_yaw + away_deg))
                    c2 = float(wrap_deg(pop_yaw - away_deg))
                    pre_yaw = c1 if abs(wrap_deg(c1 - eff_yaw)) <= abs(wrap_deg(c2 - eff_yaw)) else c2
                else:
                    pre_yaw = float(wrap_deg(pl.lineup_yaw_deg + away_deg))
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

            max_steps = (flash_hold_end + 6) if is_flash else (5 if (is_wall_defuse or is_fast_sage_heal) else 8)
            if self.stage_steps >= max_steps:
                self.abort_to_rifle()
            return True, (st_f, st_s, st_m, yb, pb, 0, 0, 0, 0), 0, pkt, f"combo_reequip_{self.agent_key}_{pl.intent_name}"

        self.abort_to_rifle()
        return False, UTILITY_MATCH_NOOP[:9], 0, None, "idle"


# ==============================================================================
# UNIFIED V32 POLICY, TRIPLE-ZERO ACTOR, CHECKPOINT IO & REALTIME CLIENT
# ==============================================================================

class HierarchicalAutonomousFourAgentMultimapPolicyV32(nn.Module):
    """ONE Single Unified Stage `v32` Policy (`navigation-tactical-4agent-multimap-v32`) playing
    `4` Role-Archetype Agents (`Phoenix`, `Omen`, `KAY/O`, `Sage`) × `4` 3D Maps (`Lotus`, `Ascent`, `Bind`, `Haven [A/B/C]`)."""

    schema = HIER_V32_SCHEMA

    def __init__(
        self,
        v31_policy: HierarchicalAutonomousMultimap3DPolicyV31,
        seed: int = 721223,
    ):
        super().__init__()
        self.seed = int(seed)
        self.v31 = v31_policy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.four_agent_hud_net = Autonomous4AgentHudNetV32()
            self.four_agent_commander_net = FourAgentMultimapCommanderNet(MACRO_V32_STATE_DIM)
        self.four_agent_hud_trained: bool = False

    @property
    def static_lib(self) -> PublicStaticMultimapLibraryV31:
        return self.v31.static_lib

    @property
    def v30(self) -> HierarchicalAutonomousUtilityMatchPolicyV30:
        return self.v31.v30

    @property
    def v29(self) -> HierarchicalAutonomousMatchPolicyV29:
        return self.v31.v29

    @property
    def v28(self) -> HierarchicalTacticalSmoothPPOPolicyV28:
        return self.v31.v28

    @property
    def nav_v23(self) -> HierarchicalNavigationPolicyV23:
        return self.v31.nav_v23

    @property
    def combat_net(self) -> VisualCombatControllerNet:
        return self.v31.combat_net

    @property
    def multimap_combat_net(self) -> VisualCombatControllerNet:
        return self.v31.multimap_combat_net

    @property
    def round_net(self) -> RoundVisualSpikeAndHudNet:
        return self.v31.round_net

    @property
    def duel_ac(self) -> TacticalDuelActorCriticNetV28:
        return self.v31.duel_ac

    @property
    def map_recognition_net(self) -> AutonomousMapRecognitionNet:
        return self.v31.map_recognition_net

    @property
    def universal_subgoal_net(self) -> UniversalMapConditionedSubgoalNet:
        return self.v31.universal_subgoal_net

    def decode_four_agent_screen_and_3d_utility(
        self,
        rgb_u8: np.ndarray,
        device: str | torch.device,
        *,
        self_flash_air_cooldown: int = 0,
        cached_hud32: DecodedFourAgentScreenStateV32 | None = None,
    ) -> tuple[DecodedFourAgentScreenStateV32, VisualFieldUtilityState]:
        sc30, vis_u = self.v30.decode_screen_and_3d_utility(
            rgb_u8,
            device,
            self_flash_air_cooldown=self_flash_air_cooldown,
        )
        if cached_hud32 is not None and sc30.phase in ("round_active", "post_plant"):
            synced_sc30 = replace(
                sc30,
                smoke_charges=int(cached_hud32.slot_c_charges),
                molly_charges=int(cached_hud32.slot_q_charges),
                flash_charges=int(cached_hud32.slot_e_charges),
            )
            return replace(cached_hud32, base_sc30=synced_sc30), vis_u

        ag_prior, hp_prior, pips_cqe, ally_inj_px, kayo_supp_px = Autonomous4AgentHudNetV32.chromatic_emblem_prior_np(rgb_u8)

        with torch.no_grad():
            rgb_t = torch.from_numpy(np.array(rgb_u8, copy=True)).to(device).permute(2, 0, 1)[None]
            fast_h32 = getattr(self, "_fast_four_agent_hud_step", None)
            if fast_h32 is not None:
                pack19 = fast_h32(rgb_t).cpu().numpy()
            else:
                out = self.four_agent_hud_net(rgb_t)
                pack19 = torch.cat([
                    F.softmax(out["agent_id_logits"][0].float(), dim=-1),
                    F.softmax(out["self_hp_tier_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_c_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_q_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_e_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["ally_injured_logit"][0:1].float()),
                    torch.sigmoid(out["kayo_supp_logit"][0:1].float()),
                ], dim=0).cpu().numpy()
        ag_net = pack19[0:4]
        hp_net = pack19[4:8]
        c_net = pack19[8:11]
        q_net = pack19[11:14]
        e_net = pack19[14:17]
        inj_net = float(pack19[17])
        sup_net = float(pack19[18])

        if getattr(self, "four_agent_hud_trained", False):
            ag_probs = 0.75 * ag_net + 0.25 * ag_prior
            hp_probs = 0.75 * hp_net + 0.25 * hp_prior
            slot_c = int(np.argmax(c_net))
            slot_q = int(np.argmax(q_net))
            slot_e = int(np.argmax(e_net))
            ally_inj_p = 0.75 * inj_net + 0.25 * (1.0 if ally_inj_px else 0.0)
            kayo_sup_p = 0.75 * sup_net + 0.25 * (1.0 if kayo_supp_px else 0.0)
        else:
            ag_probs = ag_prior
            hp_probs = hp_prior
            slot_c, slot_q, slot_e = pips_cqe
            ally_inj_p = 1.0 if ally_inj_px else 0.0
            kayo_sup_p = 1.0 if kayo_supp_px else 0.0

        ag_probs = (ag_probs / np.maximum(ag_probs.sum(), 1e-6)).astype(np.float32)
        hp_probs = (hp_probs / np.maximum(hp_probs.sum(), 1e-6)).astype(np.float32)
        ag_id = int(np.argmax(ag_probs))
        ag_key = AGENT_NAMES_V32[ag_id]
        hp_tier = int(np.argmax(hp_probs))

        # Keep base_sc30 charges synchronized with generalized 0..2 C/Q/E pips
        synced_sc30 = replace(
            sc30,
            smoke_charges=int(slot_c),
            molly_charges=int(slot_q),
            flash_charges=int(slot_e),
        )
        sc32 = DecodedFourAgentScreenStateV32(
            base_sc30=synced_sc30,
            agent_key=ag_key,
            agent_id=ag_id,
            agent_probs4=ag_probs,
            self_hp_tier=hp_tier,
            self_hp_tier_probs4=hp_probs,
            slot_c_charges=int(slot_c),
            slot_q_charges=int(slot_q),
            slot_e_charges=int(slot_e),
            ally_injured_hud=bool(ally_inj_p >= 0.50),
            ally_injured_prob=round(float(ally_inj_p), 4),
            kayo_suppressed_hud=bool(kayo_sup_p >= 0.50),
            kayo_suppressed_prob=round(float(kayo_sup_p), 4),
        )
        return sc32, vis_u

    def optimize_for_realtime_inference(self, device: str = "cuda") -> None:
        self.to(device).eval()
        self.requires_grad_(False)
        self.v31.optimize_for_realtime_inference(device)

        class _Hud32FastWrap(nn.Module):
            def __init__(self, net: Autonomous4AgentHudNetV32):
                super().__init__()
                self.net = net

            def forward(self, rgb_u8: torch.Tensor) -> torch.Tensor:
                out = self.net(rgb_u8)
                return torch.cat([
                    F.softmax(out["agent_id_logits"][0].float(), dim=-1),
                    F.softmax(out["self_hp_tier_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_c_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_q_logits"][0].float(), dim=-1),
                    F.softmax(out["slot_e_logits"][0].float(), dim=-1),
                    torch.sigmoid(out["ally_injured_logit"][0:1].float()),
                    torch.sigmoid(out["kayo_supp_logit"][0:1].float()),
                ], dim=0)

        with torch.no_grad():
            drgb = torch.randint(0, 255, (1, 3, 150, 280), dtype=torch.uint8, device=device)
            dm88 = torch.zeros((1, MACRO_V32_STATE_DIM), dtype=torch.float32, device=device)
            try:
                tr_h32 = torch.jit.trace(_Hud32FastWrap(self.four_agent_hud_net).eval(), (drgb,), check_trace=False)
                object.__setattr__(self, "_fast_four_agent_hud_step", tr_h32)
                _ = tr_h32(drgb)
            except Exception:
                object.__setattr__(self, "_fast_four_agent_hud_step", None)
                self.four_agent_hud_net(drgb)
            self.four_agent_commander_net(dm88)
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()


class HierarchicalAutonomousFourAgentMultimapActorV32:
    """Triple-Zero (`0` external `agent_id`, `0` external `map_id`, `0` external `RoundTaskIntent`)
    Unified 4-Agent × 4-Map 3D Autonomous Match Actor (`Stage v32`)."""

    ROLE_MAP = {"attacker": 0, "defender_hold": 1, "defender_retake": 2}

    def __init__(
        self,
        multimap_localizer,
        model: HierarchicalAutonomousFourAgentMultimapPolicyV32,
        device: str = "cpu",
        *,
        enable_shadow_pie: bool = True,
        valorant_sensitivity: float = 0.35,
        lotus_shadow_static_data: dict | None = None,
    ):
        self.model = model
        self.device = device
        self.enable_shadow_pie = bool(enable_shadow_pie)
        self.valorant_sensitivity = float(valorant_sensitivity)

        self.proprio = ProprioCombatTrackerV28()
        self.pose_filter = (
            multimap_localizer
            if isinstance(multimap_localizer, MultiMapKinematicPoseFilter)
            else MultiMapKinematicPoseFilter(multimap_localizer, proprio=self.proprio)
        )
        self.shadow_maps: dict[str, PublicShadowMapClearer3D] = {
            mkey: PublicShadowMapClearer3D(
                mkey,
                model.static_lib,
                lotus_fine_data=(lotus_shadow_static_data if mkey == "lotus" else None),
            )
            for mkey in MAP_NAMES_V31
        }
        self._static_6ch_t: dict[str, torch.Tensor] = {
            mkey: torch.from_numpy(model.static_lib.static_6ch[mkey]).to(device)[None]
            for mkey in MAP_NAMES_V31
        }
        self._bounds_4_t: dict[str, torch.Tensor] = {
            mkey: torch.tensor([model.static_lib.bounds[mkey]], dtype=torch.float32, device=device)
            for mkey in MAP_NAMES_V31
        }

        self.team_tracker = PublicMinimapTeamTrackerV31()
        self.layer1_brain = Layer1FourAgentMultimapMacroBrain()
        self.layer2_planner = Layer2FourAgent3DSpatialSafetyPlanner()
        self.layer3_combo = FourAgentUtilityComboController(valorant_sensitivity=valorant_sensitivity)
        self.layer3_reflex = VisualAntiFlashReflexController(deg_per_count=0.07 * float(valorant_sensitivity))
        self.layer3_jump = JumpLedgeSillMicroCoordinator()
        self.layer3_door = RevolvingDoorPassThroughCoordinator()

        self.mouse = ContinuousHIDMouseController(valorant_sensitivity=valorant_sensitivity)
        self.stabilizer = HumanInputStabilizer()
        self.vitality = PublicVisualVitalityTracker()
        self.order = ObservationOrder()

        self._episode_id: str | None = None
        self._recognized_map_key: str = "lotus"
        self._recognized_agent_key: str = "phoenix"
        self.visual_round_index: int = 0
        self._latched_side: str | None = None
        self._side_flip_streak: int = 0
        self._just_swapped_sides: bool = False
        self._was_live_or_settled: bool = False
        self._was_settled: bool = False
        self._buy_step_streak: int = 0
        self._last_nonblind_phase: str = "buy_phase"
        self._buy_vote_buf32: deque = deque(maxlen=5)
        self._buy_cooldown32: int = 0
        self._round_step_idx: int = 0

        self.last_decoded_hud32: DecodedFourAgentScreenStateV32 | None = None
        self.last_vis_utility: VisualFieldUtilityState | None = None
        self.last_macro32_step: tuple | None = None

        self._reset_round_chassis("attacker")

    def _reset_round_chassis(self, new_side: str) -> None:
        self._just_swapped_sides = (self._latched_side is not None and new_side != self._latched_side)
        self.visual_round_index += 1
        self._latched_side = new_side
        self._side_flip_streak = 0
        self._was_live_or_settled = False
        self._was_settled = False
        self._buy_vote_buf32.clear()
        self._buy_cooldown32 = 0
        self._round_step_idx = 0

        self.team_tracker.reset_round()
        self.layer1_brain.reset_round()
        self.layer3_combo.reset()
        self.layer3_reflex.reset()
        self.layer3_jump.reset()
        self.layer3_door.reset()
        self.proprio.reset()
        self.pose_filter.reset()
        for sm in self.shadow_maps.values():
            sm.reset()
        self.mouse.reset()
        self.stabilizer.reset()
        self.vitality.reset()

        self.nav_memory: Any = None
        self._cached_subgoal: tuple | None = None
        self._cached_pie_info: dict | None = None
        self._cached_raw_nav_act: list[int] = [1, 0, 0, 4, 4, 0, 0, 0]
        self._pose_hist: list[np.ndarray] = []
        self._move_streak: int = 0
        self._posture: int = POSTURE_CRUISE
        self._short_hold_yaw: float | None = None
        self._goal_xz: tuple[float, float] = (0.0, 0.0)
        self._goal_rev: int = 1
        self._look_spec: LookSpec = LookSpec()

        self.combat_h: torch.Tensor | None = None
        self.prev_rgb_u8: np.ndarray | None = None
        self._cached_combat_out: tuple | None = None
        self._cached_round_out: tuple | None = None
        self.in_combat: bool = False
        self.detect_streak: int = 0
        self.clear_streak: int = 0
        self.combat_steps: int = 0
        self.combat_shots_this_engage: int = 0
        self.combat_cooldown: int = 0
        self.emergency_scan_steps: int = 0
        self._emergency_scan_sign: float = 1.0
        self.evade_strafe_dir: int = 1
        self.evade_dir_steps: int = 0

        self.phase: str = "approach"
        self.spike_planted_latched: bool = False
        self.reached_anchor_once: bool = False
        self.post_plant_steps: int = 0
        self.search_ring_idx: int = 0
        self.search_steps_on_wp: int = 0
        self.hold_scan_step: int = 0
        self.own_planted_pose_xz: tuple[float, float] | None = None
        self.last_own_defuse_pose_xz: tuple[float, float] | None = None
        self.reacquire_defuse_steps: int = 0
        self.plant_zone_nudge_steps: int = 0
        self.has_ally_this_round: bool = False
        self._last_molly_throw_step: int = -999
        self._last_flash_throw_step: int = -999
        self._last_teleport_throw_step: int = -999
        self._last_molly_target_xz: tuple[float, float] | None = None
        self._semi_auto_cooldown: int = 0
        self._smg_burst_streak: int = 0
        self._smg_pause_steps: int = 0
        self._cur_pose_dict: dict[str, Any] | None = None
        self._last_pose_est: Any = None
        self._cached_clean_mm: np.ndarray | None = None
        self._cached_team_info: dict[str, Any] | None = None
        self._cur_allies_world: list = []
        self._prev_intent_sig: tuple | None = None
        self._sage_post_combat_heal_lock_steps: int = 0
        self._prev_self_hp_tier: int | None = None
        self._last_submitted_act11: tuple[int, ...] = UTILITY_MATCH_NOOP
        self._last_submitted_look_deg: tuple[float, float] = (0.0, 0.0)

    def _set_goal_and_look(self, gx: float, gz: float, look_spec: LookSpec) -> bool:
        changed = False
        if math.hypot(self._goal_xz[0] - gx, self._goal_xz[1] - gz) > 0.35:
            self._goal_xz = (float(gx), float(gz))
            self._goal_rev += 1
            self._cached_subgoal = None
            self._short_hold_yaw = None
            changed = True
        if (
            self._look_spec.mode != look_spec.mode
            or self._look_spec.look_at_xz != look_spec.look_at_xz
            or self._look_spec.target_yaw_deg != look_spec.target_yaw_deg
        ):
            self._look_spec = look_spec.validate()
            self._short_hold_yaw = None
        return changed

    def _query_universal_subgoals(
        self,
        map_key: str,
        px: float,
        pz: float,
        gx: float,
        gz: float,
        cache_tol_m: float = 0.24,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        has_prev = False
        if self._cached_subgoal is not None:
            om, ox, oz, orev, qs, qn, qm, cp, jp = self._cached_subgoal
            if om == map_key and orev == self._goal_rev:
                if math.hypot(px - ox, pz - oz) < cache_tol_m:
                    return qs, qn, qm, cp, jp
                has_prev = True
        with torch.no_grad():
            s6_t = self._static_6ch_t[map_key]
            b4_t = self._bounds_4_t[map_key]
            if has_prev:
                buf_np = np.array([[px, pz], [gx, gz], qs, qn, qm], dtype=np.float32)
                bt = torch.from_numpy(buf_np).to(self.device)
                p_t, g_t, prev_pk = bt[0:1], bt[1:2], bt[2:5].unsqueeze(0)
            else:
                buf_np = np.array([[px, pz], [gx, gz]], dtype=np.float32)
                bt = torch.from_numpy(buf_np).to(self.device)
                p_t, g_t, prev_pk = bt[0:1], bt[1:2], None
            qs_t, qn_t, qm_t, cp_t, jp_t, _, _ = self.model.universal_subgoal_net(
                s6_t, p_t, g_t, b4_t, use_local_peak=True, return_aux=True, prev_peaks_xz=prev_pk
            )
            arr = torch.cat([qs_t, qn_t, qm_t], dim=0).cpu().numpy()
            qs, qn, qm = arr[0], arr[1], arr[2]
            cp = float(cp_t[0].cpu().item())
            jp = float(jp_t[0].cpu().item())
        self._cached_subgoal = (map_key, px, pz, self._goal_rev, qs, qn, qm, cp, jp)
        return qs, qn, qm, cp, jp

    def _veto_false_friendly_combat_lock(self, rgb_u8: np.ndarray, aim_y_deg: float, aim_p_deg: float, ally_alive: int) -> bool:
        return HierarchicalAutonomousMultimap3DActorV31._veto_false_friendly_combat_lock(self, rgb_u8, aim_y_deg, aim_p_deg, ally_alive)

    def _build_macro_v32_state_vec(
        self,
        map_key: str,
        map_probs4: np.ndarray,
        sc32: DecodedFourAgentScreenStateV32,
        vis_u: VisualFieldUtilityState,
        pose_xz: tuple[float, float] | None,
        team_info: dict[str, Any],
        shadow_map: PublicShadowMapClearer3D,
    ) -> np.ndarray:
        sc30 = sc32.base_sc30
        cal = MAP_ART_CALIBRATION_V31[map_key]
        x0, x1, z0, z1 = cal.bounds_160
        site_c_valid = 1.0 if ("C" in cal.sites) else 0.0
        if pose_xz is not None:
            nx = float(np.clip((pose_xz[0] - 0.5 * (x0 + x1)) / max(10.0, 0.5 * (x1 - x0)), -1.5, 1.5))
            nz = float(np.clip((pose_xz[1] - 0.5 * (z0 + z1)) / max(10.0, 0.5 * (z1 - z0)), -1.5, 1.5))
            ny = float(np.clip((shadow_map.query_elevation_m(pose_xz[0], pose_xz[1]) - self.model.static_lib.med_y[map_key]) / 5.0, -1.5, 1.5))
        else:
            nx = nz = ny = 0.0

        v31_72 = np.concatenate([
            sc30.probs_vec47,
            np.array([
                *map_probs4.astype(np.float32).tolist(),                                                       # [47..50]
                site_c_valid,                                                                                  # [51]
                nx, ny, nz,                                                                                    # [52..54]
                min(float(team_info.get("allies_count_A", 0)) / 4.0, 1.0),                                     # [55]
                min(float(team_info.get("allies_count_B", 0)) / 4.0, 1.0),                                     # [56]
                min(float(team_info.get("allies_count_C", 0)) / 4.0, 1.0) * site_c_valid,                      # [57]
                1.0 if (team_info.get("ally_combat_A") or team_info.get("ally_death_A")) else 0.0,             # [58]
                1.0 if (team_info.get("ally_combat_B") or team_info.get("ally_death_B")) else 0.0,             # [59]
                (1.0 if (team_info.get("ally_combat_C") or team_info.get("ally_death_C")) else 0.0) * site_c_valid,  # [60]
                1.0 if (team_info.get("dropped_spike_xz") is not None or sc30.spike_status == "friendly_spike_dropped") else 0.0,  # [61]
                min(float(self._round_step_idx) / 800.0, 1.5),                                                 # [62]
                1.0 if self.reached_anchor_once else 0.0,                                                      # [63]
                1.0 if self.spike_planted_latched else 0.0,                                                    # [64]
                1.0 if vis_u.incoming_enemy_flash else 0.0,                                                    # [65]
                float(np.clip(vis_u.flash_yaw_offset_deg / 55.0, -1.0, 1.0)),                                  # [66]
                float(vis_u.smoke_ahead_prob),                                                                 # [67]
                float(vis_u.molly_ahead_prob),                                                                 # [68]
                1.0 if self.layer1_brain.slot_c_used_this_round > 0 else 0.0,                                  # [69]
                1.0 if self.layer1_brain.slot_q_used_this_round > 0 else 0.0,                                  # [70]
                float(min(2, self.layer1_brain.slot_e_used_this_round)) * 0.5,                                 # [71]
            ], dtype=np.float32),
        ], axis=0)

        ext16 = np.array([
            *sc32.agent_probs4.astype(np.float32).tolist(),           # [72..75] (4: phoenix | omen | kayo | sage)
            *sc32.self_hp_tier_probs4.astype(np.float32).tolist(),    # [76..79] (4: critical | low | mid | full)
            float(sc32.slot_c_charges) * 0.5,                         # [80]
            float(sc32.slot_q_charges) * 0.5,                         # [81]
            float(sc32.slot_e_charges) * 0.5,                         # [82]
            float(sc32.ally_injured_prob),                            # [83]
            float(sc32.kayo_suppressed_prob),                         # [84]
            1.0 if self.layer1_brain.healed_this_round else 0.0,      # [85]
            1.0 if self.layer1_brain.suppressed_or_teleported_this_round else 0.0,  # [86]
            1.0 if self.layer3_combo.active else 0.0,                 # [87]
        ], dtype=np.float32)
        return np.concatenate([v31_72, ext16], axis=0)

    def decide(
        self,
        obs11: PublicUtilityMatchObservation,
        *,
        stochastic: bool = False,
        executed_look_deg: tuple[float, float] | None = None,
        inflight_look_override: tuple[float, float] | None = None,
        inflight_act11_override: tuple[int, ...] | None = None,
    ) -> tuple[tuple[int, ...], dict[str, Any]]:
        is_new_ep = (obs11.episode_id != self._episode_id)
        if is_new_ep:
            self._episode_id = obs11.episode_id
            self.visual_round_index = 0
            self._latched_side = None
            self._last_nonblind_phase = "buy_phase"
            self._buy_step_streak = 0
            self.order = ObservationOrder()

        # ------------------------------------------------------------------
        # 0. BASE 0: Pure-Screen 4-Agent + Self-HP + 14-Head HUD + 3D Utility + 4-Map Recognition & GPU NCC Pose
        # ------------------------------------------------------------------
        use_rt_hud_cache = (
            not is_new_ep
            and (obs11.frame_id >= 1_000_000)
            and (self._round_step_idx % 2 == 1)
            and (self.last_decoded_hud32 is not None)
            and (not self.layer3_combo.active)
            and (self._round_step_idx - self.layer1_brain.last_utility_step > 4)
        )
        sc32, vis_u = self.model.decode_four_agent_screen_and_3d_utility(
            obs11.rgb,
            self.device,
            self_flash_air_cooldown=self.layer3_combo.own_flash_air_cooldown,
            cached_hud32=(self.last_decoded_hud32 if use_rt_hud_cache else None),
        )
        sc30 = sc32.base_sc30
        if vis_u.screen_blind_whiteout and self._last_nonblind_phase in ("round_active", "post_plant"):
            sc30 = replace(sc30, phase=self._last_nonblind_phase)
            sc32 = replace(sc32, base_sc30=sc30)
        else:
            self._last_nonblind_phase = sc30.phase

        self._recognized_agent_key = sc32.agent_key
        self.last_decoded_hud32 = sc32
        self.last_vis_utility = vis_u
        self.last_macro32_step = None

        if is_new_ep:
            self._reset_round_chassis(sc30.side)
        else:
            if sc30.side != self._latched_side:
                self._side_flip_streak += 1
            else:
                self._side_flip_streak = 0
            if sc30.phase == "buy_phase":
                self._buy_step_streak += 1
            else:
                if sc30.phase in ("round_active", "post_plant", "settlement"):
                    if self._buy_step_streak > 0:
                        self._just_swapped_sides = False
                    self._was_live_or_settled = True
                    if sc30.phase == "settlement":
                        self._was_settled = True
                self._buy_step_streak = 0
            if (self._was_settled and self._buy_step_streak >= 1) or (self._was_live_or_settled and self._buy_step_streak >= 2) or self._side_flip_streak >= 3:
                self._reset_round_chassis(sc30.side)

        self._round_step_idx += 1

        prev11 = obs11.previous_action if obs11.previous_action is not None else UTILITY_MATCH_NOOP
        prev8 = prev11[:8]
        prev_interact = float(prev11[8])
        n_sub = max(3, int(round(obs11.dt / 0.05)) * 3)
        exec8 = tuple(tk[:8] for tk in obs11.execution_actions[-n_sub:]) if len(obs11.execution_actions) >= 3 else ()
        if self._round_step_idx > 1 and self.prev_rgb_u8 is not None:
            eff8 = (0, 0, prev8[2], prev8[3], prev8[4], 0, 0, 0) if prev_interact > 0.5 else prev8
            self.proprio.step_continuous_action(
                eff8,
                dt=obs11.dt,
                sub_ticks=(exec8 if prev_interact < 0.5 else ()),
                executed_look_deg=executed_look_deg,
            )

        is_rt_fast = (obs11.frame_id >= 1_000_000)
        if 9 <= (self._round_step_idx - self._last_teleport_throw_step) <= 13:
            self.pose_filter.reset()
            self._last_pose_est = None
        obs11_safe = obs11 if (0.0 < obs11.dt <= 0.5) else replace(obs11, dt=float(np.clip(obs11.dt if math.isfinite(obs11.dt) else 0.05, 0.005, 0.495)))
        stationary_spike_pose_reuse = (
            is_rt_fast
            and self._round_step_idx > 3
            and prev_interact > 0.5
            and self.phase in ("planting", "defusing")
            and self._last_pose_est is not None
            and getattr(self._last_pose_est, "valid", False)
            and self._cached_clean_mm is not None
            and (self._round_step_idx % 4 != 0)
        )
        solo_odd_pose_reuse = (
            is_rt_fast
            and self._round_step_idx > 3
            and (self._round_step_idx % 2 == 1)
            and (self._round_step_idx - self._last_teleport_throw_step) > 18
            and sc30.ally_alive <= 1
            and sc30.spike_status != "friendly_spike_dropped"
            and not self.layer3_door.active
            and not self.layer3_combo.active
            and self._last_pose_est is not None
            and getattr(self._last_pose_est, "valid", False)
            and self._cached_clean_mm is not None
        )
        if stationary_spike_pose_reuse or solo_odd_pose_reuse:
            clean_mm = self._cached_clean_mm
            obs9_clean = obs11_safe.to_9d_round_obs(clean_minimap=clean_mm)
            obs8_clean = obs9_clean.to_8d_public_obs()
            self.order.accept(obs8_clean)
            dy_exec = float(executed_look_deg[0]) if executed_look_deg is not None else 0.0
            vx_b, vz_b = (0.0, 0.0) if prev_interact > 0.5 else (float(self.proprio.vel_body[0]), float(self.proprio.vel_body[1]))
            new_yaw = float(wrap_deg(float(self._last_pose_est.yaw) + dy_exec))
            rad_y = math.radians(new_yaw)
            # Body velocity -> world displacement over 0.05s (`fwd = (sin, -cos)`, `right = (cos, sin)`)
            dx_w = (math.sin(rad_y) * vz_b + math.cos(rad_y) * vx_b) * float(obs11_safe.dt)
            dz_w = (-math.cos(rad_y) * vz_b + math.sin(rad_y) * vx_b) * float(obs11_safe.dt)
            pose = replace(
                self._last_pose_est,
                x=float(self._last_pose_est.x) + dx_w,
                z=float(self._last_pose_est.z) + dz_w,
                yaw=new_yaw,
            )
            self._last_pose_est = pose
            mkey = self._recognized_map_key if self._recognized_map_key in MAP_NAMES_V31 else "lotus"
            map_probs4 = getattr(self.pose_filter.loc, "active_map_probs", np.eye(4, dtype=np.float32)[MAP_NAMES_V31.index(mkey)])
            shadow_map = self.shadow_maps[mkey]
            pose_dict = asdict(pose)
            pose_dict["y_pub_m"] = round(shadow_map.query_elevation_m(pose.x, pose.z), 3)
            self._cur_pose_dict = pose_dict
            pose_xz = (float(pose.x), float(pose.z))
            team_info = self._cached_team_info or {
                "allies_world": [], "guard_allies_world": [], "allies_span_world": [],
                "allies_count_A": 0, "allies_count_B": 0, "allies_count_C": 0,
                "ally_combat_A": False, "ally_combat_B": False, "ally_combat_C": False,
                "ally_death_A": False, "ally_death_B": False, "ally_death_C": False,
                "dropped_spike_xz": None, "dropped_spike_clamped": False, "dropped_spike_site": None,
            }
        else:
            clean_mm, raw_mm_det = self.team_tracker.extract_and_inpaint_minimap(obs11.minimap)
            self._cached_clean_mm = clean_mm
            obs9_clean = obs11_safe.to_9d_round_obs(clean_minimap=clean_mm)
            obs8_clean = obs9_clean.to_8d_public_obs()
            self.order.accept(obs8_clean)

            pose, loc_meta = self.pose_filter.locate(
                obs8_clean,
                rgb_for_map_rec=obs11.rgb,
                map_rec_net=self.model.map_recognition_net,
            )
            self._last_pose_est = pose
            mkey = str(loc_meta.get("recognized_map", self.pose_filter.active_map_key))
            if mkey not in MAP_NAMES_V31:
                mkey = "lotus"
            self._recognized_map_key = mkey
            map_probs4 = getattr(self.pose_filter.loc, "active_map_probs", np.eye(4, dtype=np.float32)[MAP_NAMES_V31.index(mkey)])
            shadow_map = self.shadow_maps[mkey]

            pose_dict = asdict(pose)
            if pose.valid:
                pose_dict["y_pub_m"] = round(shadow_map.query_elevation_m(pose.x, pose.z), 3)
                self._cur_pose_dict = pose_dict
                pose_xz = (float(pose.x), float(pose.z))
                team_info = self.team_tracker.update_world_situational_awareness(
                    pose.x,
                    pose.z,
                    raw_mm_det,
                    map_key=mkey,
                    shadow_map=shadow_map,
                    is_attacker=(sc30.side == "attacker"),
                    spike_status=sc30.spike_status,
                    ally_alive_hud=sc30.ally_alive,
                )
                self._cur_allies_world = list(team_info["guard_allies_world"])
                self._cached_team_info = team_info
            elif self._cur_pose_dict is not None:
                pose_xz = (float(self._cur_pose_dict["x"]), float(self._cur_pose_dict["z"]))
                team_info = {
                    "allies_world": self._cur_allies_world,
                    "guard_allies_world": self._cur_allies_world,
                    "allies_span_world": [],
                    "allies_count_A": self.team_tracker.allies_count_by_site["A"],
                    "allies_count_B": self.team_tracker.allies_count_by_site["B"],
                    "allies_count_C": self.team_tracker.allies_count_by_site["C"],
                    "ally_combat_A": self.team_tracker.latched_combat_by_site["A"],
                    "ally_combat_B": self.team_tracker.latched_combat_by_site["B"],
                    "ally_combat_C": self.team_tracker.latched_combat_by_site["C"],
                    "ally_death_A": self.team_tracker.latched_death_by_site["A"],
                    "ally_death_B": self.team_tracker.latched_death_by_site["B"],
                    "ally_death_C": self.team_tracker.latched_death_by_site["C"],
                    "dropped_spike_xz": self.team_tracker.last_dropped_spike_xz,
                    "dropped_spike_clamped": self.team_tracker.last_dropped_spike_clamped,
                    "dropped_spike_site": self.team_tracker.last_dropped_spike_site,
                }
                self._cached_team_info = team_info
            else:
                pose_xz = None
                team_info = {
                    "allies_world": [], "guard_allies_world": [], "allies_span_world": [],
                    "allies_count_A": 0, "allies_count_B": 0, "allies_count_C": 0,
                    "ally_combat_A": False, "ally_combat_B": False, "ally_combat_C": False,
                    "ally_death_A": False, "ally_death_B": False, "ally_death_C": False,
                    "dropped_spike_xz": None, "dropped_spike_clamped": False, "dropped_spike_site": None,
                }
                self._cached_team_info = team_info

        def _base_meta() -> dict[str, Any]:
            return {
                "controller": "three-layer-autonomous-4agent-multimap-v32",
                "recognized_map": mkey,
                "recognized_agent": sc32.agent_key,
                "self_hp_tier": sc32.self_hp_tier,
                "slot_c_charges": sc32.slot_c_charges,
                "slot_q_charges": sc32.slot_q_charges,
                "slot_e_charges": sc32.slot_e_charges,
                "kayo_suppressed_hud": sc32.kayo_suppressed_hud,
                "ally_injured_hud": sc32.ally_injured_hud,
                "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                "visual_round": self.visual_round_index,
                "visual_side": sc30.side,
                "visual_phase": sc30.phase,
                "visual_weapon": sc30.weapon,
                "visual_shield": sc30.shield,
            }

        if sc30.phase == "settlement":
            act11 = UTILITY_MATCH_NOOP
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (0.0, 0.0)
            return act11, {
                **_base_meta(),
                "pose": pose_dict,
                "look_deg": (0.0, 0.0),
                "hid_mouse": (0, 0),
                "reflex_dodge_active": False,
                "layer1_macro_tag": "settlement_hold",
                "layer1_utility_intent": "intent_none",
                "layer2_veto_reason": "settlement",
                "layer3_mode": "settlement_hold",
                "utility_cmd": 0,
                "buy_cmd": 0,
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 1A. LAYER 1: 4-Agent Weapon-First Economy + Role-Specific Utility Shop
        # ------------------------------------------------------------------
        if sc30.phase == "buy_phase":
            if self._buy_cooldown32 > 0:
                buy_cmd32 = 0
                self._buy_cooldown32 -= 1
            else:
                self._buy_vote_buf32.append((
                    sc32.agent_key, sc30.weapon, sc30.shield, sc30.credits_bracket, sc30.is_force_round,
                    sc32.slot_c_charges, sc32.slot_q_charges, sc32.slot_e_charges,
                ))
                if len(self._buy_vote_buf32) >= 3:
                    voted_c = int(Counter(v[3] for v in self._buy_vote_buf32).most_common(1)[0][0])
                    voted_ag = str(Counter(v[0] for v in self._buy_vote_buf32).most_common(1)[0][0])
                    voted_sc30 = replace(
                        sc30,
                        weapon=Counter(v[1] for v in self._buy_vote_buf32).most_common(1)[0][0],
                        shield=Counter(v[2] for v in self._buy_vote_buf32).most_common(1)[0][0],
                        credits_bracket=voted_c,
                        min_credits_est=int(CREDITS_BRACKET_MINS[voted_c]),
                        is_force_round=bool(Counter(v[4] for v in self._buy_vote_buf32).most_common(1)[0][0]),
                    )
                    voted_sc32 = replace(
                        sc32,
                        base_sc30=voted_sc30,
                        agent_key=voted_ag,
                        slot_c_charges=int(Counter(v[5] for v in self._buy_vote_buf32).most_common(1)[0][0]),
                        slot_q_charges=int(Counter(v[6] for v in self._buy_vote_buf32).most_common(1)[0][0]),
                        slot_e_charges=int(Counter(v[7] for v in self._buy_vote_buf32).most_common(1)[0][0]),
                    )
                    allow_pistol = (self.visual_round_index == 1) or self._just_swapped_sides
                    buy_cmd32 = compute_optimal_v32_4agent_economy_and_utility_buy(voted_sc32, allow_pistol_armor=allow_pistol)
                    if buy_cmd32 > 0:
                        self._buy_cooldown32 = 1
                        self._buy_vote_buf32.clear()
                else:
                    buy_cmd32 = 0
        else:
            buy_cmd32 = 0
            self._buy_cooldown32 = 0
            self._buy_vote_buf32.clear()

        is_realtime = (obs11.frame_id >= 1_000_000)
        has_inflight = bool(
            is_realtime
            and self._round_step_idx > 1
            and (inflight_act11_override is not None or (obs11.dt <= 0.06 and self._last_submitted_act11 is not None))
        )
        if has_inflight:
            inf_a = inflight_act11_override if inflight_act11_override is not None else self._last_submitted_act11
            inflight_dyaw, inflight_dpitch = (
                (float(inflight_look_override[0]), float(inflight_look_override[1]))
                if inflight_look_override is not None
                else self._last_submitted_look_deg
            )
            prop_exec = copy.deepcopy(self.proprio)
            eff_inf8 = (0, 0, inf_a[2], inf_a[3], inf_a[4], 0, 0, 0) if inf_a[8] > 0 else inf_a[:8]
            prop_exec.step_continuous_action(eff_inf8, dt=0.05, executed_look_deg=(inflight_dyaw, inflight_dpitch))
            est_spd_exec = float(np.linalg.norm(prop_exec.vel_body))
            pitch_deg_exec = float(prop_exec.pitch_deg)
        else:
            inflight_dyaw = 0.0 if inflight_look_override is None else float(inflight_look_override[0])
            inflight_dpitch = 0.0 if inflight_look_override is None else float(inflight_look_override[1])
            prop_exec = self.proprio
            est_spd_exec = float(np.linalg.norm(self.proprio.vel_body))
            pitch_deg_exec = float(self.proprio.pitch_deg)

        # ------------------------------------------------------------------
        # 3A. LAYER 3 PRIORITY 0 (Spinal Survival Reflex): 150-200ms Visual Anti-Flash Dodge!
        # ------------------------------------------------------------------
        reflex_on, reflex_act9, reflex_pkt, reflex_tag = self.layer3_reflex.step(vis_u, float(self.proprio.pitch_deg))
        if reflex_on and reflex_pkt is not None:
            self.layer1_brain.dodged_enemy_flash_this_round = True
            if self.layer3_combo.stage == "combo_align":
                self.layer3_combo.abort_to_rifle()
            st_f, st_s, st_m = self.stabilizer.stabilize(reflex_act9[0], reflex_act9[1], reflex_act9[2])
            act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, *reflex_act9[3:], 0, 0))
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (reflex_pkt.dyaw_deg, reflex_pkt.dpitch_deg)
            return act11, {
                **_base_meta(),
                "pose": pose_dict,
                "look_deg": (reflex_pkt.dyaw_deg, reflex_pkt.dpitch_deg),
                "hid_mouse": (reflex_pkt.mouse_dx, reflex_pkt.mouse_dy),
                "incoming_enemy_flash": vis_u.incoming_enemy_flash,
                "reflex_dodge_active": True,
                "layer1_macro_tag": "preempted_by_spinal_reflex",
                "layer1_utility_intent": "preempted_by_spinal_reflex",
                "layer2_veto_reason": "reflex_override",
                "layer3_mode": reflex_tag,
                "utility_cmd": 0,
                "buy_cmd": 0,
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 1B. LAYER 1: FourAgentMultimapCommanderNet (`88D`, `A/B/[C]` Masking) & Intent Synthesis
        # ------------------------------------------------------------------
        macro88 = self._build_macro_v32_state_vec(mkey, map_probs4, sc32, vis_u, pose_xz, team_info, shadow_map)
        with torch.no_grad():
            m88_t = torch.from_numpy(macro88).to(self.device)[None]
            _, macro_lg10, util_lg10, macro_val_t = self.model.four_agent_commander_net(m88_t)
            if stochastic:
                m_dist = Categorical(logits=macro_lg10[0])
                u_dist = Categorical(logits=util_lg10[0])
                m_s = m_dist.sample()
                u_s = u_dist.sample()
                macro_mode_idx = int(m_s.cpu().item())
                learned_u_idx = int(u_s.cpu().item())
                macro_logp = float((m_dist.log_prob(m_s) + u_dist.log_prob(u_s)).cpu().item())
            else:
                macro_mode_idx = int(macro_lg10[0].argmax(dim=-1).cpu().item())
                learned_u_idx = int(util_lg10[0].argmax(dim=-1).cpu().item())
                macro_logp = 0.0
            macro_val = float(macro_val_t[0].cpu().item())
        if stochastic:
            self.last_macro32_step = (macro88, int(macro_mode_idx), int(learned_u_idx), float(macro_logp), float(macro_val))

        was_planted = self.spike_planted_latched
        self.spike_planted_latched = (sc30.phase == "post_plant")
        if self.spike_planted_latched and not was_planted:
            self.search_ring_idx = 0
            self.search_steps_on_wp = 0
        prev_rt_site = self.layer1_brain.latched_retake_site
        sp_vis_cached = float(self._cached_round_out[1]) if self._cached_round_out is not None else None
        intent31, macro_tag = self.layer1_brain.synthesize_multimap_intent(
            mkey,
            sc30,
            pose_xz,
            team_info,
            shadow_map,
            round_step_idx=self._round_step_idx,
            macro_mode_idx=macro_mode_idx,
            spike_planted_latched=self.spike_planted_latched,
            own_planted_pose_xz=self.own_planted_pose_xz,
            last_own_defuse_pose_xz=self.last_own_defuse_pose_xz,
            in_combat=self.in_combat,
            search_ring_idx=self.search_ring_idx,
            spike_vis_prob=sp_vis_cached,
        )
        intent_sig = (intent31.role, intent31.site, intent31.cover_anchor_xz)
        if intent_sig != self._prev_intent_sig:
            self._prev_intent_sig = intent_sig
            self.reached_anchor_once = False
            self.hold_scan_step = 0
            self.plant_zone_nudge_steps = 0
        if self.layer1_brain.latched_retake_site != prev_rt_site:
            self.search_ring_idx = 0
            self.search_steps_on_wp = 0

        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        cur_site = intent31.site
        if mkey == "ascent" and cur_site == "A" and sc30.side == "attacker" and sc30.phase == "post_plant" and sc30.ally_alive <= 1:
            # Ensure solo post-plant attacker on Ascent A holds from direct-Spike-LOS cover (-16.60, 4.05) facing their own planted Spike!
            if self.own_planted_pose_xz is not None and math.hypot(self.own_planted_pose_xz[0] - (-16.60), self.own_planted_pose_xz[1] - 4.05) >= 1.25:
                asc_watch = self.own_planted_pose_xz
            else:
                asc_watch = intent31.watch_choke_xz
            intent31 = replace(intent31, cover_anchor_xz=lm["postplant_solo_cover"]["A"], watch_choke_xz=asc_watch)
            intent_sig = (intent31.role, intent31.site, intent31.cover_anchor_xz)
            if intent_sig != self._prev_intent_sig:
                self._prev_intent_sig = intent_sig
                self.reached_anchor_once = False
        elif (
            mkey == "haven"
            and cur_site == "B"
            and sc30.side == "attacker"
            and sc30.phase == "post_plant"
            and sc30.ally_alive <= 1
            and self.own_planted_pose_xz is not None
            and self.own_planted_pose_xz[0] >= 0.0
        ):
            intent31 = replace(intent31, cover_anchor_xz=(0.05, -48.45), watch_choke_xz=self.own_planted_pose_xz)
            intent_sig = (intent31.role, intent31.site, intent31.cover_anchor_xz)
            if intent_sig != self._prev_intent_sig:
                self._prev_intent_sig = intent_sig
                self.reached_anchor_once = False
        elif (
            mkey == "haven"
            and cur_site == "C"
            and sc30.side == "attacker"
            and sc30.phase == "post_plant"
            and sc30.ally_alive <= 1
            and self.own_planted_pose_xz is not None
            and self.own_planted_pose_xz[0] >= -2.5
        ):
            intent31 = replace(intent31, cover_anchor_xz=(5.20, 2.85), watch_choke_xz=self.own_planted_pose_xz)
            intent_sig = (intent31.role, intent31.site, intent31.cover_anchor_xz)
            if intent_sig != self._prev_intent_sig:
                self._prev_intent_sig = intent_sig
                self.reached_anchor_once = False
        site_c_xz = lm["site_centers"][cur_site]

        # ------------------------------------------------------------------
        # 0B / 3B. First-Person Visual Combat (`combat_net`), Spike/Prompt (`round_net`) & `duel_ac` PPO
        # ------------------------------------------------------------------
        rgb_curr = np.array(obs11.rgb, copy=True)
        # Neutralize all bottom-bar v30/v32 HUD extension boxes on internal `rgb_clean10` ONLY so frozen v25 `round_net` & `duel_ac` see 0 domain shift!
        rgb_clean10 = np.array(rgb_curr, copy=True)
        rgb_clean10[134:141, 4:45] = (20, 22, 26)
        rgb_clean10[134:149, 82:125] = (20, 22, 26)
        rgb_clean10[134:149, 154:198] = (20, 22, 26)

        rgb_prev = rgb_clean10 if self.prev_rgb_u8 is None else self.prev_rgb_u8
        prop_vec = self.proprio.features(prev8, rgb_clean10)
        est_spd = float(np.linalg.norm(self.proprio.vel_body))
        role_idx = self.ROLE_MAP[intent31.role]

        vit_np = self.vitality.extract(
            rgb_clean10,
            self.in_combat or (self._cached_combat_out is not None and self._cached_combat_out[0] >= 0.66),
            self.proprio,
            obs9_clean.previous_action or ROUND_NOOP,
        )
        if float(vit_np[6]) >= 0.25:
            self.has_ally_this_round = True
        under_fire_now = bool(vit_np[1] > 0.5)
        recent_hit = under_fire_now or bool(vit_np[2] > 0.25)
        hp_dropped_live = (
            self._prev_self_hp_tier is not None
            and int(sc32.self_hp_tier) < int(self._prev_self_hp_tier)
            and sc30.phase in ("round_active", "post_plant")
            and self._round_step_idx >= 2
        )
        if sc30.phase in ("round_active", "post_plant"):
            self._prev_self_hp_tier = int(sc32.self_hp_tier)
        else:
            self._prev_self_hp_tier = None

        pt_obj = (intent31.plant_spot_xz or site_c_xz) if intent31.role == "attacker" else site_c_xz
        dist_obj = math.hypot(pose_xz[0] - pt_obj[0], pose_xz[1] - pt_obj[1]) if pose_xz is not None else 0.0
        rem4 = self._round_step_idx % 4
        far_from_spike = (
            self._cached_round_out is not None
            and prev_interact < 0.5
            and float(self._cached_round_out[0][2]) < 0.50
            and float(self._cached_round_out[0][4]) < 0.50
            and (
                sc30.phase == "buy_phase"
                or intent31.role == "defender_hold"
                or (intent31.role == "defender_retake" and pose_xz is not None and dist_obj > 10.5)
                or (intent31.role == "attacker" and (self.spike_planted_latched or (pose_xz is not None and dist_obj > 8.5)))
            )
        )
        run_round_now = (self._cached_round_out is None) or ((not far_from_spike) and (not self.in_combat) and (rem4 == 0 or not is_realtime))
        prev_pie = bool(self._cached_pie_info and self._cached_pie_info.get("pie_active"))
        smooth_np = self.stabilizer.features(self.mouse.prev_dyaw, prev_pie)

        with torch.no_grad():
            rc_t = torch.from_numpy(rgb_clean10).to(self.device).permute(2, 0, 1)[None, None]
            rp_t = torch.from_numpy(rgb_prev).to(self.device).permute(2, 0, 1)[None, None]
            pr_t = torch.from_numpy(prop_vec).to(self.device)[None, None]
            use_mm_cnet = (mkey != "lotus")
            active_cnet = self.model.multimap_combat_net if use_mm_cnet else self.model.combat_net
            fast_c = (
                (getattr(self.model.v31, "_fast_multimap_combat_step", None) if use_mm_cnet else getattr(self.model.v28, "_fast_combat_step", None))
                if not stochastic
                else None
            )
            if fast_c is not None:
                h_in = torch.zeros((1, 160), dtype=torch.float32, device=self.device) if self.combat_h is None else self.combat_h
                h_out, pres_l, ontgt_l, aim_d, ch7, l0, l1, l2, l3, l4, l5, l6 = fast_c(rc_t, rp_t, pr_t, h_in)
                self.combat_h = h_out
                pres_t = torch.sigmoid(pres_l)
                ontgt_t = torch.sigmoid(ontgt_l)
                c_logits7 = [l0, l1, l2, l3, l4, l5, l6]
                c_sync = torch.cat([pres_t, ontgt_t, aim_d, ch7], dim=0).cpu().tolist()
            else:
                cout = active_cnet.forward_sequence(rc_t, rp_t, pr_t, h_state=self.combat_h)
                self.combat_h = cout["h_state"]
                pres_t = torch.sigmoid(cout["presence_logit"][:, 0].float())
                ontgt_t = torch.sigmoid(cout["on_target_logit"][:, 0].float())
                c_logits7 = [lg[:, 0].float() for lg in cout["logits"]]
                c_sync = torch.cat([pres_t, ontgt_t, cout["aim_deg"][0, 0].float(), cout["chosen7"][0, 0].float()], dim=0).cpu().tolist()
            pres_prob, ontgt_prob, aim_y_deg, aim_p_deg = float(c_sync[0]), float(c_sync[1]), float(c_sync[2]), float(c_sync[3])
            c_chosen7 = [int(v) for v in c_sync[4:11]]
            if pres_prob >= 0.35 and self._veto_false_friendly_combat_lock(rgb_curr, aim_y_deg, aim_p_deg, sc30.ally_alive):
                pres_prob = 0.05
                ontgt_prob = 0.0
                pres_t = torch.full_like(pres_t, 0.05)
                ontgt_t = torch.zeros_like(ontgt_t)
            if mkey != "lotus" and pres_prob >= 0.35:
                acx = int(np.clip(round(140.0 + aim_y_deg * 2.72), 0, 279))
                acy = int(np.clip(round(75.0 - aim_p_deg * 2.72), 14, 132))
                aroi = rgb_curr[max(12, acy - 36) : min(134, acy + 38), max(0, acx - 30) : min(280, acx + 31)].astype(np.int16)
                ar, ag_c, ab = aroi[:, :, 0], aroi[:, :, 1], aroi[:, :, 2]
                vivid_enemy_aim_px = int(((ar >= 125) & ((ar - ag_c) >= 42) & ((ar - ab) >= 28)).sum())
                if not recent_hit and vivid_enemy_aim_px < 1 and pres_prob < 0.80 and ontgt_prob < 0.38:
                    pres_prob = 0.12
                    ontgt_prob = 0.0
                    pres_t = torch.full_like(pres_t, 0.12)
                    ontgt_t = torch.zeros_like(ontgt_t)
            self._cached_combat_out = (pres_prob, ontgt_prob, aim_y_deg, aim_p_deg, c_chosen7, pres_t, ontgt_t, c_logits7)

            if run_round_now:
                fast_r = getattr(self.model.v28, "_fast_round_step", None) if not stochastic else None
                role_t = torch.tensor([role_idx], dtype=torch.long, device=self.device)
                spd_t = torch.tensor([min(est_spd / 5.4, 1.5)], dtype=torch.float32, device=self.device)
                pint_t = torch.tensor([prev_interact], dtype=torch.float32, device=self.device)
                if fast_r is not None:
                    r_pack = fast_r(rc_t[:, 0], role_t, pres_t, spd_t, pint_t).cpu().numpy()
                else:
                    rout = self.model.round_net(rc_t[:, 0], role_t, pres_t, spd_t, pint_t)
                    r_pack = torch.cat([
                        rout["hud_probs"][0].float(),
                        torch.sigmoid(rout["spike_vis_logit"][0:1].float()),
                        rout["spike_geom"][0].float(),
                        F.softmax(rout["interact_logits"][0].float(), dim=-1),
                    ], dim=0).cpu().numpy()
                hud_p = r_pack[0:6]
                sp_vis_prob, sp_dyaw, sp_dist = float(r_pack[6]), float(r_pack[7]), float(r_pack[8])
                int_probs = r_pack[9:11]
                self._cached_round_out = (hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs)
            else:
                hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs = self._cached_round_out

            self.detect_streak = (self.detect_streak + 1) if pres_prob >= 0.72 else 0
            need_duel_ac = bool(recent_hit or self.in_combat or self.emergency_scan_steps > 0 or pres_prob >= (0.48 if stochastic else 0.72))
            if need_duel_ac:
                img_f = rc_t[:, 0].float() / 255.0
                hud_emb = torch.cat([
                    self.model.round_net.top_hud_net(img_f[:, :, 0:20, 105:175]),
                    self.model.round_net.bot_hud_net(img_f[:, :, 110:150, 80:200]),
                ], dim=-1).float()
                vit_t = torch.from_numpy(vit_np).to(self.device)[None]
                sm_t = torch.from_numpy(smooth_np).to(self.device)[None]
                state_vec = torch.cat([self.combat_h.float(), hud_emb, pr_t[:, 0].float(), vit_t.float(), sm_t.float()], dim=-1)
                prior5 = self.model.v28.build_smooth_tactical_prior_logits(c_logits7, pres_t, ontgt_t, pr_t[:, 0].float(), vit_t.float(), sm_t.float())
                ppo_logits5, value_t = self.model.duel_ac(state_vec, prior5)
                if stochastic:
                    ppo_acts5 = []
                    ppo_logp = 0.0
                    for lg in ppo_logits5:
                        dist = Categorical(logits=lg[0])
                        a = dist.sample()
                        ppo_acts5.append(int(a.cpu().item()))
                        ppo_logp += float(dist.log_prob(a).cpu().item())
                    ppo_state_np = state_vec[0].cpu().numpy()
                    ppo_prior5_np = [p[0].cpu().numpy() for p in prior5]
                    ppo_val = float(value_t[0].cpu().item())
                else:
                    ppo_acts5 = torch.stack([lg[0].argmax(dim=-1) for lg in ppo_logits5]).cpu().tolist()
                    ppo_logp, ppo_state_np, ppo_prior5_np, ppo_val = 0.0, None, None, 0.0
            else:
                ppo_acts5 = [0, 0, 0, 0, 0]
                ppo_logp, ppo_state_np, ppo_prior5_np, ppo_val = 0.0, None, None, 0.0

        self.prev_rgb_u8 = rgb_clean10
        hud_planted_p, hud_in_plant_p, hud_in_defuse_p, hud_interacting_p = float(hud_p[1]), float(hud_p[2]), float(hud_p[3]), float(hud_p[4])
        pure_in_plant, pure_planting, pure_in_defuse, pure_defusing = HierarchicalAutonomousMultimap3DActorV31._detect_pure_screen_plant_defuse_hud(rgb_curr)
        self.spike_planted_latched = (sc30.phase == "post_plant")

        if recent_hit:
            self.combat_cooldown = 0
        elif self.combat_cooldown > 0:
            self.combat_cooldown -= 1

        # Check if Sage is right on the planted Spike ready to raise her solid 800HP/seg Jade Wall BEFORE entering duel!
        sage_ready_for_wall_defuse = (
            sc32.agent_key == "sage"
            and sc30.side == "defender"
            and sc30.phase == "post_plant"
            and sc32.slot_c_charges >= 1
            and self.layer1_brain.slot_c_used_this_round == 0
            and not under_fire_now
            and (pure_in_defuse or (pose_xz is not None and math.hypot(pose_xz[0] - site_c_xz[0], pose_xz[1] - site_c_xz[1]) <= 3.5))
        )

        sticking_urgent_defuse = (hud_interacting_p > 0.5 and vit_np[5] > 0.75 and float(hud_p[5]) >= 0.48 and ppo_acts5[4] == 0)
        want_emergency_snap = recent_hit and (pres_prob < 0.50) and (ppo_acts5[4] == 1 or under_fire_now) and not sticking_urgent_defuse
        if want_emergency_snap and not self.in_combat and sc30.phase != "buy_phase":
            if self.emergency_scan_steps <= 0 and pose.valid:
                self._emergency_scan_sign = shadow_map.choose_open_threat_scan_sign(pose.x, pose.z, pose.yaw)
            self.emergency_scan_steps = max(self.emergency_scan_steps, 14)

        cand_world_pitch = aim_p_deg + pitch_deg_exec
        floor_pitch_thresh = -4.6 if intent31.role == "defender_retake" else -7.5
        aiming_at_floor_spike = (
            self.spike_planted_latched
            and cand_world_pitch < floor_pitch_thresh
            and (sp_vis_prob >= 0.38 or pitch_deg_exec <= -8.0)
            and ontgt_prob < (0.66 if intent31.role == "defender_retake" else 0.52)
        )
        if sc30.phase == "buy_phase" or sage_ready_for_wall_defuse:
            self.in_combat = False
            self.emergency_scan_steps = 0
        elif not self.in_combat:
            is_false_spike_glow = (not recent_hit) and aiming_at_floor_spike
            if prev_interact > 0.5 and not recent_hit:
                can_enter = (pres_prob >= 0.82 and cand_world_pitch >= -9.5 and not is_false_spike_glow)
            else:
                can_enter = ((pres_prob >= 0.84 or self.detect_streak >= 2) and not is_false_spike_glow)
            if (self.combat_cooldown == 0 and can_enter) or (prev_interact > 0.5 and want_emergency_snap):
                self.in_combat = True
                self.clear_streak = 0
                self.combat_steps = 0
                self.combat_shots_this_engage = 0
        else:
            if pres_prob < 0.38 and self.emergency_scan_steps <= 0:
                self.clear_streak += 1
                if self.clear_streak >= 3:
                    self.in_combat = False
                    self._cached_subgoal = None
            else:
                self.clear_streak = 0
                zero_shot_limit = 6 if aiming_at_floor_spike else (
                    10 if (sc30.side == "attacker" and sc30.spike_status == "friendly_spike_dropped") else (32 if mkey != "lotus" else 36)
                )
                occluded_mag_dump = (self.combat_shots_this_engage >= 10)
                if not recent_hit and ((self.combat_steps >= zero_shot_limit and self.combat_shots_this_engage == 0) or occluded_mag_dump or self.combat_steps >= 54):
                    self.in_combat = False
                    self.combat_cooldown = 48 if (sc30.side == "attacker" and sc30.spike_status == "friendly_spike_dropped" and self.combat_shots_this_engage == 0) else (28 if occluded_mag_dump else (12 if mkey != "lotus" else 24))
                    self.detect_streak = 0
                    self._cached_subgoal = None

        live_enemy_seen = bool(
            self.in_combat
            or pres_prob >= 0.76
            or (vis_u.enemy_crimson_pixels >= 14 and (pres_prob >= 0.22 or (mkey == "lotus" and vis_u.enemy_crimson_pixels >= 42)))
            or under_fire_now
        )
        if (
            under_fire_now
            or recent_hit
            or hp_dropped_live
            or self.in_combat
            or self.emergency_scan_steps > 0
            or self.combat_cooldown > 0
            or pres_prob >= 0.52
            or vis_u.enemy_crimson_pixels >= 10
        ):
            self._sage_post_combat_heal_lock_steps = 80
        elif self._sage_post_combat_heal_lock_steps > 0:
            self._sage_post_combat_heal_lock_steps -= 1
        sage_live_damage = (
            sc32.agent_key == "sage"
            and (recent_hit or hp_dropped_live or self.emergency_scan_steps > 0)
        )
        can_plant_now = (sc30.side == "attacker" and sc30.phase == "round_active" and sc30.spike_status == "carrying_spike")
        can_defuse_now = (sc30.side == "defender" and sc30.phase == "post_plant")
        is_planting_or_defusing = bool(
            (can_plant_now and (prev_interact > 0.5 or pure_planting or (mkey == "lotus" and hud_interacting_p >= 0.52)))
            or (can_defuse_now and (prev_interact > 0.5 or pure_defusing or (mkey == "lotus" and hud_interacting_p >= 0.52)))
        )

        # ------------------------------------------------------------------
        # 2. LAYER 2: 4-Agent 3D Utility Safety & Ballistic Gates (`Gate L2-A / L2-B / L2-C`) + Layer-3 Combo
        # ------------------------------------------------------------------
        l1_util_idx = 0
        l2_veto_reason = "combo_in_progress" if self.layer3_combo.active else "no_intent"
        if (
            not self.layer3_combo.active
            and not self.layer3_door.active
            and not self.layer3_jump.fire_settle_locked
            and self.layer3_reflex.post_dodge_rifle_hold_steps <= 0
            and sc30.phase in ("round_active", "post_plant")
        ):
            l1_util_idx = self.layer1_brain.select_four_agent_utility_intent(
                mkey,
                sc32,
                intent31.role,
                cur_site,
                pose_xz,
                self._round_step_idx,
                pure_in_defuse=pure_in_defuse,
                pure_in_plant=pure_in_plant,
                learned_intent_idx=learned_u_idx,
            )
            if sc32.agent_key == "sage" and l1_util_idx == 7:
                iz_sh, ix_sh = shadow_map.world_to_grid(pose.x, pose.z) if pose.valid else (-1, -1)
                in_open_plaza = (
                    not self.reached_anchor_once
                    and 0 <= iz_sh < shadow_map.H
                    and 0 <= ix_sh < shadow_map.W
                    and float(shadow_map.clearance_m[iz_sh, ix_sh]) > 2.25
                )
                if (
                    self._sage_post_combat_heal_lock_steps > 0
                    or (self._round_step_idx > 12 and (est_spd > 0.35 or in_open_plaza))
                ):
                    l1_util_idx = 0
                    l2_veto_reason = "gate_l2a_sage_post_combat_or_moving_heal_veto"
            elif sc32.agent_key == "omen" and l1_util_idx == 6 and self._sage_post_combat_heal_lock_steps > 42:
                l1_util_idx = 0
                l2_veto_reason = "gate_l2a_omen_post_combat_teleport_veto"
            if l1_util_idx > 0:
                u_plan = self.layer2_planner.plan_safe_4agent_3d_utility(
                    mkey,
                    sc32,
                    l1_util_idx,
                    vis_u,
                    self._cur_pose_dict,
                    team_info,
                    shadow_map,
                    site=cur_site,
                    planted_spot_hint_xz=self.own_planted_pose_xz,
                    in_combat=self.in_combat,
                    enemy_prob=pres_prob,
                    under_fire=(under_fire_now or sage_live_damage),
                    is_planting_or_defusing=is_planting_or_defusing,
                )
                l2_veto_reason = u_plan.veto_reason
                if u_plan.approved:
                    self.layer3_combo.begin(u_plan, sc32.agent_key)

        if self.layer3_combo.active:
            combo_on, combo_act9, u_cmd, combo_pkt, combo_tag = self.layer3_combo.step(
                self._cur_pose_dict,
                float(self.proprio.pitch_deg),
                (inflight_dyaw, inflight_dpitch),
                self.mouse,
                self.stabilizer,
                live_enemy_seen=live_enemy_seen,
                under_fire=(under_fire_now or sage_live_damage),
            )
            if combo_on and combo_pkt is not None:
                if u_cmd > 0:
                    self.layer1_brain.last_utility_step = self._round_step_idx
                    ag = sc32.agent_key
                    if ag == "phoenix":
                        if u_cmd == 1:
                            self.layer1_brain.slot_c_used_this_round += 1
                            self.layer1_brain.smoked_this_round = True
                            if sc32.self_hp_tier <= 1:
                                self.layer1_brain.healed_this_round = True
                        elif u_cmd in (2, 3):
                            self.layer1_brain.slot_e_used_this_round += 1
                            self.layer1_brain.flashes_requested_this_round += 1
                            self.layer1_brain.last_flash_step = self._round_step_idx
                            self._last_flash_throw_step = self._round_step_idx
                        elif u_cmd == 4:
                            self.layer1_brain.slot_q_used_this_round += 1
                            self.layer1_brain.mollied_this_round = True
                            self._last_molly_throw_step = self._round_step_idx
                            if self.layer3_combo.plan is not None:
                                self._last_molly_target_xz = self.layer3_combo.plan.predicted_effect_xz
                    elif ag == "omen":
                        if u_cmd == 1:
                            self.layer1_brain.slot_c_used_this_round += 1
                            self.layer1_brain.suppressed_or_teleported_this_round = True
                            self._last_teleport_throw_step = self._round_step_idx
                            self._cached_subgoal = None
                        elif u_cmd in (2, 3):
                            self.layer1_brain.slot_e_used_this_round += 1
                            self.layer1_brain.smoked_this_round = True
                        elif u_cmd == 4:
                            self.layer1_brain.slot_q_used_this_round += 1
                            self.layer1_brain.flashes_requested_this_round += 1
                            self.layer1_brain.last_flash_step = self._round_step_idx
                            self._last_flash_throw_step = self._round_step_idx
                    elif ag == "kayo":
                        if u_cmd == 1:
                            self.layer1_brain.slot_c_used_this_round += 1
                            self.layer1_brain.mollied_this_round = True
                            self._last_molly_throw_step = self._round_step_idx
                            if self.layer3_combo.plan is not None:
                                self._last_molly_target_xz = self.layer3_combo.plan.predicted_effect_xz
                        elif u_cmd == 2:
                            self.layer1_brain.slot_e_used_this_round += 1
                            self.layer1_brain.suppressed_or_teleported_this_round = True
                        elif u_cmd in (3, 4):
                            self.layer1_brain.slot_q_used_this_round += 1
                            self.layer1_brain.flashes_requested_this_round += 1
                            self.layer1_brain.last_flash_step = self._round_step_idx
                            self._last_flash_throw_step = self._round_step_idx
                    elif ag == "sage":
                        if u_cmd == 1:
                            self.layer1_brain.slot_c_used_this_round += 1
                            self.layer1_brain.smoked_this_round = True
                        elif u_cmd in (2, 3):
                            self.layer1_brain.slot_e_used_this_round += 1
                            self.layer1_brain.healed_this_round = True
                        elif u_cmd == 4:
                            self.layer1_brain.slot_q_used_this_round += 1
                            self.layer1_brain.mollied_this_round = True
                            self._last_molly_throw_step = self._round_step_idx

                act11 = tactical_utility_match_action_11d((*combo_act9, int(buy_cmd32), int(u_cmd)))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (combo_pkt.dyaw_deg, combo_pkt.dpitch_deg)
                return act11, {
                    **_base_meta(),
                    "pose": pose_dict,
                    "look_deg": (combo_pkt.dyaw_deg, combo_pkt.dpitch_deg),
                    "hid_mouse": (combo_pkt.mouse_dx, combo_pkt.mouse_dy),
                    "reflex_dodge_active": False,
                    "layer1_macro_tag": macro_tag,
                    "layer1_utility_intent": AGENT_UTILITY_INTENT_NAMES_V32[l1_util_idx],
                    "layer2_veto_reason": l2_veto_reason,
                    "layer3_mode": combo_tag,
                    "utility_cmd": int(u_cmd),
                    "buy_cmd": int(buy_cmd32),
                    "macro32_state": macro88 if stochastic else None,
                    "macro32_logp": macro_logp,
                    "macro32_value": macro_val,
                    "predicted_action": act11,
                }

        # ------------------------------------------------------------------
        # 3C. LAYER 3: Active Live-Fire Duel + Weapon Cadence + 4-Layer Zero-FF Shield
        # ------------------------------------------------------------------
        tactical_active = bool(self.in_combat or self.emergency_scan_steps > 0)
        if tactical_active:
            if self.emergency_scan_steps > 0 and pres_prob < 0.50:
                self.emergency_scan_steps -= 1
                self.phase = "under_fire_threat_snap"
                self.evade_dir_steps += 1
                if self.evade_dir_steps >= 6:
                    self.evade_strafe_dir = 2 if self.evade_strafe_dir == 1 else 1
                    self.evade_dir_steps = 0
                raw_stf = ppo_acts5[1] if ppo_acts5[1] != 0 else self.evade_strafe_dir
                st_f, st_s, st_m = self.stabilizer.stabilize(0, raw_stf, ppo_acts5[2])
                des_snap_p = shadow_map.query_3d_preaim_pitch_deg(pose.x, pose.z, pose.yaw + 11.6 * self._emergency_scan_sign, None) if pose.valid else 0.0
                pkt = self.mouse.track_gaze(11.6 * self._emergency_scan_sign, des_snap_p - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg)
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg)
                act9 = tactical_round_action_9d((st_f, st_s, st_m, yb, pb, 0, 0, 0, 0))
            else:
                self.emergency_scan_steps = 0
                self.combat_steps += 1
                self.phase = "ppo_livefire_duel"
                fwd_c, stf_c, mod_c, fire_g, _ = ppo_acts5
                rem_y = aim_y_deg - inflight_dyaw
                rem_p = aim_p_deg - inflight_dpitch
                rem_ang = math.hypot(rem_y, rem_p)
                pkt = self.mouse.track_combat_target(rem_y, rem_p)
                cmd_ybin = discrete_yaw_bin_for_error(pkt.dyaw_deg)
                cmd_pbin = discrete_yaw_bin_for_error(pkt.dpitch_deg)

                peel_now = (
                    (self.combat_shots_this_engage == 0 and self.combat_steps in (8, 9, 10))
                    or (
                        (not recent_hit)
                        and (
                            (self.combat_shots_this_engage >= 5 and self.combat_steps >= 14 and (self.combat_steps % 14) in (10, 11, 12, 13))
                            or (self.combat_shots_this_engage > 0 and self.combat_steps >= 16 and (self.combat_steps % 14) in (11, 12))
                        )
                    )
                )
                if peel_now:
                    peel_stf = self._cached_raw_nav_act[1] if self._cached_raw_nav_act[1] != 0 else self.evade_strafe_dir
                    peel_fwd = self._cached_raw_nav_act[0]
                    st_f, st_s, st_m = self.stabilizer.stabilize(peel_fwd, peel_stf, 0)
                    act9 = tactical_round_action_9d((st_f, st_s, st_m, cmd_ybin, cmd_pbin, 0, 0, 0, 0))
                else:
                    xh_box = rgb_curr[67:83, 132:148].astype(np.int16)
                    ally_xh_frac = float(((xh_box[:, :, 1] > 107) & (xh_box[:, :, 2] > 63) & (xh_box[:, :, 0] < 62) & ((xh_box[:, :, 1] - xh_box[:, :, 0]) > 61)).mean())
                    torso_box = rgb_curr[71:101, 128:152].astype(np.int16)
                    ally_torso_px = int(((torso_box[:, :, 1] > 107) & (torso_box[:, :, 2] > 63) & (torso_box[:, :, 0] < 62) & ((torso_box[:, :, 1] - torso_box[:, :, 0]) > 61)).sum())
                    enem_box_px = int(((torso_box[:, :, 0] > 135) & ((torso_box[:, :, 0] - torso_box[:, :, 1]) > 45) & (torso_box[:, :, 0] > torso_box[:, :, 2])).sum())
                    ally_near_center = (ally_xh_frac >= 0.11) or (ally_torso_px >= 20 and enem_box_px <= 4)

                    min_pres = 0.75 if recent_hit else 0.84
                    min_ontgt = 0.43 if recent_hit else 0.55
                    close_under_fire_lock = (recent_hit and pres_prob >= 0.88 and abs(rem_y) <= 4.2 and abs(rem_p) <= 6.8)
                    xh_vivid = rgb_curr[70:82, 135:146].astype(np.int16)
                    xh_enemy_px = int(((xh_vivid[:, :, 0] >= 152) & ((xh_vivid[:, :, 0] - xh_vivid[:, :, 1]) >= 82) & ((xh_vivid[:, :, 0] - xh_vivid[:, :, 2]) >= 58)).sum()) if mkey != "lotus" else 0
                    elev_3d_xh_lock = (mkey != "lotus" and xh_enemy_px >= 2 and pres_prob >= 0.80 and rem_ang <= 2.15)
                    if aiming_at_floor_spike and not close_under_fire_lock:
                        ontgt_ok = fire_intent_ok = False
                    else:
                        burst_continue = (self._last_submitted_act11[6] == 1 and prop_exec.burst_shots <= 3 and pres_prob >= 0.88 and rem_ang <= 1.85)
                        ontgt_ok = (ontgt_prob >= min_ontgt) or (pres_prob >= min_pres and rem_ang <= 1.05) or close_under_fire_lock or burst_continue or elev_3d_xh_lock
                        fire_intent_ok = (fire_g == 1) or (rem_ang <= 1.02) or close_under_fire_lock or burst_continue or elev_3d_xh_lock
                    already_dead_center = (ontgt_prob >= 0.68 and rem_ang <= 0.65)
                    want_fire = 1 if (
                        not self.layer3_jump.fire_settle_locked
                        and (self.combat_steps >= 2 or already_dead_center or close_under_fire_lock)
                        and pres_prob >= min_pres
                        and ontgt_ok
                        and fire_intent_ok
                        and not ally_near_center
                    ) else 0

                    if vit_np[10] > 0.5:
                        want_fire = 0
                        self.evade_dir_steps += 1
                        if self.evade_dir_steps >= 5:
                            self.evade_strafe_dir = 2 if self.evade_strafe_dir == 1 else 1
                            self.evade_dir_steps = 0
                        if stf_c == 0 and recent_hit:
                            stf_c = self.evade_strafe_dir
                    elif est_spd_exec > ProprioCombatTracker.ACCURATE_MAX * 0.96:
                        want_fire = 0
                        fwd_c, stf_c = 0, 0
                    elif want_fire == 1:
                        fwd_c, stf_c = 0, 0

                    if prop_exec.recoil_heat >= 2.35 and prop_exec.burst_shots >= 4:
                        want_fire = 0

                    if want_fire == 1:
                        if sc30.weapon == "classic":
                            if self._last_submitted_act11[6] == 1:
                                want_fire = 0
                        elif sc30.weapon == "sheriff":
                            if self._semi_auto_cooldown > 0:
                                want_fire = 0
                                self._semi_auto_cooldown -= 1
                            else:
                                self._semi_auto_cooldown = 3
                        elif sc30.weapon == "spectre":
                            if self._smg_pause_steps > 0:
                                want_fire = 0
                                self._smg_pause_steps -= 1
                            else:
                                self._smg_burst_streak += 1
                                if self._smg_burst_streak >= 4:
                                    self._smg_burst_streak = 0
                                    self._smg_pause_steps = 2
                    else:
                        if self._semi_auto_cooldown > 0:
                            self._semi_auto_cooldown -= 1
                        self._smg_burst_streak = 0
                        if self._smg_pause_steps > 0:
                            self._smg_pause_steps -= 1

                    guard_allies_ff = team_info.get("guard_allies_world", self._cur_allies_world)
                    span_allies_ff = team_info.get("allies_span_world", [])
                    ally_alive_eff = max(int(sc30.ally_alive), 1 + len(guard_allies_ff))
                    pose_ok_guard = bool(self._cur_pose_dict and self._cur_pose_dict.get("valid"))
                    ally_in_spread_sector = False
                    ally_in_direct_muzzle_cone = False
                    if want_fire == 1 and ally_alive_eff >= 2:
                        if pose_ok_guard:
                            gsx, gsz, gsyaw = float(self._cur_pose_dict["x"]), float(self._cur_pose_dict["z"]), float(self._cur_pose_dict["yaw"])
                            gy_aim = wrap_deg(gsyaw + inflight_dyaw + float(pkt.dyaw_deg))
                            all_ff_pts = [(float(a[0]), float(a[1])) for a in guard_allies_ff if not a[2]]
                            all_ff_pts.extend((float(sax), float(saz)) for (sax, saz) in span_allies_ff)
                            for (gax, gaz) in all_ff_pts:
                                gd = math.hypot(gax - gsx, gaz - gsz)
                                if 0.10 <= gd <= 32.0:
                                    ang_diff = abs(wrap_deg(bearing_deg_from_vec(gax - gsx, gaz - gsz, gsyaw) - gy_aim))
                                    direct_cone = math.degrees(math.asin(min(1.0, 1.40 / max(0.60, gd)))) + 11.5
                                    if ang_diff <= direct_cone:
                                        ally_in_direct_muzzle_cone = True
                                        ally_in_spread_sector = True
                                        break
                                    if gd <= 26.0 and ang_diff <= 30.0:
                                        ally_in_spread_sector = True
                        sh_cx = int(np.clip(round(140.0 + float(pkt.dyaw_deg) * 2.72), 20, 259))
                        mstrip = rgb_curr[18:134, sh_cx - 18 : sh_cx + 19].astype(np.int16)
                        mr, mg, mb = mstrip[:, :, 0], mstrip[:, :, 1], mstrip[:, :, 2]
                        if int(((mg >= 104) & (mb >= 58) & (mr <= 82) & ((mg - mr) >= 48) & ((mg - mb) >= 14)).sum()) >= 2:
                            ally_in_direct_muzzle_cone = True
                        if not ally_in_spread_sector:
                            wroi = rgb_curr[24:132, 92:188].astype(np.int16)
                            wr, wg, wb = wroi[:, :, 0], wroi[:, :, 1], wroi[:, :, 2]
                            if int(((wg >= 112) & (wb >= 62) & (wr <= 68) & ((wg - wr) >= 58) & ((wg - wb) >= 20)).sum()) >= 3:
                                ally_in_spread_sector = True
                    spread_risk_near_ally = bool(
                        (ally_alive_eff >= 2 and not pose_ok_guard)
                        or (
                            ally_in_spread_sector
                            and (
                                est_spd_exec > ProprioCombatTracker.ACCURATE_MAX * 0.72
                                or prop_exec.burst_shots >= 1
                                or prop_exec.recoil_heat >= 0.85
                                or fwd_c != 0
                                or stf_c != 0
                            )
                        )
                    )
                    if want_fire == 1 and (
                        ally_in_direct_muzzle_cone
                        or spread_risk_near_ally
                        or HierarchicalAutonomousMultimap3DActorV31._has_friendly_in_muzzle_corridor(
                            rgb_curr,
                            (pkt.dyaw_deg, pkt.dpitch_deg),
                            self._cur_pose_dict,
                            guard_allies_ff,
                            span_allies_ff,
                            ally_alive_eff,
                            inflight_dyaw_deg=inflight_dyaw,
                        )
                    ):
                        want_fire = 0

                    if want_fire == 1 and prop_exec.reload_timer <= 0.0:
                        self.combat_shots_this_engage += 1

                    st_f, st_s, st_m = self.stabilizer.stabilize(fwd_c, stf_c, mod_c)
                    act9 = tactical_round_action_9d((st_f, st_s, st_m, cmd_ybin, cmd_pbin, 0, want_fire, int(c_chosen7[6]) if want_fire == 0 else 0, 0))

            act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd32), 0))
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
            return act11, {
                **_base_meta(),
                "pose": pose_dict,
                "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg),
                "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                "reflex_dodge_active": False,
                "tactical_active": True,
                "enemy_prob": round(pres_prob, 4),
                "under_fire": under_fire_now,
                "layer1_macro_tag": macro_tag,
                "layer1_utility_intent": AGENT_UTILITY_INTENT_NAMES_V32[l1_util_idx],
                "layer2_veto_reason": l2_veto_reason,
                "layer3_mode": self.phase,
                "utility_cmd": 0,
                "buy_cmd": int(buy_cmd32),
                "ppo_state": ppo_state_np,
                "ppo_prior5": ppo_prior5_np,
                "ppo_acts5": ppo_acts5,
                "ppo_logp": ppo_logp,
                "ppo_value": ppo_val,
                "macro32_state": macro88 if stochastic else None,
                "macro32_logp": macro_logp,
                "macro32_value": macro_val,
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 3D. LAYER 3: Universal 4-Map 3D Navigation + Pitch Pre-Aim + Sill Jump + RevolvingDoor + Plant/Defuse
        # ------------------------------------------------------------------
        chk_watch = intent31.watch_choke_xz or lm["watch_choke"][cur_site]

        def _interact_watch_choke_packet(holding_4: int, watch_pt_override: tuple[float, float] | None = None) -> tuple[tuple[int, ...], HIDMousePacket]:
            w_pt = watch_pt_override if watch_pt_override is not None else chk_watch
            if pose.valid:
                brg_c = bearing_deg_from_vec(w_pt[0] - pose.x, w_pt[1] - pose.z, pose.yaw)
                y_err = wrap_deg(brg_c - (pose.yaw + inflight_dyaw))
                des_p = shadow_map.query_3d_preaim_pitch_deg(pose.x, pose.z, brg_c, w_pt, explicit_hold_point=True)
            else:
                y_err, des_p = 0.0, -1.5
            p_err = des_p - (pitch_deg_exec + inflight_dpitch)
            pkt_out = self.mouse.track_gaze(y_err, p_err, fast_slice=True)
            yb = discrete_yaw_bin_for_error(pkt_out.dyaw_deg) if abs(pkt_out.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt_out.dpitch_deg) if abs(pkt_out.dpitch_deg) >= 0.12 else 4
            self.stabilizer.stabilize(0, 0, 0, interact=holding_4)
            return tactical_round_action_9d((0, 0, 0, yb, pb, 0, 0, 0, holding_4)), pkt_out

        explicit_pitch_override: float | None = None
        if intent31.role == "attacker":
            if not self.spike_planted_latched:
                near_plant_site_geom = (not pose.valid) or (math.hypot(pose.x - site_c_xz[0], pose.z - site_c_xz[1]) <= 10.8)
                not_ascent_amain_lobby = not (mkey == "ascent" and cur_site == "A" and pose.valid and pose.x > -14.8)
                want_plant = (
                    sc30.phase != "buy_phase"
                    and sc30.spike_status == "carrying_spike"
                    and not_ascent_amain_lobby
                    and (mkey == "lotus" or not (under_fire_now and sc30.enemy_alive >= 1 and prev_interact < 0.5))
                    and (
                        pure_in_plant
                        or (pure_planting and prev_interact > 0.5)
                        or (
                            near_plant_site_geom
                            and (hud_in_plant_p >= 0.55 or hud_interacting_p >= 0.55)
                            and (float(int_probs[1]) >= 0.35 or hud_in_plant_p >= 0.65)
                        )
                    )
                )
                if want_plant:
                    self.phase = "planting"
                    self.plant_zone_nudge_steps = 0
                    if pose.valid and (pure_in_plant or pure_planting or hud_in_plant_p >= 0.68 or hud_interacting_p >= 0.68):
                        self.own_planted_pose_xz = (float(pose.x), float(pose.z))
                    hold_bit = 0 if (est_spd > 1.25 and not pure_planting and hud_interacting_p < 0.50) else 1
                    plant_watch_pt = None if mkey == "lotus" else lm["atk_smoke"][cur_site]
                    act9, pkt = _interact_watch_choke_packet(hold_bit, watch_pt_override=plant_watch_pt)
                    act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd32), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                        "predicted_action": act11,
                    }
                self.phase = "attacker_approach"
                pt = intent31.plant_spot_xz or site_c_xz
                if pose.valid and math.hypot(pose.x - pt[0], pose.z - pt[1]) <= 0.68 and hud_in_plant_p < 0.35:
                    self.plant_zone_nudge_steps += 1
                if self.plant_zone_nudge_steps >= 30:
                    pt = site_c_xz
                nav_goal_xz = pt
                cp_xz = lm["corner_pocket"][cur_site]
                fl_lo, fl_hi = (18, 92) if sc32.agent_key == "kayo" else ((12, 86) if sc32.agent_key == "omen" else (16, 44))
                post_flash_entry_swing = (
                    mkey == "ascent"
                    and cur_site == "A"
                    and fl_lo <= (self._round_step_idx - self._last_flash_throw_step) <= fl_hi
                    and pose.valid
                    and (sc32.agent_key == "phoenix" or pose.x >= -5.6)
                    and 2.2 <= math.hypot(pose.x - cp_xz[0], pose.z - cp_xz[1]) <= 14.5
                )
                nav_look_spec = LookSpec(mode="hold_point", look_at_xz=cp_xz, revision=77) if post_flash_entry_swing else LookSpec(mode="auto")
            else:
                self.post_plant_steps += 1
                cov = intent31.cover_anchor_xz or lm["postplant_cover"][cur_site]
                chk = intent31.watch_choke_xz or lm["watch_choke"][cur_site]
                pt = self.own_planted_pose_xz or intent31.plant_spot_xz or site_c_xz
                molly_blocks_cov = (
                    self._last_molly_target_xz is not None
                    and (self._round_step_idx - self._last_molly_throw_step) <= 150
                    and math.hypot(cov[0] - self._last_molly_target_xz[0], cov[1] - self._last_molly_target_xz[1]) <= 4.60
                    and pose.valid
                    and math.hypot(pose.x - self._last_molly_target_xz[0], pose.z - self._last_molly_target_xz[1]) >= 4.40
                )
                if pose.valid and (math.hypot(pose.x - cov[0], pose.z - cov[1]) <= 1.15 or molly_blocks_cov):
                    self.reached_anchor_once = True
                elif (
                    pose.valid
                    and sc30.ally_alive <= 1
                    and self.own_planted_pose_xz is None
                    and not (mkey == "haven" and cur_site == "A")
                    and (self.layer1_brain.mollied_this_round or (sc32.agent_key in ("phoenix", "sage") and sc32.slot_q_charges == 0) or (sc32.agent_key == "kayo" and sc32.slot_c_charges == 0))
                    and 3.6 <= math.hypot(pose.x - pt[0], pose.z - pt[1]) <= 14.5
                ):
                    self.reached_anchor_once = True
                if self.reached_anchor_once:
                    self.phase = "holding_angle"
                    scan_off = 2.0 * math.sin(self.post_plant_steps * 0.11)
                    brg = bearing_deg_from_vec(chk[0] - pose.x, chk[1] - pose.z, pose.yaw) + scan_off
                    des_p3d = shadow_map.query_3d_preaim_pitch_deg(pose.x, pose.z, brg, chk, explicit_hold_point=True)
                    pkt = self.mouse.track_gaze(wrap_deg(brg - (pose.yaw + inflight_dyaw)), des_p3d - (pitch_deg_exec + inflight_dpitch))
                    yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                    pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                    self.stabilizer.stabilize(0, 0, 0)
                    want_rel = 1 if (self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0) else 0
                    act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, want_rel, 0, int(buy_cmd32), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                        "predicted_action": act11,
                    }
                else:
                    self.phase = "post_plant_reposition"
                    nav_goal_xz = cov
                    nav_look_spec = LookSpec(mode="hold_point", look_at_xz=chk, revision=3)

        elif intent31.role == "defender_hold":
            anc = intent31.cover_anchor_xz or lm["def_primary"][cur_site]
            chk = intent31.watch_choke_xz or lm["watch_choke"][cur_site]
            if mkey == "haven" and cur_site == "C" and sc30.ally_alive <= 1 and (sc32.self_hp_tier <= 1 or self.layer1_brain.healed_this_round):
                anc = (-10.45, 1.15)
                chk = (-3.95, -0.35)
            elif mkey == "haven" and cur_site == "B" and sc30.ally_alive <= 1:
                anc = (0.05, -48.45)
            if pose.valid and math.hypot(pose.x - anc[0], pose.z - anc[1]) <= 1.20:
                self.reached_anchor_once = True
            if not self.reached_anchor_once:
                self.phase = "defender_rotate_to_anchor"
                nav_goal_xz = anc
                nav_look_spec = LookSpec(mode="hold_point", look_at_xz=chk, revision=2) if (pose.valid and math.hypot(pose.x - anc[0], pose.z - anc[1]) <= 12.0) else LookSpec(mode="auto")
            elif mkey != "lotus" or self.hold_scan_step < 220 or (self._round_step_idx - self._last_molly_throw_step) <= 115:
                self.phase = "holding_angle"
                self.hold_scan_step += 1
                scan_off = 2.0 * math.sin(self.hold_scan_step * 0.11)
                brg = bearing_deg_from_vec(chk[0] - pose.x, chk[1] - pose.z, pose.yaw) + scan_off
                des_p3d = shadow_map.query_3d_preaim_pitch_deg(pose.x, pose.z, brg, chk, explicit_hold_point=True)
                pkt = self.mouse.track_gaze(wrap_deg(brg - (pose.yaw + inflight_dyaw)), des_p3d - (pitch_deg_exec + inflight_dpitch))
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                self.stabilizer.stabilize(0, 0, 0)
                want_rel = 1 if (self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0) else 0
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, want_rel, 0, int(buy_cmd32), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                    "predicted_action": act11,
                }
            else:
                self.phase = "defender_active_site_patrol"
                ring = lm["search_rings"][cur_site]
                wp = ring[self.search_ring_idx % len(ring)]
                self.search_steps_on_wp += 1
                if (pose.valid and math.hypot(pose.x - wp[0], pose.z - wp[1]) <= 1.25) or self.search_steps_on_wp >= 45:
                    self.search_ring_idx = (self.search_ring_idx + 1) % len(ring)
                    self.search_steps_on_wp = 0
                    wp = ring[self.search_ring_idx]
                nav_goal_xz = wp
                nav_look_spec = LookSpec(mode="hold_point", look_at_xz=chk, revision=20 + self.search_ring_idx)

        else:  # defender_retake
            near_any_site = (not pose.valid) or any(
                math.hypot(pose.x - s_xy[0], pose.z - s_xy[1]) <= 11.5 for s_xy in lm["site_centers"].values()
            )
            want_defuse = (
                near_any_site
                and (
                    pure_in_defuse
                    or pure_defusing
                    or (
                        mkey == "lotus"
                        and (hud_in_defuse_p >= 0.52 or hud_interacting_p >= 0.52)
                        and (float(int_probs[1]) >= 0.30 or hud_in_defuse_p >= 0.62)
                    )
                )
            )
            if want_defuse:
                self.phase = "defusing"
                self.reacquire_defuse_steps = 0
                if pose.valid and (pure_in_defuse or pure_defusing or hud_in_defuse_p >= 0.70 or hud_interacting_p >= 0.70):
                    self.last_own_defuse_pose_xz = (float(pose.x), float(pose.z))
                hold_bit = 0 if (est_spd > 1.25 and not pure_defusing and hud_interacting_p < 0.50) else 1
                act9, pkt = _interact_watch_choke_packet(hold_bit)
                act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd32), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                    "predicted_action": act11,
                }
            elif self.last_own_defuse_pose_xz is not None and (not pose.valid or math.hypot(pose.x - self.last_own_defuse_pose_xz[0], pose.z - self.last_own_defuse_pose_xz[1]) > 0.50):
                self.phase = "resume_defuse_spot"
                self.reacquire_defuse_steps = 0
                nav_goal_xz = self.last_own_defuse_pose_xz
                nav_look_spec = LookSpec(mode="auto")
                explicit_pitch_override = -15.0
            elif self.last_own_defuse_pose_xz is not None and self.reacquire_defuse_steps < 8:
                self.phase = "reacquire_defuse_prompt"
                self.reacquire_defuse_steps += 1
                pkt = self.mouse.track_gaze(0.0, -16.0 - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                self.stabilizer.stabilize(0, 0, 0)
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, 0, 0, int(buy_cmd32), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                    "predicted_action": act11,
                }
            else:
                if self.last_own_defuse_pose_xz is not None and pose.valid:
                    self.last_own_defuse_pose_xz = None
                    self.reacquire_defuse_steps = 0
                dist_sc = math.hypot(pose.x - site_c_xz[0], pose.z - site_c_xz[1]) if pose.valid else 99.0
                if dist_sc <= (8.8 if mkey == "lotus" else 10.5) and sp_vis_prob >= 0.58 and sp_dist <= (9.8 if mkey == "lotus" else 11.5):
                    self.phase = "visual_spike_approach"
                    des_pitch = -19.0 if sp_dist < 3.4 else -13.0
                    pkt = self.mouse.track_gaze(sp_dyaw - inflight_dyaw, des_pitch - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                    yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                    pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                    raw_f = 1 if abs(sp_dyaw) < 42.0 else 0
                    raw_s = 2 if (abs(sp_dyaw) >= 42.0 and sp_dyaw > 0) else (1 if abs(sp_dyaw) >= 42.0 else 0)
                    raw_m = 1 if sp_dist < 2.3 else 0
                    st_f, st_s, st_m = self.stabilizer.stabilize(raw_f, raw_s, raw_m)
                    act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, 0, 0, 0, 0, int(buy_cmd32), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                        "predicted_action": act11,
                    }
                elif dist_sc <= (9.2 if mkey == "lotus" else 11.2):
                    self.phase = "visual_site_search"
                    ring = lm["search_rings"][cur_site]
                    wp = ring[self.search_ring_idx % len(ring)]
                    self.search_steps_on_wp += 1
                    wp_tol = 1.20 if mkey == "lotus" else 1.15
                    wp_max_steps = 45 if mkey == "lotus" else 82
                    if (pose.valid and math.hypot(pose.x - wp[0], pose.z - wp[1]) <= wp_tol) or self.search_steps_on_wp >= wp_max_steps:
                        self.search_ring_idx += 1
                        self.search_steps_on_wp = 0
                        wp = ring[self.search_ring_idx % len(ring)]
                    nav_goal_xz = wp
                    if mkey != "lotus" and pose.valid and math.hypot(pose.x - wp[0], pose.z - wp[1]) > 2.2:
                        nav_look_spec = LookSpec(mode="auto")
                    else:
                        nav_look_spec = LookSpec(mode="hold_point", look_at_xz=site_c_xz, revision=10 + self.search_ring_idx)
                    explicit_pitch_override = -14.0
                else:
                    self.phase = "retake_rotate"
                    nav_goal_xz = site_c_xz
                    nav_look_spec = LookSpec(mode="auto")

        # Lotus RevolvingDoor Pass-Through Micro-Coordinator
        eff_door_xz = (pose.x, pose.z) if pose.valid else pose_xz
        eff_door_yaw = float(pose.yaw) if pose.valid else (float(self._cur_pose_dict["yaw"]) if self._cur_pose_dict is not None else 180.0)
        door_on, door_wp, door_interact, door_hold_still = self.layer3_door.step(
            mkey, eff_door_xz, nav_goal_xz, in_combat=self.in_combat
        )
        if door_on and door_wp is not None and eff_door_xz is not None:
            self.phase = f"revolving_door_{self.layer3_door.stage}"
            if door_hold_still:
                btn_world = (0.19, 20.45) if self.layer3_door.going_south else (0.19, 21.05)
                brg_b = bearing_deg_from_vec(btn_world[0] - eff_door_xz[0], btn_world[1] - eff_door_xz[1], eff_door_yaw)
                pkt = self.mouse.track_gaze(wrap_deg(brg_b - (eff_door_yaw + inflight_dyaw)), -4.0 - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                self.stabilizer.stabilize(0, 0, 0, interact=door_interact)
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, 0, int(door_interact), int(buy_cmd32), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": "door_interaction", "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                    "predicted_action": act11,
                }
            if not pose.valid:
                brg_w = bearing_deg_from_vec(door_wp[0] - eff_door_xz[0], door_wp[1] - eff_door_xz[1], eff_door_yaw)
                pkt = self.mouse.track_gaze(wrap_deg(brg_w - (eff_door_yaw + inflight_dyaw)), 0.0 - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                st_f, st_s, st_m = self.stabilizer.stabilize(1, 0, 0)
                act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, 0, 0, 0, 0, int(buy_cmd32), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    **_base_meta(), "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": "door_coast_traverse", "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                    "predicted_action": act11,
                }
            nav_goal_xz = door_wp
            nav_look_spec = LookSpec(mode="cruise")

        if not pose.valid:
            pkt = self.mouse._emit(0.0, 0.0)
            act11 = tactical_utility_match_action_11d((0, 0, 0, 4, 4, 0, 0, 0, 0, int(buy_cmd32), 0))
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (0.0, 0.0)
            return act11, {
                **_base_meta(), "pose": pose_dict, "look_deg": (0.0, 0.0), "hid_mouse": (0, 0),
                "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                "layer2_veto_reason": "pose_unlocalized", "layer3_mode": "localization_wait", "utility_cmd": 0, "buy_cmd": int(buy_cmd32),
                "predicted_action": act11,
            }

        # Topological 3D doorway/stair/balcony guidance strictly from ego-pose & public static geometry (0 privilege, 0 runtime A*)
        if not door_on:
            y_ego = shadow_map.query_elevation_m(pose.x, pose.z)
            y_goal = shadow_map.query_elevation_m(nav_goal_xz[0], nav_goal_xz[1])
            if mkey == "lotus":
                if pose.x < -26.8 and nav_goal_xz[0] > -25.0 and 4.5 <= pose.z <= 38.5:
                    nav_goal_xz = (-36.5, 18.5) if (pose.x < -38.2 and pose.z > 15.2) else (
                        (-32.0, 13.7) if pose.z > 14.8 else (-25.2, 13.7)
                    )
                elif pose.x > -26.4 and nav_goal_xz[0] < -28.6 and 4.5 <= pose.z <= 38.5:
                    nav_goal_xz = (-29.2, 13.7)
            elif mkey == "ascent":
                if pose.x > -13.6 and pose.z >= 76.8 and nav_goal_xz[0] < -17.0 and nav_goal_xz[1] >= 78.0:
                    nav_goal_xz = (-15.8, 74.8)
                elif -26.5 <= pose.x <= -14.2 and 73.0 <= pose.z <= 83.8 and nav_goal_xz[0] <= -22.0 and nav_goal_xz[1] >= 86.0:
                    nav_goal_xz = (-29.8, 79.5)
                elif pose.x <= -39.5 and 15.6 <= pose.z <= 38.0 and nav_goal_xz[1] < 15.2:
                    nav_goal_xz = (-41.2, 26.8) if (pose.z >= 25.0 and pose.x < -42.2) else (-41.4, 15.0)
                elif -39.8 <= pose.x <= -26.4 and -5.0 <= pose.z <= 15.8 and y_ego >= 3.20 and (nav_goal_xz[0] >= -26.0 or y_goal <= 2.0):
                    nav_goal_xz = (-29.6, 1.2) if pose.z > 3.2 else (-23.8, 1.2)
                elif -15.0 <= pose.x <= -7.5 and -6.0 <= pose.z <= 21.5 and y_ego <= 0.75 and nav_goal_xz[0] <= -15.8 and nav_goal_xz[1] <= 9.5:
                    nav_goal_xz = (-10.8, 0.4) if not (-1.8 <= pose.z <= 2.0) else (-17.2, 0.4)
                elif -9.0 <= pose.x <= 15.0 and 40.2 <= pose.z <= 60.0 and y_ego <= -0.50 and nav_goal_xz[1] < 39.2:
                    nav_goal_xz = (8.0, 46.2) if (pose.z >= 45.5 and abs(pose.x - 8.0) > 2.2) else (8.0, 37.4)
            elif mkey == "bind":
                if 56.8 <= pose.x <= 86.8 and -14.5 <= pose.z <= -0.5 and (y_ego >= 0.35 or pose.z <= -5.2) and nav_goal_xz[1] >= 0.0:
                    if pose.x < 68.0 and pose.z > -7.8:
                        nav_goal_xz = (66.5, -9.5)
                    elif pose.z <= -3.8 and pose.x < 80.5:
                        nav_goal_xz = (82.2, -5.2)
                    else:
                        nav_goal_xz = (82.2, 1.8)
                elif -4.2 <= nav_goal_xz[0] <= 5.1 and 2.3 <= nav_goal_xz[1] <= 5.7 and (pose.z > 5.8 or pose.z < 2.1):
                    nav_goal_xz = (6.4, 4.0) if pose.x >= -0.5 else (-5.4, 4.0)
                elif -4.5 <= pose.x <= 6.8 and 2.1 <= pose.z <= 14.5 and nav_goal_xz[1] <= 1.8 and -4.5 <= nav_goal_xz[0] <= 5.2:
                    nav_goal_xz = (6.5, 4.0) if (pose.z <= 5.8 and pose.x >= -0.5 and pose.x < 5.6) else (
                        (-5.4, 4.0) if (pose.z <= 5.8 and pose.x < -0.5 and pose.x > -4.8) else (
                            (6.5, 0.6) if pose.x >= -1.5 else (-5.4, 0.6)
                        )
                    )

        # Efferent-copy self-burn/frag keep-out: never walk into our own active Hot Hands / FRAG/ment zone during its 4.5s lifetime!
        if (
            self._last_molly_target_xz is not None
            and (self._round_step_idx - self._last_molly_throw_step) <= 105
            and math.hypot(nav_goal_xz[0] - self._last_molly_target_xz[0], nav_goal_xz[1] - self._last_molly_target_xz[1]) < 3.95
            and math.hypot(pose.x - self._last_molly_target_xz[0], pose.z - self._last_molly_target_xz[1]) >= 3.85
        ):
            nav_goal_xz = (float(pose.x), float(pose.z))

        goal_changed = self._set_goal_and_look(nav_goal_xz[0], nav_goal_xz[1], nav_look_spec)
        p_np = np.array([pose.x, pose.z], dtype=np.float32)
        g_np = np.array([self._goal_xz[0], self._goal_xz[1]], dtype=np.float32)
        distance = float(np.linalg.norm(g_np - p_np))

        if goal_changed and self._look_spec.mode == "auto" and 0.48 < distance <= 2.50:
            brg_g = bearing_deg_from_vec(float(g_np[0] - p_np[0]), float(g_np[1] - p_np[1]), pose.yaw)
            if abs(wrap_deg(brg_g - pose.yaw)) >= 32.0:
                self._short_hold_yaw = float(pose.yaw)

        self._pose_hist.append(p_np.copy())
        if len(self._pose_hist) > 6:
            self._pose_hist.pop(0)
        if prev8[0] != 0 or prev8[1] != 0:
            self._move_streak += 1
        else:
            self._move_streak = 0
        recent_disp = float(np.linalg.norm(p_np - self._pose_hist[0])) if len(self._pose_hist) >= 5 else 0.5
        move_streak_norm = min(self._move_streak / 6.0, 1.0)
        snag_pressure = (max(0.0, 0.12 - recent_disp) / 0.12) if (self._move_streak >= 4 and len(self._pose_hist) >= 5) else 0.0

        qs, qn, qm, clear_prob, jump_ledge_prob = self._query_universal_subgoals(
            mkey, pose.x, pose.z, self._goal_xz[0], self._goal_xz[1], cache_tol_m=(0.48 if is_realtime else 0.22)
        )
        if door_on:
            qs = qn = qm = g_np

        tight_corner_slow = (self._move_streak >= 4 and len(self._pose_hist) >= 5 and recent_disp < 0.20)
        long_spike_sprint = (sc30.side == "attacker" and sc30.spike_status == "friendly_spike_dropped" and distance > 14.0)
        use_pie = bool(
            self.enable_shadow_pie
            and not door_on
            and not long_spike_sprint
            and sc30.phase != "buy_phase"
            and self._look_spec.mode == "auto"
            and self._short_hold_yaw is None
            and snag_pressure < 0.25
            and not tight_corner_slow
        )
        rem2 = self._round_step_idx % 2
        if is_realtime and rem2 == 1 and self._round_step_idx > 2 and self._cached_pie_info is not None:
            pie_info = self._cached_pie_info if use_pie else {"pie_active": False, "pie_look_xz": None, "qs_shifted": qs, "recommend_slow_slice": False}
        else:
            pie_info = shadow_map.query_blind_corner_pie_slice(
                pose.x, pose.z, pose.yaw, qs, qn, qm, g_np,
                is_first_step=(self._round_step_idx <= 2),
                enable_pie=use_pie,
            )
            self._cached_pie_info = pie_info
        qs_eff = pie_info["qs_shifted"]
        active_look = LookSpec(mode="hold_point", look_at_xz=pie_info["pie_look_xz"], revision=9001) if (pie_info["pie_active"] and pie_info["pie_look_xz"] is not None) else self._look_spec

        posture_id, look_target_np, look_yaw_deg = compute_public_look_intent(
            pose.x, pose.z, pose.yaw, qs_eff, qn, qm, g_np, clear_prob, active_look,
            prev_posture=self._posture,
            short_hold_yaw_deg=self._short_hold_yaw,
        )
        self._posture = posture_id

        vault_on, jump_bit, vault_mod, vault_yaw = self.layer3_jump.step(
            mkey, (pose.x, pose.z), pose.yaw, qs_eff, g_np, shadow_map, jump_ledge_prob, snag_pressure=snag_pressure
        )
        if vault_on and vault_yaw is not None:
            self.phase = "window_sill_jump_vault"
            look_yaw_deg = vault_yaw

        ego = egocentric_v23_features_np(
            pose.x, pose.z, pose.yaw, pose.confidence, qs_eff, qn, qm, g_np,
            clear_prob, look_yaw_deg, posture_id, obs11_safe.dt, move_streak_norm, snag_pressure,
        )
        rel_targets = np.stack([qs_eff - p_np, qn - p_np, qm - p_np, g_np - p_np, look_target_np - p_np], axis=0).astype(np.float32)
        prev_oh_dim = sum(ACTION_SIZES)
        packed = np.zeros(48 + prev_oh_dim, dtype=np.float32)
        packed[:36] = ego
        packed[36:46] = rel_targets.reshape(-1)
        packed[46] = distance
        packed[47] = float(obs11_safe.dt)
        off = 48
        eff_prev8 = (int(prev8[0]), int(prev8[1]), int(prev8[2]), int(prev8[3]), 4, 0, 0, 0)
        for j, n in enumerate(ACTION_SIZES):
            packed[off + min(max(int(eff_prev8[j]), 0), n - 1)] = 1.0
            off += n

        if is_realtime and rem2 == 1 and not goal_changed and distance > 1.35 and snag_pressure < 0.20 and self.nav_memory is not None:
            raw_nav_act = list(self._cached_raw_nav_act)
        else:
            with torch.no_grad():
                rgb_n_t = torch.from_numpy(rgb_clean10).to(self.device).permute(2, 0, 1)[None, None]
                mm_n_t = torch.from_numpy(clean_mm).to(self.device).permute(2, 0, 1)[None, None]
                pk_t = torch.from_numpy(packed).to(self.device)
                _, act_t, self.nav_memory, _ = self.model.nav_v23.forward_sequence(
                    rgb_n_t,
                    mm_n_t,
                    pk_t[:36].view(1, 1, 36),
                    pk_t[36:46].view(1, 1, 5, 2),
                    pk_t[46:47].view(1, 1),
                    None,
                    pk_t[47:48].view(1, 1, 1),
                    state=self.nav_memory,
                    prev_onehot=pk_t[48:].view(1, 1, prev_oh_dim),
                )
                raw_nav_act = act_t[0, 0].detach().cpu().tolist()
            self._cached_raw_nav_act = raw_nav_act

        in_solo_clutch_entry = (
            intent31.role == "attacker"
            and sc30.phase == "round_active"
            and not self.spike_planted_latched
            and not self.has_ally_this_round
            and sc30.spike_status == "carrying_spike"
            and (6.5 <= dist_obj <= 17.5)
        )
        fl_lo_s, fl_hi_s = (22, 50) if sc32.agent_key == "kayo" else (16, 44)
        post_flash_sprint = (
            mkey == "ascent"
            and cur_site == "A"
            and intent31.role == "attacker"
            and not self.spike_planted_latched
            and fl_lo_s <= (self._round_step_idx - self._last_flash_throw_step) <= fl_hi_s
        )
        raw_mod = 0 if (long_spike_sprint or post_flash_sprint) else (
            1 if (
                (pie_info["recommend_slow_slice"] and raw_nav_act[2] == 0 and distance > 1.8)
                or in_solo_clutch_entry
                or (vit_np[6] > 0.45 and intent31.role == "attacker" and not self.spike_planted_latched)
            ) else int(raw_nav_act[2])
        )

        if vault_on:
            st_f, st_s, st_m = 1, 0, 2
            self.stabilizer.cur_fwd, self.stabilizer.cur_stf = 1, 0
            self.stabilizer.crouch_active = True
            self.stabilizer.crouch_hold_steps = 1
        elif distance <= 0.4586:
            st_f, st_s, st_m = 0, 0, 0
            self.stabilizer.stabilize(0, 0, 0)
        else:
            st_f, st_s, st_m = self.stabilizer.stabilize(raw_nav_act[0], raw_nav_act[1], raw_mod)

        if explicit_pitch_override is not None:
            des_pitch_3d = float(explicit_pitch_override)
        else:
            des_pitch_3d = shadow_map.query_3d_preaim_pitch_deg(
                pose.x,
                pose.z,
                float(look_yaw_deg),
                look_target_np,
                explicit_hold_point=(active_look.mode == "hold_point"),
            )

        if distance <= 0.4586 and not vault_on and explicit_pitch_override is None:
            pkt = self.mouse._emit(0.0, 0.0)
        else:
            yaw_err = wrap_deg(float(look_yaw_deg) - (float(pose.yaw) + inflight_dyaw))
            pitch_err = des_pitch_3d - (pitch_deg_exec + inflight_dpitch)
            pkt = self.mouse.track_gaze(yaw_err, pitch_err, fast_slice=bool(pie_info["pie_active"] or vault_on))

        yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
        pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
        act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, int(jump_bit), 0, 0, 0, int(buy_cmd32), 0))
        self._last_submitted_act11 = act11
        self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)

        return act11, {
            **_base_meta(),
            "pose": pose_dict,
            "goal": {"x": self._goal_xz[0], "z": self._goal_xz[1]},
            "subgoal_step": qs_eff.tolist(),
            "subgoal_near": qn.tolist(),
            "subgoal_mid": qm.tolist(),
            "clear_prob": round(clear_prob, 4),
            "jump_ledge_prob": round(jump_ledge_prob, 4),
            "target_3d_pitch_deg": round(des_pitch_3d, 3),
            "pie_active": bool(pie_info["pie_active"]),
            "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg),
            "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
            "reflex_dodge_active": False,
            "tactical_active": False,
            "enemy_prob": round(pres_prob, 4),
            "under_fire": under_fire_now,
            "layer1_macro_tag": macro_tag,
            "layer1_utility_intent": AGENT_UTILITY_INTENT_NAMES_V32[l1_util_idx],
            "layer2_veto_reason": l2_veto_reason,
            "layer3_mode": self.phase,
            "utility_cmd": 0,
            "buy_cmd": int(buy_cmd32),
            "macro32_state": macro88 if stochastic else None,
            "macro32_logp": macro_logp,
            "macro32_value": macro_val,
            "predicted_action": act11,
        }


SmoothFourAgentRealtimeClientV32 = SmoothUtilityMatchRealtimeClientV30
audit_trajectory_smoothness_v32 = audit_trajectory_smoothness_v30


def save_hierarchical_v32_checkpoint(
    path: str | Path,
    model: HierarchicalAutonomousFourAgentMultimapPolicyV32,
    v23_base_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V32_SCHEMA,
        "observation": FOUR_AGENT_OBS_VERSION,
        "hud": HUD,
        "maps": list(MAP_NAMES_V31),
        "agents": list(AGENT_NAMES_V32),
        "seed": int(model.seed),
        "v23_base": v23_base_dict,
        "combat_net": {k: v.detach().cpu() for k, v in model.combat_net.state_dict().items()},
        "round_net": {k: v.detach().cpu() for k, v in model.round_net.state_dict().items()},
        "duel_ac": {k: v.detach().cpu() for k, v in model.duel_ac.state_dict().items()},
        "match_hud_net": {k: v.detach().cpu() for k, v in model.v29.match_hud_net.state_dict().items()},
        "commander_net": {k: v.detach().cpu() for k, v in model.v29.commander_net.state_dict().items()},
        "utility_hud_net": {k: v.detach().cpu() for k, v in model.v30.utility_hud_net.state_dict().items()},
        "visual_utility_net": {k: v.detach().cpu() for k, v in model.v30.visual_utility_net.state_dict().items()},
        "utility_commander_net": {k: v.detach().cpu() for k, v in model.v30.utility_commander_net.state_dict().items()},
        "map_recognition_net": {k: v.detach().cpu() for k, v in model.map_recognition_net.state_dict().items()},
        "universal_subgoal_net": {k: v.detach().cpu() for k, v in model.universal_subgoal_net.state_dict().items()},
        "multimap_commander_net": {k: v.detach().cpu() for k, v in model.v31.multimap_commander_net.state_dict().items()},
        "multimap_combat_net": {k: v.detach().cpu() for k, v in model.multimap_combat_net.state_dict().items()},
        "four_agent_hud_net": {k: v.detach().cpu() for k, v in model.four_agent_hud_net.state_dict().items()},
        "four_agent_hud_trained": bool(getattr(model, "four_agent_hud_trained", True)),
        "four_agent_commander_net": {k: v.detach().cpu() for k, v in model.four_agent_commander_net.state_dict().items()},
        "public_static_maps_v31": {
            **{f"{k}_static_6ch": torch.from_numpy(model.static_lib.static_6ch[k].astype(np.float16)) for k in MAP_NAMES_V31},
            **{f"{k}_elev_m": torch.from_numpy(model.static_lib.elev_m[k].astype(np.float16)) for k in MAP_NAMES_V31},
            **{
                f"{k}_bounds_meta": torch.tensor([*model.static_lib.bounds[k], model.static_lib.med_y[k]], dtype=torch.float32)
                for k in MAP_NAMES_V31
            },
        },
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_v32_from_v31_checkpoint(
    v31_ckpt_path: str | Path,
    static_npz_path: str | Path | None = None,
    device: str = "cpu",
    seed: int = 721223,
) -> tuple[HierarchicalAutonomousFourAgentMultimapPolicyV32, dict]:
    saved = torch.load(v31_ckpt_path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V31_SCHEMA:
        raise ValueError(f"Expected {HIER_V31_SCHEMA}, got {saved.get('schema')}")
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
    pol30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=int(saved["seed"]))
    pol30.utility_hud_net.load_state_dict(saved["utility_hud_net"], strict=True)
    pol30.visual_utility_net.load_state_dict(saved["visual_utility_net"], strict=True)
    pol30.utility_commander_net.load_state_dict(saved["utility_commander_net"], strict=True)

    if static_npz_path is not None:
        static_lib = PublicStaticMultimapLibraryV31(static_npz_path)
    elif "public_static_maps_v31" in saved:
        emb_dict = {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in saved["public_static_maps_v31"].items()}
        static_lib = PublicStaticMultimapLibraryV31(emb_dict)
    else:
        static_lib = PublicStaticMultimapLibraryV31()

    pol31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=static_lib, seed=int(saved["seed"]))
    pol31.map_recognition_net.load_state_dict(saved["map_recognition_net"], strict=True)
    pol31.universal_subgoal_net.load_state_dict(saved["universal_subgoal_net"], strict=True)
    pol31.multimap_commander_net.load_state_dict(saved["multimap_commander_net"], strict=True)
    pol31.multimap_combat_net.load_state_dict(saved.get("multimap_combat_net", saved["combat_net"]), strict=True)

    model32 = HierarchicalAutonomousFourAgentMultimapPolicyV32(pol31, seed=seed)
    model32.to(device).eval()
    return model32, vb


def load_hierarchical_v32_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
    static_npz_path: str | Path | None = None,
) -> HierarchicalAutonomousFourAgentMultimapPolicyV32:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v32 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V32_SCHEMA or saved.get("observation") != FOUR_AGENT_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v32 4-agent multimap checkpoint protocol")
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
    pol30 = HierarchicalAutonomousUtilityMatchPolicyV30(pol29, seed=int(saved["seed"]))
    pol30.utility_hud_net.load_state_dict(saved["utility_hud_net"], strict=True)
    pol30.visual_utility_net.load_state_dict(saved["visual_utility_net"], strict=True)
    pol30.utility_commander_net.load_state_dict(saved["utility_commander_net"], strict=True)

    if static_npz_path is not None:
        static_lib = PublicStaticMultimapLibraryV31(static_npz_path)
    elif "public_static_maps_v31" in saved:
        emb_dict = {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in saved["public_static_maps_v31"].items()}
        static_lib = PublicStaticMultimapLibraryV31(emb_dict)
    else:
        static_lib = PublicStaticMultimapLibraryV31()

    pol31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=static_lib, seed=int(saved["seed"]))
    pol31.map_recognition_net.load_state_dict(saved["map_recognition_net"], strict=True)
    pol31.universal_subgoal_net.load_state_dict(saved["universal_subgoal_net"], strict=True)
    pol31.multimap_commander_net.load_state_dict(saved["multimap_commander_net"], strict=True)
    pol31.multimap_combat_net.load_state_dict(saved.get("multimap_combat_net", saved["combat_net"]), strict=True)

    model32 = HierarchicalAutonomousFourAgentMultimapPolicyV32(pol31, seed=int(saved["seed"]))
    model32.four_agent_hud_net.load_state_dict(saved["four_agent_hud_net"], strict=True)
    model32.four_agent_hud_trained = bool(saved.get("four_agent_hud_trained", True))
    model32.four_agent_commander_net.load_state_dict(saved["four_agent_commander_net"], strict=True)
    model32.requires_grad_(False)
    model32.to(device).eval()
    return model32
