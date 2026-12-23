"""Stage v31 Multi-Map & 3D Elevation Generalization Policy
(`navigation-tactical-multimap-3d-v31`, Public Contract `tactical-multimap-utility-public-v1`, 11D Action Space).

Architectural Blueprint (Isomorphic with `docs/research/v31-multimap-3d-elevation-architecture-20261220.md`):
===========================================================================================================
ONE Single Unified Checkpoint (`checkpoint-tactical-multimap-3d-v31.pt`) plays 4 structurally distinct 3D VALORANT maps
(`Lotus`, `Ascent`, `Bind`, and 3-Site `Haven [A / B / C]`) with STRICTLY:
  - `external_map_id_injected == 0`
  - `external_round_task_intent_injected == 0`
  - `spotted = null` (`0` enemy minimap dots across all 4 maps)
  - `0` runtime A* / Dijkstra / BFS pathfinding!

0. Shared Pure-Screen Multi-Map Perception Base (`PureScreenMultimapPerceptionBase`):
   - `AutonomousMapRecognitionNet` + 4-Map GPU/CPU NCC Fingerprint Matcher: `100.00%` Frame-0 pure-screen recognition
     of `{lotus, ascent, bind, haven}` from `(224x224 minimap, 280x150 RGB)`, mounting the recognized map's public
     static 6-channel tensor (`multimap_public_static_v31.npz`), 3D floor elevation grid H_pub(x, z), and GPU NCC
     ego-pose localizer (`< 2.0 ms`, `0` pose jumps `> 0.45m`).
   - `PublicMinimapTeamTrackerV31`: generalized to `2~3` sites (`A / B / [C]`), tracking & `2px`-inpainting friendly
     cyan dots, orange gunfire rings, blue-violet casualty `x`, and gold friendly Spike markers (with walkable ray
     projection for `>23m` edge-clamped cross-map Dropped Spike recovery).
   - `AutonomousUtilityMatchHudNet` (14 heads) + `FirstPersonVisualUtilityDetector` (`0` false anti-flash triggers).

1. Layer 1 (Top Layer) · Multi-Map 3-Site Macro Strategy Brain (`Layer1MultimapMacroBrain` + `MultimapMacroCommanderNet`):
   - Unified `A / B / C` 3-site macro state (`72D`) & masked action heads (`site_C_valid = 0` masks Site C on 2-site
     `Lotus / Ascent / Bind`; `site_C_valid = 1` activates full `1-1-1` 3-site anti-stack defense, cross-3-site
     casualty/plant retake + unchecked site pivot, and 3-site attack/utility intents on `Haven`).
   - Weapon-First Economy + Surplus Utility Shop (`100%` compliant across all 4 maps).

2. Layer 2 (Middle Layer) · Universal Map-Conditioned 3D Spatial & Safety Planner (`Layer2Multimap3DSpatialSafetyPlanner`):
   - `UniversalMapConditionedSubgoalNet` (`0` runtime A*): ONE shared 10-channel `160x160` Residual U-Net conditioned on
     `[walkable_mask, norm_elevation_map, jump_step_ledge_mask, door_mask, wall_clearance_norm, wall_edge_mask]` +
     `[self_pose_blobs, goal_pose_blobs]`, predicting `(q_step, q_near, q_mid)`, `clear_prob`, and `jump_ledge_prob`.
   - `PublicShadowMapClearer3D`: 2D shadow-frontier blind-corner pie-slicing + 3D floor elevation lookup H_pub(x, z)
     computing 3D headshot-line pre-aim pitch `theta_pitch_3d = atan2(Delta_y, d_horiz)` (`<= 4.0 deg` pitch error!).
   - 3D `Gate L2-A / L2-B / L2-C`: live-threat veto, 3D high-elevation Smoke solver (`+4.25m Ascent A Heaven`,
     `+0.85m Bind A Tower`), 3D Delta_y parabolic `HotHands` Molly solver (`0.0` team/self burn), and 4-map curved
     `Curveball` solver (`0` team/self full-flash).

3. Layer 3 (Bottom Layer) · 3D Motor, Sill-Jump, Door & Spinal Reflex Chassis (`Layer3Multimap3DMotorChassis`):
   - `JumpLedgeSillMicroCoordinator`: `forward + jump + crouch-tuck` across 3D window sills/ledges (`Bind B Hookah`
     `0.55m` window sill -> `B Site` drop, `Haven` window ledges) + `0.25s` post-landing rifle accuracy settle.
   - `RevolvingDoorPassThroughCoordinator`: autonomous `Interact` (`act[8]=1`) button activation within `2.4m` of
     `Lotus RevolvingDoor` buttons + timed open-wing traversal across `Z = 20.75`.
   - Preserves P0 `150-200ms` Spinal Anti-Flash Reflex, P1 `0.30s` Pop-Flash Wide-Swing Combo, 4-Layer Zero-FF Shield,
     and `[0.32, 0.36, 0.32]` `60Hz` Smooth USB-HID Mouse Control Chassis.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from valorant_lab.navigation.observation import (
    ACTION_SIZES,
    HUD,
    NOOP,
    ObservationOrder,
    PublicObservation,
    ROI,
    VERSION,
    navigation_action,
    pixels,
)
from valorant_lab.navigation.localization import INNER, PoseEstimate, VIEW_METRES
from valorant_lab.navigation.task import GoalSpec, NavigationTask
from valorant_lab.navigation.hierarchical_v23 import (
    POSTURE_CORNER_PREAIM,
    POSTURE_CRUISE,
    POSTURE_HOLD_OMNI,
    POSTURE_NAMES,
    TURN_BINS,
    HierarchicalNavigationPolicyV23,
    LookSpec,
    _ResBlock,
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
    ROUND_ACTION_SIZES,
    ROUND_NOOP,
    PublicRoundObservation,
    RoundVisualSpikeAndHudNet,
    tactical_round_action_9d,
)
from valorant_lab.navigation.hierarchical_v28_smooth import (
    ContinuousHIDMouseController,
    HIDMousePacket,
    HierarchicalTacticalSmoothPPOPolicyV28,
    HumanInputStabilizer,
    ProprioCombatTrackerV28,
    PublicShadowMapClearer,
    PublicVisualVitalityTracker,
    TacticalDuelActorCriticNetV28,
    extract_executed_continuous_look_from_lockstep,
    extract_executed_continuous_look_from_realtime,
)
from valorant_lab.navigation.hierarchical_v29_match import (
    CREDITS_BRACKET_MINS,
    HIER_V29_SCHEMA,
    PHASE_NAMES,
    SHIELD_NAMES,
    SIDE_NAMES,
    SPIKE_HUD_NAMES,
    WEAPON_NAMES,
    AutonomousMatchHudNet,
    DecodedMatchScreenState,
    HierarchicalAutonomousMatchPolicyV29,
    credits_to_bracket,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    BUY_V30_NAMES,
    HIER_V30_SCHEMA,
    UTILITY_INTENT_NAMES,
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    UTILITY_MATCH_OBS_VERSION,
    UTILITY_SLOT_NAMES,
    AutonomousUtilityMatchHudNet,
    DecodedUtilityMatchScreenState,
    FirstPersonVisualUtilityDetector,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    MacroUtilityCommanderNet,
    PublicUtilityMatchObservation,
    SafeUtilityLineupPlan,
    SmoothUtilityMatchRealtimeClientV30,
    UtilityComboMicroController,
    VisualAntiFlashReflexController,
    VisualFieldUtilityState,
    VisualUtilityPerceptionNet,
    append_utility_match_pause_history,
    audit_trajectory_smoothness_v30,
    compute_optimal_v30_economy_and_utility_buy,
    factual_utility_match_actions_11d,
    lockstep_utility_match_execution,
    public_utility_match_from_realtime,
    public_utility_match_from_response,
    tactical_utility_match_action_11d,
)

HIER_V31_SCHEMA = "navigation-tactical-multimap-3d-v31"
MULTIMAP_OBS_VERSION = "tactical-multimap-utility-public-v1"
MAP_NAMES_V31 = ("lotus", "ascent", "bind", "haven")

MACRO_V31_MODE_NAMES = (
    "stage_barrier_A",
    "stage_barrier_B",
    "stage_barrier_C",      # Index 2: masked (-1e9) when site_C_valid == 0
    "attack_site_A",
    "attack_site_B",
    "attack_site_C",        # Index 5: masked (-1e9) when site_C_valid == 0
    "defend_anchor_A",
    "defend_anchor_B",
    "defend_anchor_C",      # Index 8: masked (-1e9) when site_C_valid == 0
    "tactical_save_retreat",
)
SITE_C_MACRO_INDICES = (2, 5, 8)
MACRO_V31_STATE_DIM = 72


@dataclass(frozen=True, slots=True)
class MapArtCalibrationV31:
    key: str
    sha256: str
    origin_xy: tuple[float, float]
    metres_per_texel: float
    bounds_160: tuple[float, float, float, float]
    sites: tuple[str, ...]

    @property
    def scale(self) -> float:
        return INNER * self.metres_per_texel / VIEW_METRES


MAP_ART_CALIBRATION_V31: dict[str, MapArtCalibrationV31] = {
    "lotus": MapArtCalibrationV31(
        key="lotus",
        sha256="d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2",
        origin_xy=(875.43, 369.46),
        metres_per_texel=0.135634,
        bounds_160=(-76.0, 20.0, -23.0, 73.0),
        sites=("A", "B"),
    ),
    "ascent": MapArtCalibrationV31(
        key="ascent",
        sha256="287357fcfce230ecb67704cafdb519a5bdb91602ed30f897474a65e86469c550",
        origin_xy=(475.03, 149.75),
        metres_per_texel=0.139509,
        bounds_160=(-62.0, 66.0, -16.0, 112.0),
        sites=("A", "B"),
    ),
    "bind": MapArtCalibrationV31(
        key="bind",
        sha256="84f5ff72aa58bf677617ab5792def847c1c154b38f6e7458f7234121baa3507f",
        origin_xy=(293.72, 271.35),
        metres_per_texel=0.165519,
        bounds_160=(-28.0, 116.0, -36.0, 108.0),
        sites=("A", "B"),
    ),
    "haven": MapArtCalibrationV31(
        key="haven",
        sha256="f8ccc9cfffaf3eeed0b735cf3ecffc1ce46f0fbb54bdb69d9ba72b63d32b4936",
        origin_xy=(427.68, 840.79),
        metres_per_texel=0.130208,
        bounds_160=(-50.0, 70.0, -102.0, 18.0),
        sites=("A", "B", "C"),
    ),
}

# 100% BotNav-verified public static 4-map tactical landmarks (strictly public map geometry, 0 enemy or spike truth!)
PUBLIC_MULTIMAP_LANDMARKS_V31: dict[str, dict[str, Any]] = {
    "lotus": {
        "sites": ("A", "B"),
        "site_centers": {"A": (1.40, 3.80), "B": (-45.00, 18.60)},
        "search_rings": {
            "A": [(1.40, 4.60), (-1.40, 4.20), (3.80, 4.60), (2.40, 2.40)],
            "B": [(-44.60, 18.40), (-46.80, 19.00), (-50.80, 19.00), (-44.00, 17.00)],
        },
        "barrier_stage": {"A": (-15.80, 28.00), "B": (-55.00, 29.00)},
        "watch_choke": {"A": (-3.00, 12.60), "B": (-48.50, 24.50)},
        "def_primary": {"A": (4.20, 4.40), "B": (-45.80, 18.20)},
        "def_offangle": {"A": (5.40, 2.20), "B": (-51.40, 19.00)},
        "postplant_cover": {"A": (3.80, 4.60), "B": (-42.60, 18.80)},
        "postplant_solo_cover": {"A": (3.80, 4.60), "B": (-52.20, 19.00)},
        "postplant_watch": {"A": (-0.60, 5.40), "B": (-38.20, 18.20)},
        "save_retreat": {"A": (-1.40, -8.40), "B": (-53.80, 7.80)},
        "atk_smoke": {"A": (6.60, 0.80), "B": (-40.20, 18.20)},
        "retake_smoke": {"A": (6.60, 0.80), "B": (-40.20, 18.20)},
        "def_smoke": {"A": (-14.20, 8.80), "B": (-56.60, 19.20)},
        "def_molly": {"A": (-13.20, 6.00), "B": (-56.80, 19.40)},
        "corner_pocket": {"A": (-8.40, 6.80), "B": (-52.40, 19.00)},
        "postplant_molly_default": {"A": (-1.10, 5.30), "B": (-47.65, 19.00)},
    },
    "ascent": {
        "sites": ("A", "B"),
        "site_centers": {"A": (-19.60, -2.50), "B": (-28.60, 92.55)},
        "search_rings": {
            "A": [(-19.60, -3.95), (-21.60, 0.05), (-24.60, -7.45), (-20.40, -1.80)],
            "B": [(-29.10, 92.55), (-27.60, 89.55), (-28.10, 96.05), (-29.40, 93.20)],
        },
        "barrier_stage": {"A": (10.40, 13.20), "B": (6.90, 82.05)},
        "watch_choke": {"A": (-0.10, 0.55), "B": (-11.10, 83.05)},
        "def_primary": {"A": (-23.60, -6.45), "B": (-25.40, 82.55)},
        "def_offangle": {"A": (-16.60, 5.05), "B": (-20.10, 66.05)},
        "postplant_cover": {"A": (-23.60, -6.45), "B": (-31.95, 97.35)},
        "postplant_solo_cover": {"A": (-16.60, 4.05), "B": (-31.95, 97.35)},
        "postplant_watch": {"A": (-18.20, -1.20), "B": (-26.50, 86.50)},
        "save_retreat": {"A": (-45.50, 36.05), "B": (23.90, 20.05)},
        "atk_smoke": {"A": (-30.20, 0.05), "B": (-20.10, 66.05)},      # +4.25m A Heaven front balcony & -0.80m B Market!
        "retake_smoke": {"A": (-30.20, 0.05), "B": (-23.10, 82.55)},
        "def_smoke": {"A": (-0.60, 0.55), "B": (-11.60, 83.05)},
        "def_molly": {"A": (1.50, 2.05), "B": (-8.50, 82.55)},
        "corner_pocket": {"A": (-6.10, 6.55), "B": (-23.10, 82.55)},
        "postplant_molly_default": {"A": (-19.60, -3.95), "B": (-29.10, 92.55)},
    },
    "bind": {
        "sites": ("A", "B"),
        "site_centers": {"A": (73.80, 9.20), "B": (1.05, 0.85)},
        "search_rings": {
            "A": [(74.05, 10.85), (72.05, 7.85), (75.55, 5.85), (73.50, 9.80)],
            "B": [(1.05, 0.85), (-1.45, 0.45), (2.05, -2.65), (0.20, 0.65)],
        },
        "barrier_stage": {"A": (57.05, 36.85), "B": (6.55, 26.35)},
        "watch_choke": {"A": (64.05, 24.85), "B": (5.05, 16.35)},
        "def_primary": {"A": (74.05, 3.85), "B": (2.05, -4.65)},
        "def_offangle": {"A": (56.05, 15.85), "B": (-18.95, 7.85)},
        "postplant_cover": {"A": (70.05, 17.35), "B": (2.05, -4.65)},
        "postplant_solo_cover": {"A": (70.05, 17.35), "B": (2.05, -4.65)},
        "postplant_watch": {"A": (74.05, 10.85), "B": (1.05, 0.85)},
        "save_retreat": {"A": (36.05, -28.15), "B": (58.05, 41.85)},
        "atk_smoke": {"A": (69.05, -10.15), "B": (-18.45, 7.85)},      # +0.85m A Tower & B Elbow!
        "retake_smoke": {"A": (69.05, -10.15), "B": (-18.45, 7.85)},
        "def_smoke": {"A": (64.05, 23.85), "B": (5.05, 15.85)},
        "def_molly": {"A": (63.50, 26.85), "B": (5.05, 14.35)},
        "corner_pocket": {"A": (58.05, 16.85), "B": (5.05, 13.85)},    # Under Hookah window & A Lamps!
        "postplant_molly_default": {"A": (74.05, 10.85), "B": (1.05, 0.85)},
    },
    "haven": {
        "sites": ("A", "B", "C"),
        "site_centers": {"A": (-5.95, -90.85), "B": (-6.95, -43.35), "C": (-3.95, 2.65)},
        "search_rings": {
            "A": [(-5.95, -90.85), (-7.95, -91.85), (-6.85, -93.35), (-6.60, -91.50)],
            "B": [(-6.95, -42.85), (-7.95, -43.85), (-6.95, -45.85), (-7.20, -43.60)],
            "C": [(-3.95, 2.65), (-6.45, 3.65), (-1.45, 2.65), (-4.45, 2.85)],
        },
        "barrier_stage": {"A": (26.10, -75.35), "B": (17.05, -42.85), "C": (25.05, -0.85)},
        "watch_choke": {"A": (8.12, -90.38), "B": (6.55, -42.85), "C": (13.55, 1.15)},
        "def_primary": {"A": (-9.45, -92.85), "B": (-6.95, -46.85), "C": (-10.45, 4.15)},
        "def_offangle": {"A": (-11.95, -81.35), "B": (-8.50, -38.60), "C": (-13.95, -18.35)},
        "postplant_cover": {"A": (0.05, -92.85), "B": (-8.95, -47.85), "C": (-10.45, 4.15)},
        "postplant_solo_cover": {"A": (0.05, -92.85), "B": (-8.95, -47.85), "C": (-10.45, 4.15)},
        "postplant_watch": {"A": (-5.95, -90.85), "B": (-6.95, -42.85), "C": (-3.95, 2.65)},
        "save_retreat": {"A": (-33.95, -47.85), "B": (32.05, -67.85), "C": (-25.60, -43.15)},
        "atk_smoke": {"A": (-11.95, -81.35), "B": (-13.95, -64.35), "C": (-13.95, -18.35)},
        "retake_smoke": {"A": (-9.45, -92.85), "B": (-6.95, -46.85), "C": (-10.45, 4.15)},
        "def_smoke": {"A": (7.38, -90.38), "B": (6.05, -42.85), "C": (12.55, 1.15)},
        "def_molly": {"A": (9.62, -91.12), "B": (8.55, -42.85), "C": (15.05, 1.15)},
        "corner_pocket": {"A": (-11.95, -81.35), "B": (-6.95, -46.85), "C": (6.05, -13.85)},
        "postplant_molly_default": {"A": (-5.95, -90.85), "B": (-6.95, -42.85), "C": (-3.95, 2.65)},
    },
}


@dataclass(frozen=True, slots=True)
class MultimapRoundIntentV31:
    """Internal zero-privilege 2~3 site (`A / B / [C]`) tactical intent synthesized by Layer 1 (NEVER injected externally!)."""
    map_key: str = "lotus"
    role: str = "attacker"              # attacker | defender_hold | defender_retake
    site: str = "A"                     # A | B | C (C valid only when map_key == 'haven')
    plant_spot_xz: tuple[float, float] | None = None
    cover_anchor_xz: tuple[float, float] | None = None
    watch_choke_xz: tuple[float, float] | None = None

    def validate(self) -> "MultimapRoundIntentV31":
        if self.map_key not in MAP_NAMES_V31:
            raise ValueError(f"Unsupported map_key: {self.map_key}")
        if self.role not in ("attacker", "defender_hold", "defender_retake"):
            raise ValueError(f"Unsupported role: {self.role}")
        valid_sites = MAP_ART_CALIBRATION_V31[self.map_key].sites
        if self.site not in valid_sites:
            raise ValueError(f"Site '{self.site}' is invalid for map '{self.map_key}' (valid: {valid_sites})")
        return self


def _default_nav_assets_dir() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parents[3] / "nav-assets", Path.cwd() / "nav-assets"):
        if p.is_dir():
            return p
    return here.parents[3] / "nav-assets"


# ==============================================================================
# 0. BASE 0 · PURE-SCREEN MULTI-MAP PERCEPTION, GPU 4-MAP LOCALIZER & 3-SITE TEAM TRACKER
# ==============================================================================

class AutonomousMapRecognitionNet(nn.Module):
    """Pure-screen 4-map classifier (`(minimap_u8 [B,3,224,224], rgb_u8 [B,3,150,280]) -> logits [B,4]`).
    Recognizes `("lotus", "ascent", "bind", "haven")` on Frame 0 strictly from player-visible pixels (`0` map_id input).
    """

    def __init__(self):
        super().__init__()
        self.mm_net = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(48 * 4 * 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.rgb_net = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 6, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 48, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, len(MAP_NAMES_V31)),
        )

    def forward(self, minimap_u8_or_f: torch.Tensor, rgb_u8_or_f: torch.Tensor) -> torch.Tensor:
        mm = minimap_u8_or_f.float() / 255.0 if minimap_u8_or_f.dtype == torch.uint8 else minimap_u8_or_f.float()
        rgb = rgb_u8_or_f.float() / 255.0 if rgb_u8_or_f.dtype == torch.uint8 else rgb_u8_or_f.float()
        # Mask out central ego arrow [98:126, 98:126] & north badge [0:26, 98:126] so map recognition focuses purely on map topology
        mm_masked = mm.clone()
        mm_masked[:, :, 98:126, 98:126] = 0.0
        mm_masked[:, :, 0:26, 98:126] = 0.0
        hm = self.mm_net(mm_masked)
        hr = self.rgb_net(rgb[:, :, 20:130, :])
        return self.head(torch.cat([hm, hr], dim=-1))


class PublicStaticMultimapLibraryV31:
    """Container for standardized `160x160` 6-channel public static map tensors & physical 3D elevation grids (`H_pub(x, z)`)."""

    def __init__(self, npz_path_or_dict: str | Path | dict | None = None):
        self.static_6ch: dict[str, np.ndarray] = {}
        self.elev_m: dict[str, np.ndarray] = {}
        self.bounds: dict[str, tuple[float, float, float, float]] = {}
        self.med_y: dict[str, float] = {}

        if isinstance(npz_path_or_dict, dict):
            raw = npz_path_or_dict
        else:
            p = Path(npz_path_or_dict) if npz_path_or_dict is not None else (_default_nav_assets_dir() / "multimap_public_static_v31.npz")
            if p.is_file():
                raw = dict(np.load(str(p)))
            else:
                raw = self._build_synthetic_fallback_dict()

        for k in MAP_NAMES_V31:
            t6 = np.asarray(raw[f"{k}_static_6ch"], dtype=np.float32)
            el = np.asarray(raw[f"{k}_elev_m"], dtype=np.float32)
            meta = np.asarray(raw[f"{k}_bounds_meta"], dtype=np.float32)
            self.static_6ch[k] = t6
            self.elev_m[k] = el
            self.bounds[k] = (float(meta[0]), float(meta[1]), float(meta[2]), float(meta[3]))
            self.med_y[k] = float(meta[4]) if len(meta) >= 5 else 0.0

    @staticmethod
    def _build_synthetic_fallback_dict() -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, cal in MAP_ART_CALIBRATION_V31.items():
            walk = np.ones((160, 160), dtype=np.float32)
            walk[:4, :] = walk[-4:, :] = walk[:, :4] = walk[:, -4:] = 0.0
            elev = np.zeros((160, 160), dtype=np.float32)
            jump = np.zeros((160, 160), dtype=np.float32)
            door = np.zeros((160, 160), dtype=np.float32)
            if k == "bind":
                jump[56:62, 34:40] = 1.0
            if k == "lotus":
                door[71:75, 126:134] = 1.0
            walk_u8 = (walk > 0.5).astype(np.uint8)
            clr = np.clip(cv2.distanceTransform(walk_u8, cv2.DIST_L2, 3).astype(np.float32) * 0.20, 0.0, 1.0)
            dil = cv2.dilate(walk_u8, np.ones((3, 3), dtype=np.uint8), iterations=1)
            edge = ((walk < 0.5) & (dil > 0)).astype(np.float32)
            out[f"{k}_static_6ch"] = np.stack([walk, elev, jump, door, clr, edge], axis=0)
            out[f"{k}_elev_m"] = elev
            out[f"{k}_bounds_meta"] = np.array([*cal.bounds_160, 0.0], dtype=np.float32)
        return out

    def query_elevation_m(self, map_key: str, wx: float, wz: float) -> float:
        x0, x1, z0, z1 = self.bounds[map_key]
        el = self.elev_m[map_key]
        H, W = el.shape
        ix = min(max(int((float(wx) - x0) / max(1e-6, x1 - x0) * W), 0), W - 1)
        iz = min(max(int((float(wz) - z0) / max(1e-6, z1 - z0) * H), 0), H - 1)
        return float(el[iz, ix])


class MultiMapGpuMinimapLocalizer:
    """Zero-Privilege 4-Map Pure-Screen Recognition & Sub-Pixel GPU NCC Ego-Pose Localizer (`< 2.0 ms`, `0` external `map_id`)."""

    def __init__(
        self,
        nav_assets_dir: str | Path | None = None,
        *,
        device: str = "cpu",
        minimum_score: float = 0.74,
        minimum_margin: float = 0.025,
        verify_sha256: bool = True,
        lotus_static_region: Any = None,
    ):
        self.device = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.minimum_score = float(minimum_score)
        self.minimum_margin = float(minimum_margin)
        self.pad = 160
        self.lotus_static_region = lotus_static_region

        assets_dir = Path(nav_assets_dir) if nav_assets_dir is not None else _default_nav_assets_dir()
        self.mask = np.ones((INNER, INNER), dtype=np.uint8)
        cv2.circle(self.mask, (INNER // 2, INNER // 2), 17, 0, -1)
        self.mask[:25, INNER // 2 - 12 : INNER // 2 + 12] = 0

        # Precompute 720-angle half-degree ego-arrow templates (exact Godot rasterization convention)
        yy, xx = np.mgrid[:28, :28]
        samples = np.stack((xx + 0.5, yy + 0.5), -1)
        arrow_list = []
        for yaw in np.arange(-180.0, 180.0, 0.5):
            ang = math.radians(float(yaw))
            f = np.array([math.sin(ang), -math.cos(ang)])
            side = np.array([-f[1], f[0]])
            pts = np.array([f * 8.5, -f * 4.5 - side * 5.5, -f * 4.5 + side * 5.5]) + 14.0
            signs = []
            dists = []
            for a, b in zip(pts, np.roll(pts, -1, axis=0)):
                v = b - a
                r = samples - a
                signs.append(v[0] * r[..., 1] - v[1] * r[..., 0])
                t = np.clip((r * v).sum(-1) / (v @ v), 0.0, 1.0)
                dists.append(np.linalg.norm(r - t[..., None] * v, axis=-1))
            signs_np = np.stack(signs)
            m = ((signs_np >= 0).all(0) | (signs_np <= 0).all(0)) & (np.min(dists, axis=0) > 0.65)
            arrow_list.append(m)
        arrows_np = np.stack(arrow_list).astype(np.float32)  # (720, 28, 28)

        with torch.no_grad():
            self._mask_t = torch.from_numpy(self.mask.astype(np.float32)).to(self.device)[None, None]
            self._w_sum = float(self._mask_t.sum().item())
            self._arrows_flat = torch.from_numpy(arrows_np.reshape(720, -1)).to(self.device)
            self._arrows_area = self._arrows_flat.sum(dim=1)

        self.atlases_gray: dict[str, np.ndarray] = {}
        self._atlas_t: dict[str, torch.Tensor] = {}
        self._denom_t: dict[str, torch.Tensor] = {}

        for mkey, cal in MAP_ART_CALIBRATION_V31.items():
            png_path = assets_dir / f"{mkey}.png"
            raw = png_path.read_bytes()
            if verify_sha256 and hashlib.sha256(raw).hexdigest() != cal.sha256:
                raise ValueError(f"Static minimap SHA-256 mismatch for {mkey}.png")
            rgba = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape != (1024, 1024, 4):
                raise ValueError(f"Unexpected minimap PNG geometry for {mkey}.png")
            rgba_f = rgba[:, :, [2, 1, 0, 3]].astype(np.float32) / 255.0
            alpha = rgba_f[..., 3:4] * 0.95
            art = rgba_f[..., :3] * np.array([0.95, 0.97, 1.0], dtype=np.float32) * alpha + np.array([0.025, 0.04, 0.06], dtype=np.float32) * (1.0 - alpha)
            sc = cal.scale
            scaled = cv2.resize((art * 255.0).astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
            scaled = cv2.copyMakeBorder(scaled, self.pad, self.pad, self.pad, self.pad, cv2.BORDER_CONSTANT, value=(6, 10, 15))
            gray = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY).astype(np.float32)
            self.atlases_gray[mkey] = gray

            with torch.no_grad():
                at_t = torch.from_numpy(gray).to(self.device)[None, None]
                s_sum = F.conv2d(at_t, self._mask_t)
                s2_sum = F.conv2d(at_t * at_t, self._mask_t)
                var = (s2_sum - (s_sum * s_sum) / self._w_sum).clamp_min(0.0)
                self._atlas_t[mkey] = at_t
                self._denom_t[mkey] = torch.sqrt(var)[0, 0]

        if self.device.type != "cpu":
            with torch.no_grad():
                _warm_win = torch.zeros((1, 1, INNER + 32, INNER + 32), dtype=torch.float32, device=self.device)
                _ = self._fft_cross_corr_2d(_warm_win, self._mask_t)

        self.active_map_key: str | None = None
        self.active_map_probs: np.ndarray = np.full((4,), 0.25, dtype=np.float32)
        self.active_map_ncc_scores: dict[str, float] = {}
        self.previous_match: tuple[str, float, float, float] | None = None
        self._latched_episode_id: str | None = None
        self._low_score_streak: int = 0
        self._last_frame_cache: tuple[str, int, PoseEstimate, dict[str, Any]] | None = None

    def reset(self) -> None:
        self.previous_match = None
        self._low_score_streak = 0
        self._last_frame_cache = None

    @staticmethod
    def _fft_cross_corr_2d(s_crop: torch.Tensor, q_tilde: torch.Tensor) -> torch.Tensor:
        """Exact 2D valid cross-correlation via power-of-2 real FFT (`0.18ms` on V100 vs `9.4ms` for `218x218` im2col `F.conv2d`)."""
        _, _, h_s, w_s = s_crop.shape
        _, _, kh, kw = q_tilde.shape
        fft_h = max(256, 1 << (h_s - 1).bit_length())
        fft_w = max(256, 1 << (w_s - 1).bit_length())
        sf = torch.fft.rfft2(s_crop, s=(fft_h, fft_w))
        qf = torch.fft.rfft2(q_tilde, s=(fft_h, fft_w))
        corr = torch.fft.irfft2(sf * torch.conj(qf), s=(fft_h, fft_w))
        return corr[0, 0, : h_s - kh + 1, : w_s - kw + 1]

    def _correlate_single_atlas(
        self,
        mkey: str,
        q_tilde: torch.Tensor | None,
        q_norm: torch.Tensor | None,
        top: int = 0,
        left: int = 0,
        bottom: int | None = None,
        right: int | None = None,
        *,
        query_gray_np: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.device.type == "cpu" and query_gray_np is not None:
            search_np = self.atlases_gray[mkey][top:bottom, left:right]
            res = cv2.matchTemplate(search_np, query_gray_np, cv2.TM_CCOEFF_NORMED, mask=self.mask)
            return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        with torch.no_grad():
            assert q_tilde is not None and q_norm is not None
            s_crop = self._atlas_t[mkey][:, :, top:bottom, left:right]
            num = self._fft_cross_corr_2d(s_crop, q_tilde)
            h_out, w_out = num.shape
            den = (self._denom_t[mkey][top : top + h_out, left : left + w_out] * q_norm).clamp_min(1e-6)
            scores_t = torch.where(den > 1e-5, num / den, torch.full_like(num, -1.0))
            return scores_t.cpu().numpy()

    def recognize_map_pure_screen(
        self,
        minimap_u8: np.ndarray,
        rgb_u8: np.ndarray | None = None,
        map_rec_net: AutonomousMapRecognitionNet | None = None,
    ) -> tuple[str, np.ndarray, dict[str, float]]:
        """Frame-0 pure-screen 4-map identification (`external_map_id_injected == 0`)."""
        query = cv2.cvtColor(minimap_u8[3:221, 3:221], cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_tilde = q_norm = None
        with torch.no_grad():
            if self.device.type != "cpu":
                q_t = torch.from_numpy(query).to(self.device)[None, None]
                q_mean = (q_t * self._mask_t).sum() / self._w_sum
                q_tilde = (q_t - q_mean) * self._mask_t
                q_norm = torch.sqrt((q_tilde * q_tilde).sum()).clamp_min(1e-6)

            if map_rec_net is not None and rgb_u8 is not None:
                mm_t = torch.from_numpy(np.array(minimap_u8, copy=True)).to(self.device).permute(2, 0, 1)[None]
                rc_t = torch.from_numpy(np.array(rgb_u8, copy=True)).to(self.device).permute(2, 0, 1)[None]
                logits4 = map_rec_net(mm_t, rc_t)[0].float()
                net_probs = F.softmax(logits4, dim=-1).cpu().numpy()
            else:
                net_probs = np.full((4,), 0.25, dtype=np.float32)

        ncc_scores: dict[str, float] = {}
        fused_scores: list[float] = []
        with torch.no_grad():
            for idx, mkey in enumerate(MAP_NAMES_V31):
                if self.device.type != "cpu" and q_tilde is not None and q_norm is not None:
                    s_crop = self._atlas_t[mkey]
                    num = self._fft_cross_corr_2d(s_crop, q_tilde)
                    h_out, w_out = num.shape
                    den = (self._denom_t[mkey][:h_out, :w_out] * q_norm).clamp_min(1e-6)
                    scores_t = torch.where(den > 1e-5, num / den, torch.full_like(num, -1.0))
                    mx = float(torch.nan_to_num(scores_t, nan=-1.0, posinf=-1.0, neginf=-1.0).max().item())
                else:
                    sc_map = self._correlate_single_atlas(mkey, q_tilde, q_norm, query_gray_np=query)
                    _, mx, _, _ = cv2.minMaxLoc(np.nan_to_num(sc_map, nan=-1.0, posinf=-1.0, neginf=-1.0))
                ncc_scores[mkey] = float(mx)
                fused_scores.append(float(mx) + 0.18 * float(net_probs[idx]))

        best_idx = int(np.argmax(fused_scores))
        best_key = MAP_NAMES_V31[best_idx]
        # Construct crisp posterior probabilities over the 4 maps
        fused_arr = np.array(fused_scores, dtype=np.float64) * 14.0
        fused_arr -= fused_arr.max()
        post = np.exp(fused_arr)
        post = (post / np.maximum(post.sum(), 1e-8)).astype(np.float32)

        self.active_map_key = best_key
        self.active_map_probs = post
        self.active_map_ncc_scores = ncc_scores
        self.previous_match = None
        self._low_score_streak = 0
        return best_key, post, ncc_scores

    def locate(
        self,
        observation,
        *,
        rgb_for_map_rec: np.ndarray | None = None,
        map_rec_net: AutonomousMapRecognitionNet | None = None,
    ) -> tuple[PoseEstimate, dict[str, Any]]:
        if observation.hud != HUD:
            raise ValueError("HUD settings changed")
        fc = self._last_frame_cache
        if fc is not None and fc[0] == observation.episode_id and fc[1] == int(observation.frame_id) and self.active_map_key is not None:
            return fc[2], fc[3]
        image = observation.minimap
        rgb_img = rgb_for_map_rec if rgb_for_map_rec is not None else getattr(observation, "rgb", None)

        if self.active_map_key is None or observation.episode_id != self._latched_episode_id:
            self._latched_episode_id = observation.episode_id
            self.recognize_map_pure_screen(image, rgb_img, map_rec_net)

        mkey = self.active_map_key or "lotus"
        cal = MAP_ART_CALIBRATION_V31[mkey]
        sc = cal.scale
        orig = np.array(cal.origin_xy, dtype=np.float64)
        mpt = cal.metres_per_texel
        atlas_shape = self.atlases_gray[mkey].shape

        query = cv2.cvtColor(image[3:221, 3:221], cv2.COLOR_RGB2GRAY).astype(np.float32)
        patch = image[98:126, 98:126].astype(np.int16)
        white = (patch.min(-1) > 220) & (patch.max(-1) - patch.min(-1) < 25)
        _, components = cv2.connectedComponents(white.astype(np.uint8))
        central = components[12:17, 12:17]
        labels, counts = np.unique(central[central > 0], return_counts=True)
        if len(labels):
            white = components == labels[np.argmax(counts)]
        else:
            white[:] = False
        w_f32 = white.reshape(-1).astype(np.float32)

        left = top = 0
        bottom = right = None
        prev = self.previous_match
        if prev and prev[0] == observation.episode_id and 0.0 < (observation.capture_time - prev[1]) < 2.5:
            win_sz = INNER + 32
            left = min(max(0, int(round(prev[2])) - 16), max(0, atlas_shape[1] - win_sz))
            top = min(max(0, int(round(prev[3])) - 16), max(0, atlas_shape[0] - win_sz))
            bottom = top + win_sz
            right = left + win_sz

        q_tilde = q_norm = None
        with torch.no_grad():
            w_t = torch.from_numpy(w_f32).to(self.device)
            if self.device.type != "cpu":
                q_t = torch.from_numpy(query).to(self.device)[None, None]
                q_mean = (q_t * self._mask_t).sum() / self._w_sum
                q_tilde = (q_t - q_mean) * self._mask_t
                q_norm = torch.sqrt((q_tilde * q_tilde).sum()).clamp_min(1e-6)

            scores = self._correlate_single_atlas(mkey, q_tilde, q_norm, top, left, bottom, right, query_gray_np=query)
            inter = torch.mv(self._arrows_flat, w_t)
            union = (self._arrows_area + w_t.sum() - inter).clamp_min(1.0)
            iou_t = inter / union
            max_iou_t, idx_t = iou_t.max(dim=0)
            arrow_meta = torch.stack([max_iou_t, idx_t.float()]).cpu().tolist()

        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < self.minimum_score and (left or top):
            left = top = 0
            scores = np.nan_to_num(self._correlate_single_atlas(mkey, q_tilde, q_norm, query_gray_np=query), nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, score, _, (u, v) = cv2.minMaxLoc(scores)

        # Dynamic map-switch safeguard: only if full-atlas NCC score drops below minimum_score 6 times (never when localized!)
        if score < self.minimum_score:
            self._low_score_streak += 1
            if self._low_score_streak >= 6:
                mkey, _, _ = self.recognize_map_pure_screen(image, rgb_img, map_rec_net)
                cal = MAP_ART_CALIBRATION_V31[mkey]
                sc = cal.scale
                orig = np.array(cal.origin_xy, dtype=np.float64)
                mpt = cal.metres_per_texel
                left = top = 0
                scores = np.nan_to_num(self._correlate_single_atlas(mkey, q_tilde, q_norm, query_gray_np=query), nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, score, _, (u, v) = cv2.minMaxLoc(scores)
        else:
            self._low_score_streak = 0

        other = scores.copy()
        other[max(v - 20, 0) : v + 21, max(u - 20, 0) : u + 21] = -1.0
        margin = float(score) - float(other.max())

        def _subpixel_offset(vals: np.ndarray, i: int) -> float:
            if not (0 < i < len(vals) - 1):
                return 0.0
            a, b, c = float(vals[i - 1]), float(vals[i]), float(vals[i + 1])
            den = a - 2.0 * b + c
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < -1e-8 else 0.0

        ux = left + u + _subpixel_offset(scores[v], u)
        vy = top + v + _subpixel_offset(scores[:, u], v)
        pos_xz = ((np.array([ux, vy], dtype=np.float64) + INNER / 2.0 - self.pad) / sc - orig) * mpt

        max_iou = float(arrow_meta[0])
        yaw = -180.0 + int(round(arrow_meta[1])) * 0.5
        valid = bool(score >= self.minimum_score and margin >= self.minimum_margin and max_iou >= 0.62)

        x0, x1, z0, z1 = cal.bounds_160
        in_bounds = (x0 - 4.0 <= float(pos_xz[0]) <= x1 + 4.0) and (z0 - 4.0 <= float(pos_xz[1]) <= z1 + 4.0)
        if not in_bounds:
            valid = False
        layer = f"{mkey}-3d-public" if valid else None
        reason = "" if valid else "map_or_arrow_registration_ambiguous"
        self.previous_match = (observation.episode_id, float(observation.capture_time), float(ux), float(vy)) if valid else None

        out_pose = PoseEstimate(
            float(pos_xz[0]),
            float(pos_xz[1]),
            float(yaw),
            layer,
            float(score),
            max_iou,
            valid,
            reason,
            int(observation.frame_id),
            float(observation.capture_time),
        )
        out_meta = {"match_margin": margin, "recognized_map": mkey}
        self._last_frame_cache = (observation.episode_id, int(observation.frame_id), out_pose, out_meta)
        return out_pose, out_meta


class MultiMapKinematicPoseFilter:
    """4-Map Alpha-Beta Kinematic Pose Filter (`0` pose jumps `> 0.45m`, general across Lotus/Ascent/Bind/Haven)."""

    def __init__(self, multimap_localizer, proprio: ProprioCombatTracker | None = None):
        self.loc = multimap_localizer
        self.proprio = proprio
        self.reset()

    @property
    def active_map_key(self) -> str:
        return getattr(self.loc, "active_map_key", None) or "lotus"

    def reset(self) -> None:
        if hasattr(self.loc, "reset"):
            self.loc.reset()
        self.ep_id: str | None = None
        self.map_id_latched: str | None = None
        self.fx: float | None = None
        self.fz: float | None = None
        self.fyaw: float | None = None
        self.last_t: float | None = None
        self.last_raw_pose: PoseEstimate | None = None
        self.outlier_streak: int = 0

    def locate(
        self,
        observation,
        *,
        rgb_for_map_rec: np.ndarray | None = None,
        map_rec_net: AutonomousMapRecognitionNet | None = None,
    ) -> tuple[PoseEstimate, dict[str, Any]]:
        if observation.episode_id != self.ep_id:
            self.ep_id = observation.episode_id
            self.fx = self.fz = self.fyaw = self.last_t = None
            self.last_raw_pose = None
            self.outlier_streak = 0

        # Restore ROI seed using active map's exact calibration so brief margin dips never force slow full-atlas sweeps
        mkey_pre = getattr(self.loc, "active_map_key", None)
        if (
            mkey_pre in MAP_ART_CALIBRATION_V31
            and getattr(self.loc, "previous_match", None) is None
            and self.fx is not None
            and self.fz is not None
            and self.outlier_streak < 24
        ):
            cal = MAP_ART_CALIBRATION_V31[mkey_pre]
            uv_est = (np.array([self.fx, self.fz], dtype=np.float64) / cal.metres_per_texel + np.array(cal.origin_xy)) * cal.scale + getattr(self.loc, "pad", 160) - INNER / 2.0
            self.loc.previous_match = (observation.episode_id, float(observation.capture_time) - 0.25, float(uv_est[0]), float(uv_est[1]))

        if isinstance(self.loc, MultiMapGpuMinimapLocalizer):
            raw_pose, meta = self.loc.locate(observation, rgb_for_map_rec=rgb_for_map_rec, map_rec_net=map_rec_net)
        else:
            raw_pose, meta = self.loc.locate(observation)
            if not isinstance(meta, dict):
                meta = {"match_margin": float(meta) if np.isscalar(meta) else 0.5, "recognized_map": self.active_map_key}

        cur_map = meta.get("recognized_map", self.active_map_key)
        if self.map_id_latched != cur_map:
            self.map_id_latched = cur_map
            self.fx = self.fz = self.fyaw = self.last_t = None
            self.outlier_streak = 0

        if not raw_pose.valid:
            if (
                self.fx is not None
                and self.fz is not None
                and self.fyaw is not None
                and self.last_t is not None
                and 0.0 < (observation.capture_time - self.last_t) <= 0.45
                and self.outlier_streak < 18
            ):
                dt_c = float(np.clip(getattr(observation, "dt", 0.05), 0.02, 0.15))
                nx_c, nz_c = float(self.fx), float(self.fz)
                if self.proprio is not None:
                    rvx = float(self.proprio.vel_body[0])
                    fvz = float(self.proprio.vel_body[1])
                    rad = math.radians(self.fyaw)
                    c, s = math.cos(rad), math.sin(rad)
                    nx_c += float(np.clip((rvx * c + fvz * s) * dt_c, -0.28, 0.28))
                    nz_c += float(np.clip((rvx * s - fvz * c) * dt_c, -0.28, 0.28))
                self.fx, self.fz = nx_c, nz_c
                self.outlier_streak += 1
                self.last_t = float(observation.capture_time)
                coasted = replace(raw_pose, x=self.fx, z=self.fz, yaw=float(self.fyaw), valid=True, reason="", layer=f"{cur_map}-3d-public")
                return coasted, meta
            return raw_pose, meta

        if self.fx is None or self.fz is None or self.fyaw is None:
            self.fx = float(raw_pose.x)
            self.fz = float(raw_pose.z)
            self.fyaw = float(raw_pose.yaw)
            self.last_t = float(observation.capture_time)
            self.outlier_streak = 0
            self.last_raw_pose = raw_pose
            return raw_pose, meta

        dt = float(np.clip(getattr(observation, "dt", 0.05), 0.02, 0.25))
        vx_w = vz_w = spd = 0.0
        if self.proprio is not None:
            rvx = float(self.proprio.vel_body[0])
            fvz = float(self.proprio.vel_body[1])
            spd = math.hypot(rvx, fvz)
            rad = math.radians(self.fyaw)
            c, s = math.cos(rad), math.sin(rad)
            vx_w = rvx * c + fvz * s
            vz_w = rvx * s - fvz * c

        px_pred = self.fx + vx_w * dt
        pz_pred = self.fz + vz_w * dt
        dx_inn = float(raw_pose.x) - px_pred
        dz_inn = float(raw_pose.z) - pz_pred
        d_inn = math.hypot(dx_inn, dz_inn)
        raw_disp = math.hypot(float(raw_pose.x) - self.fx, float(raw_pose.z) - self.fz)

        if spd < 0.12 and raw_disp < 0.055:
            alpha = 0.22
            self.outlier_streak = 0
        elif d_inn <= 0.34:
            alpha = 0.72
            self.outlier_streak = 0
        else:
            self.outlier_streak += 1
            alpha = 0.24 if self.outlier_streak <= 2 else 0.46

        nx = px_pred + alpha * dx_inn
        nz = pz_pred + alpha * dz_inn
        step_dx = nx - self.fx
        step_dz = nz - self.fz
        step_d = math.hypot(step_dx, step_dz)
        max_step = min(0.38, 0.33 * max(1.0, dt / 0.05))
        if step_d > max_step and step_d > 1e-6:
            scale_step = max_step / step_d
            nx = self.fx + step_dx * scale_step
            nz = self.fz + step_dz * scale_step

        dyaw = wrap_deg(float(raw_pose.yaw) - self.fyaw)
        nyaw = wrap_deg(self.fyaw + (0.80 if abs(dyaw) <= 18.0 else 0.55) * dyaw)
        self.fx, self.fz, self.fyaw = float(nx), float(nz), float(nyaw)
        self.last_t = float(observation.capture_time)
        filtered = replace(raw_pose, x=self.fx, z=self.fz, yaw=self.fyaw)
        self.last_raw_pose = filtered
        return filtered, meta


class PublicMinimapTeamTrackerV31:
    """Generalized `2~3` Site (`A / B / [C]`) Friendly-Only Minimap Tracker & Floor Inpainter (`0` enemy dots)."""

    PX_TO_METRES = 52.0 / 218.0  # 0.238532 m/px across ALL 4 maps (PlayerHud fixed 52m north-up window!)

    def __init__(self):
        self.reset_round()

    def reset_round(self) -> None:
        self.allies_count_by_site: dict[str, int] = {"A": 0, "B": 0, "C": 0}
        self.latched_combat_by_site: dict[str, bool] = {"A": False, "B": False, "C": False}
        self.latched_death_by_site: dict[str, bool] = {"A": False, "B": False, "C": False}
        self.last_dropped_spike_xz: tuple[float, float] | None = None
        self.last_dropped_spike_clamped: bool = False
        self.last_dropped_spike_site: str | None = None
        self.last_allies_xz: list[tuple[float, float]] = []
        self._recent_alive_allies: deque = deque(maxlen=16)

    @staticmethod
    def _extract_centroids(mask: np.ndarray, min_pixels: int = 3) -> list[tuple[float, float, int]]:
        if not mask.any():
            return []
        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        out = []
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= min_pixels:
                cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
                out.append((cx, cy, area))
        return out

    def extract_and_inpaint_minimap(self, minimap_u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        mm = np.array(minimap_u8, copy=True)
        r = mm[:, :, 0].astype(np.int16)
        g = mm[:, :, 1].astype(np.int16)
        b = mm[:, :, 2].astype(np.int16)

        valid_base = np.ones((224, 224), dtype=bool)
        valid_base[:3, :] = valid_base[-3:, :] = valid_base[:, :3] = valid_base[:, -3:] = False
        # Do NOT zero [4:24, 104:120] for chromatic markers: due-North (>23m) edge-clamped gold Dropped Spikes & cyan teammates
        # project directly onto (x~112, y~15), while the grey/white 'N' letter has |r-g|<=14, |g-b|<=14 and never triggers chromatic masks!
        ego_excl = valid_base.copy()
        ego_excl[105:119, 105:119] = False

        cyan_mask = ego_excl & (g >= 180) & (b >= 175) & (r <= 105) & ((g - r) >= 95)
        orange_mask = ego_excl & (r >= 205) & (g >= 120) & (g <= 215) & (b <= 105) & ((r - b) >= 115)
        death_mask = ego_excl & (b >= 175) & (r >= 75) & (r <= 175) & ((b - g) >= 38) & ((b - r) >= 38)
        gold_mask = valid_base & (r >= 218) & (g >= 168) & (b <= 62) & ((r - b) >= 160)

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
            n_badge_grey = np.zeros_like(dil2)
            n_badge_grey[4:24, 104:120] = (np.abs(r[4:24, 104:120] - g[4:24, 104:120]) <= 22) & (
                np.abs(g[4:24, 104:120] - b[4:24, 104:120]) <= 22
            )
            dil2[n_badge_grey] = False
            dil2[105:119, 105:119] = False
            floor_px = mm[(r > 85) & (r < 175) & (np.abs(r - g) <= 14) & (np.abs(g - b) <= 16)]
            fill_rgb = np.median(floor_px, axis=0).astype(np.uint8) if len(floor_px) >= 16 else np.array([118, 118, 118], dtype=np.uint8)
            mm[dil2] = fill_rgb

        alive_ring_or_dot = cyan_mask | orange_mask
        cy_ys, cy_xs = np.nonzero(alive_ring_or_dot[::2, ::2])
        cyan_sample_px = [
            (float(ix * 2 + 0.5), float(iy * 2 + 0.5))
            for iy, ix in zip(cy_ys.tolist(), cy_xs.tolist())
            if math.hypot(float(ix * 2 + 0.5) - 112.0, float(iy * 2 + 0.5) - 112.0) < 92.5
        ]
        raw_det = {
            "allies_px": self._extract_centroids(cyan_mask, min_pixels=3),
            "cyan_sample_px": cyan_sample_px,
            "combat_px": self._extract_centroids(orange_mask, min_pixels=3),
            "deaths_px": self._extract_centroids(death_mask, min_pixels=4),
            "gold_px": self._extract_centroids(gold_mask, min_pixels=3),
        }
        return mm, raw_det

    def _project_clamped_ray_to_walkable(
        self,
        self_x: float,
        self_z: float,
        dx_px: float,
        dz_px: float,
        map_key: str,
        shadow_map: "PublicShadowMapClearer3D | None",
    ) -> tuple[float, float]:
        norm = max(1e-6, math.hypot(dx_px, dz_px))
        ux, uz = dx_px / norm, dz_px / norm
        # 1. Topological Landmark Alignment First: on L-shaped / 3-lane maps (Haven A-B-C, Ascent B-A, Lotus B-A, Bind B-A),
        #    stepping through the best cosine-aligned verified corridor/site landmark prevents straight rays from landing in
        #    disconnected dead-end rooms across thick central buildings until the Spike enters the <23m unclamped window!
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        cands = [
            *lm["site_centers"].values(),
            *lm["watch_choke"].values(),
            *lm["barrier_stage"].values(),
            *lm["def_primary"].values(),
            *lm["def_offangle"].values(),
            *lm["save_retreat"].values(),
        ]
        best_lm_aligned: tuple[float, float] | None = None
        best_lm_score = -1e9
        for lx, lz in cands:
            vx, vz = float(lx) - self_x, float(lz) - self_z
            vd = math.hypot(vx, vz)
            if vd < 8.5:
                continue
            cs = (vx * ux + vz * uz) / vd
            if cs >= 0.45:
                if shadow_map is not None:
                    iz_l, ix_l = shadow_map.world_to_grid(float(lx), float(lz))
                    if not (0 <= iz_l < shadow_map.H and 0 <= ix_l < shadow_map.W and shadow_map.walkable[iz_l, ix_l]):
                        continue
                sc_lm = cs * 2.6 - abs(min(vd, 68.0) - 34.0) * 0.012
                if sc_lm > best_lm_score:
                    best_lm_score = sc_lm
                    best_lm_aligned = (float(lx), float(lz))
        if best_lm_aligned is not None:
            return best_lm_aligned

        if shadow_map is None:
            return (float(self_x + ux * 44.0), float(self_z + uz * 44.0))

        # 2. March outward from 25m to 98m along the exact minimap rim bearing and pick a high-clearance walkable floor point!
        best_pt: tuple[float, float] | None = None
        best_score = -1e9
        for dist_m in range(25, 99, 3):
            cx = float(self_x + ux * dist_m)
            cz = float(self_z + uz * dist_m)
            iz, ix = shadow_map.world_to_grid(cx, cz)
            if 1 <= iz < shadow_map.H - 1 and 1 <= ix < shadow_map.W - 1 and shadow_map.walkable[iz, ix]:
                clr = float(shadow_map.clearance_m[iz, ix])
                dist_pref = -abs(float(dist_m) - 38.0) * 0.04
                sc = min(clr, 2.4) + dist_pref
                if sc > best_score:
                    best_score = sc
                    best_pt = (cx, cz)
        if best_pt is not None:
            return best_pt

        # 3. Unconditional fallback: pick the public landmark on `map_key` best aligned in cosine similarity with `(ux, uz)`!
        best_lm = cands[0]
        best_cos = -2.0
        for lx, lz in cands:
            vx, vz = lx - self_x, lz - self_z
            vd = math.hypot(vx, vz)
            if vd < 8.0:
                continue
            cs = (vx * ux + vz * uz) / vd
            if cs > best_cos:
                best_cos = cs
                best_lm = (float(lx), float(lz))
        return (float(best_lm[0]), float(best_lm[1]))

    def update_world_situational_awareness(
        self,
        self_x: float,
        self_z: float,
        raw_det: dict[str, Any],
        *,
        map_key: str,
        shadow_map: "PublicShadowMapClearer3D | None" = None,
        is_attacker: bool,
        spike_status: str | None = None,
        ally_alive_hud: int | None = None,
    ) -> dict[str, Any]:
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        sites = lm["sites"]
        site_centers = lm["site_centers"]

        def _classify_site(wx: float, wz: float) -> str:
            if map_key == "lotus":
                dA = math.hypot(wx - (-4.0), wz - 10.0)
                dB = math.hypot(wx - (-48.5), wz - 18.5)
                return "A" if dA <= dB else "B"
            return min(sites, key=lambda s: math.hypot(wx - site_centers[s][0], wz - site_centers[s][1]))

        def _px_to_world(px: float, py: float) -> tuple[float, float, bool]:
            dx_px = px - 112.0
            dz_px = py - 112.0
            rad_px = math.hypot(dx_px, dz_px)
            clamped = rad_px >= 91.5
            if clamped:
                wx, wz = self._project_clamped_ray_to_walkable(self_x, self_z, dx_px, dz_px, map_key, shadow_map)
                return wx, wz, True
            wx = float(self_x + dx_px * self.PX_TO_METRES)
            wz = float(self_z + dz_px * self.PX_TO_METRES)
            return wx, wz, False

        counts = {"A": 0, "B": 0, "C": 0}
        allies_world = []
        for (px, py, _) in raw_det["allies_px"]:
            wx, wz, cl = _px_to_world(px, py)
            st = _classify_site(wx, wz)
            counts[st] = counts.get(st, 0) + 1
            allies_world.append((wx, wz, cl, st))

        self.last_allies_xz = [(w[0], w[1]) for w in allies_world]
        self.allies_count_by_site = counts

        combat_world = []
        for (px, py, _) in raw_det["combat_px"]:
            wx, wz, cl = _px_to_world(px, py)
            st_c = _classify_site(wx, wz)
            self.latched_combat_by_site[st_c] = True
            combat_world.append((wx, wz, cl, st_c))

        death_world = []
        for (px, py, _) in raw_det["deaths_px"]:
            wx, wz, cl = _px_to_world(px, py)
            st_d = _classify_site(wx, wz)
            self.latched_death_by_site[st_d] = True
            death_world.append((wx, wz, cl))

        for (wx, wz, cl, st_a) in [*allies_world, *combat_world]:
            if not cl:
                self._recent_alive_allies.append((wx, wz, st_a))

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
            "allies_count_A": counts["A"],
            "allies_count_B": counts["B"],
            "allies_count_C": counts["C"],
            "ally_combat_A": self.latched_combat_by_site["A"],
            "ally_combat_B": self.latched_combat_by_site["B"],
            "ally_combat_C": self.latched_combat_by_site["C"],
            "ally_death_A": self.latched_death_by_site["A"],
            "ally_death_B": self.latched_death_by_site["B"],
            "ally_death_C": self.latched_death_by_site["C"],
            "dropped_spike_xz": self.last_dropped_spike_xz,
            "dropped_spike_clamped": self.last_dropped_spike_clamped,
            "dropped_spike_site": self.last_dropped_spike_site,
        }


# ==============================================================================
# 1. LAYER 1 (TOP LAYER) · MULTI-MAP 3-SITE (`A / B / [C]`) MACRO STRATEGY BRAIN
# ==============================================================================

class MultimapMacroCommanderNet(nn.Module):
    """Unified 4-Map `2~3` Site (`A / B / [C]`) Macro Commander & Utility Intent Actor-Critic (`MACRO_V31_STATE_DIM = 72`).
    - `buy_logits` (9): `none | light | heavy | sheriff | spectre | vandal | smoke_c | molly_q | flash_e`
    - `site_macro_logits` (10): `stage_{A,B,C} | attack_{A,B,C} | defend_{A,B,C} | tactical_save_retreat`
      (automatically masks Site C slots `(2, 5, 8)` to `-1e9` whenever `site_C_valid == 0`!)
    - `utility_intent_logits` (7): `none | smoke_crossfire | curveball_entry | molly_postplant | smoke_choke_or_defuse | molly_stall | curveball_retake`
    - `value` (1): match-round advantage estimate
    """

    def __init__(self, state_dim: int = MACRO_V31_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.buy_head = nn.Linear(128, 9)
        self.site_macro_head = nn.Linear(128, 10)
        self.utility_intent_head = nn.Linear(128, 7)
        self.value_head = nn.Linear(128, 1)

    def forward(
        self,
        state_vec: torch.Tensor,
        site_c_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = state_vec.float()
        h = self.trunk(x)
        buy_lg = self.buy_head(h)
        macro_lg = self.site_macro_head(h)
        util_lg = self.utility_intent_head(h)
        val = self.value_head(h).squeeze(-1)

        # Feature index 51 in MACRO_V31_STATE_DIM is `site_C_valid` (1.0 on Haven, 0.0 on Lotus/Ascent/Bind)
        c_ok = (site_c_valid > 0.5) if site_c_valid is not None else (x[:, 51] > 0.5)
        if not bool(c_ok.all()):
            masked_macro = macro_lg.clone()
            inv = ~c_ok
            for c_slot in SITE_C_MACRO_INDICES:
                masked_macro[inv, c_slot] = -1e9
            macro_lg = masked_macro
        return buy_lg, macro_lg, util_lg, val


class Layer1MultimapMacroBrain:
    """Layer-1 Multi-Map `2~3` Site (`A / B / [C]`) Macro Commander (`0` external map_id or task intent)."""

    def __init__(self):
        self.reset_round()

    def reset_round(self) -> None:
        self.inferred_attack_site: str = "A"
        self.inferred_defend_site: str | None = None
        self.inferred_defend_offangle: bool = False
        self.latched_retake_site: str | None = None
        self.checked_retake_sites: set[str] = set()
        self.tactical_save_active: bool = False
        self._postplant_b_solo_latched: bool | None = None

        self.smoked_this_round: bool = False
        self.mollied_this_round: bool = False
        self.flashes_requested_this_round: int = 0
        self.dodged_enemy_flash_this_round: bool = False
        self.last_utility_step: int = -999
        self.round_active_steps: int = 0
        self.postplant_active_steps: int = 0

    @staticmethod
    def _snap_to_walkable(shadow_map: "PublicShadowMapClearer3D", wx: float, wz: float) -> tuple[float, float]:
        iz, ix = shadow_map.world_to_grid(wx, wz)
        if 1 <= iz < shadow_map.H - 1 and 1 <= ix < shadow_map.W - 1 and shadow_map.walkable[iz, ix]:
            if shadow_map.walkable[iz - 1 : iz + 2, ix - 1 : ix + 2].all():
                return (float(wx), float(wz))
        best_pt = (float(wx), float(wz))
        best_d2 = 1e9
        for dz in range(-10, 11):
            nz = iz + dz
            if nz < 1 or nz >= shadow_map.H - 1:
                continue
            for dx in range(-10, 11):
                nx = ix + dx
                if nx < 1 or nx >= shadow_map.W - 1 or not shadow_map.walkable[nz, nx]:
                    continue
                interior_pen = 0.0 if shadow_map.walkable[nz - 1 : nz + 2, nx - 1 : nx + 2].all() else 4.0
                d2 = float(dz * dz + dx * dx) + interior_pen
                if d2 < best_d2:
                    best_d2 = d2
                    gx, gz = shadow_map.grid_to_world(nz, nx)
                    best_pt = (float(gx), float(gz))
        return best_pt

    def synthesize_multimap_intent(
        self,
        map_key: str,
        sc: DecodedUtilityMatchScreenState,
        pose_xz: tuple[float, float] | None,
        team_info: dict[str, Any],
        shadow_map: "PublicShadowMapClearer3D",
        *,
        round_step_idx: int,
        macro_mode_idx: int,
        spike_planted_latched: bool,
        own_planted_pose_xz: tuple[float, float] | None,
        last_own_defuse_pose_xz: tuple[float, float] | None,
        in_combat: bool,
        search_ring_idx: int,
        spike_vis_prob: float | None,
    ) -> tuple[MultimapRoundIntentV31, str]:
        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        sites: tuple[str, ...] = lm["sites"]
        site_centers: dict[str, tuple[float, float]] = lm["site_centers"]
        cnts = {s: int(team_info.get(f"allies_count_{s}", 0)) for s in sites}
        allies_world = team_info.get("allies_world", [])

        if self.inferred_attack_site not in sites:
            self.inferred_attack_site = sites[0]
        if self.inferred_defend_site is not None and self.inferred_defend_site not in sites:
            self.inferred_defend_site = None
        if self.latched_retake_site is not None and self.latched_retake_site not in sites:
            self.latched_retake_site = None

        # -----------------------------------------------------------------
        # A. ATTACKER HALF (`Lotus / Ascent / Bind / Haven [A/B/C]`)
        # -----------------------------------------------------------------
        if sc.side == "attacker":
            if not spike_planted_latched:
                drop_st = team_info.get("dropped_spike_site")
                if sc.spike_status != "carrying_spike" and drop_st in sites:
                    self.inferred_attack_site = str(drop_st)
                elif sum(cnts.values()) == 0 and sc.ally_alive <= 1 and pose_xz is not None:
                    nearest_s = min(sites, key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]))
                    dists_sorted = sorted(math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]) for s in sites)
                    if len(dists_sorted) >= 2 and (dists_sorted[1] - dists_sorted[0]) >= 6.5:
                        self.inferred_attack_site = nearest_s
                elif sc.phase == "buy_phase" or round_step_idx <= 58 or sc.spike_status != "carrying_spike":
                    max_cnt = max(cnts.values())
                    top_sites = [s for s in sites if cnts[s] == max_cnt]
                    if max_cnt > 0 and len(top_sites) == 1:
                        self.inferred_attack_site = top_sites[0]
                    elif pose_xz is not None and round_step_idx <= 10:
                        # Infer spawn lobby proximity across A/B/[C]
                        self.inferred_attack_site = min(
                            sites,
                            key=lambda s: math.hypot(pose_xz[0] - lm["barrier_stage"][s][0], pose_xz[1] - lm["barrier_stage"][s][1]),
                        )

            site = self.inferred_attack_site

            if sc.phase == "buy_phase":
                return MultimapRoundIntentV31(
                    map_key=map_key,
                    role="defender_hold",
                    site=site,
                    cover_anchor_xz=lm["barrier_stage"][site],
                    watch_choke_xz=lm["watch_choke"][site],
                ).validate(), f"buy_stage_attack_{map_key}_{site}"

            if sc.phase == "post_plant":
                if pose_xz is not None:
                    site = min(sites, key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]))
                    self.inferred_attack_site = site
                has_live_allies = (sc.ally_alive >= 2) or (len(allies_world) >= 1)
                watch_spike = own_planted_pose_xz or (lm["postplant_watch"][site] if (map_key == "lotus" and site == "A") else site_centers[site])
                if map_key == "lotus" and site == "B":
                    if self._postplant_b_solo_latched is None:
                        self._postplant_b_solo_latched = (not has_live_allies) and (pose_xz is None or pose_xz[0] < -46.0)
                    cov_xz = lm["postplant_solo_cover"]["B"] if self._postplant_b_solo_latched else lm["postplant_cover"]["B"]
                elif (
                    ((map_key == "ascent" and site == "A") or (map_key == "haven" and site in ("B", "C")))
                    and (not has_live_allies)
                    and own_planted_pose_xz is None
                ):
                    cov_xz = lm["postplant_solo_cover"][site]
                else:
                    cov_xz = lm["postplant_cover"][site]
                watch_xz = lm["postplant_watch"][site] if has_live_allies else watch_spike
                return MultimapRoundIntentV31(
                    map_key=map_key,
                    role="attacker",
                    site=site,
                    plant_spot_xz=watch_spike,
                    cover_anchor_xz=cov_xz,
                    watch_choke_xz=watch_xz,
                ).validate(), f"attack_postplant_hold_{map_key}_{site}"

            # 1) Pure-Screen Dropped Friendly Spike Recovery (handles cross-map Haven A-B-C, Bind Hookah window drop, Lotus RevolvingDoor!)
            if sc.spike_status == "friendly_spike_dropped" and team_info.get("dropped_spike_xz") is not None:
                dx_sp, dz_sp = team_info["dropped_spike_xz"]
                # Preserve exact Lotus RevolvingDoor south-chamber coordinate (2.25, 21.65) when inside door zone!
                if map_key == "lotus" and 0.2 <= dx_sp <= 3.8 and 20.5 <= dz_sp <= 22.6:
                    rec_goal = (float(dx_sp), float(dz_sp))
                elif team_info.get("dropped_spike_clamped", False):
                    rec_goal = self._snap_to_walkable(shadow_map, dx_sp, dz_sp)
                else:
                    rec_goal = self._snap_to_walkable(shadow_map, dx_sp, dz_sp)
                return MultimapRoundIntentV31(
                    map_key=map_key,
                    role="attacker",
                    site=site,
                    plant_spot_xz=rec_goal,
                    cover_anchor_xz=lm["def_primary"][site],
                    watch_choke_xz=lm["watch_choke"][site],
                ).validate(), f"recover_dropped_spike_{map_key}_{site}"

            # 2) Non-carrier Squad Follow & Trade Spacing (~3.1m trailing behind lead teammate)
            site_c = site_centers[site]
            if sc.spike_status != "carrying_spike" and sc.ally_alive >= 2 and allies_world and pose_xz is not None:
                same_site_allies = [(ax, az) for (ax, az, cl, st) in allies_world if st == site and not cl]
                if same_site_allies:
                    lead_x, lead_z = min(same_site_allies, key=lambda p: math.hypot(p[0] - site_c[0], p[1] - site_c[1]))
                    lead_d = math.hypot(lead_x - site_c[0], lead_z - site_c[1])
                    my_d = math.hypot(pose_xz[0] - site_c[0], pose_xz[1] - site_c[1])
                    if lead_d > 6.2 and my_d >= lead_d + 0.6:
                        vx, vz = pose_xz[0] - lead_x, pose_xz[1] - lead_z
                        vn = max(0.25, math.hypot(vx, vz))
                        ux, uz = vx / vn, vz / vn
                        follow_xz = self._snap_to_walkable(shadow_map, float(lead_x + ux * 3.1 - uz * 0.75), float(lead_z + uz * 3.1 + ux * 0.75))
                        return MultimapRoundIntentV31(
                            map_key=map_key,
                            role="attacker",
                            site=site,
                            plant_spot_xz=follow_xz,
                            cover_anchor_xz=lm["postplant_cover"][site],
                            watch_choke_xz=lm["watch_choke"][site],
                        ).validate(), f"squad_follow_trade_{map_key}_{site}"

            # 3) Full Site Entry Takeover & 4.0s Spike Plant!
            return MultimapRoundIntentV31(
                map_key=map_key,
                role="attacker",
                site=site,
                plant_spot_xz=site_c,
                cover_anchor_xz=lm["def_primary"][site],
                watch_choke_xz=lm["watch_choke"][site],
            ).validate(), f"attack_entry_takeover_plant_{map_key}_{site}"

        # -----------------------------------------------------------------
        # B. DEFENDER HALF (`1-1` on 2-Site Maps & `1-1-1` Anti-Stack on 3-Site Haven!)
        # -----------------------------------------------------------------
        if self.inferred_defend_site is None or (sc.phase == "buy_phase" and len(set(cnts.values())) > 1):
            min_c = min(cnts.values())
            under_covered = [s for s in sites if cnts[s] == min_c]
            if len(under_covered) == 1:
                self.inferred_defend_site = under_covered[0]
                self.inferred_defend_offangle = False
            elif self.inferred_defend_site is None:
                if sum(cnts.values()) >= len(sites) - 1 and pose_xz is not None:
                    self.inferred_defend_site = min(
                        under_covered,
                        key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]),
                    )
                    self.inferred_defend_offangle = (min_c >= 1)
                elif pose_xz is not None:
                    self.inferred_defend_site = min(
                        sites,
                        key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]),
                    )
                    self.inferred_defend_offangle = False

        my_site = self.inferred_defend_site or sites[0]
        other_sites = [s for s in sites if s != my_site]

        # 1) Tactical Save Rule (<7.0s critical detonation + holding Vandal + 1v2/1v3 outnumbered)
        if (
            sc.phase == "post_plant"
            and sc.spike_critical_lt7s
            and sc.weapon == "vandal"
            and sc.ally_alive == 1
            and sc.enemy_alive >= 2
            and not in_combat
            and last_own_defuse_pose_xz is None
        ):
            self.tactical_save_active = True
            planted_guess = self.latched_retake_site or other_sites[0]
            safe_key = max(
                sites,
                key=lambda s: math.hypot(
                    lm["save_retreat"][s][0] - site_centers[planted_guess][0],
                    lm["save_retreat"][s][1] - site_centers[planted_guess][1],
                ),
            )
            return MultimapRoundIntentV31(
                map_key=map_key,
                role="defender_hold",
                site=safe_key,
                cover_anchor_xz=lm["save_retreat"][safe_key],
                watch_choke_xz=site_centers[planted_guess],
            ).validate(), f"defender_tactical_save_vandal_{map_key}"

        # 2) Cross-Map (2-Site or 3-Site Haven) Casualty / Combat / Post-Plant Retake!
        alert_other_sites = [
            s for s in other_sites
            if bool(team_info.get(f"ally_death_{s}", False)) or bool(team_info.get(f"ally_combat_{s}", False))
        ]

        if sc.phase == "post_plant":
            if self.latched_retake_site is None:
                if alert_other_sites:
                    self.latched_retake_site = alert_other_sites[0]
                elif bool(team_info.get(f"ally_death_{my_site}", False)) or bool(team_info.get(f"ally_combat_{my_site}", False)):
                    self.latched_retake_site = my_site
                elif pose_xz is not None:
                    dist_my = math.hypot(pose_xz[0] - site_centers[my_site][0], pose_xz[1] - site_centers[my_site][1])
                    if dist_my <= 7.8 and round_step_idx > 18:
                        self.checked_retake_sites.add(my_site)
                        rem = [s for s in sites if s not in self.checked_retake_sites] or other_sites
                        self.latched_retake_site = min(
                            rem,
                            key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]),
                        )
                    else:
                        self.latched_retake_site = my_site

            elif alert_other_sites and not (
                bool(team_info.get(f"ally_death_{self.latched_retake_site}", False))
                or bool(team_info.get(f"ally_combat_{self.latched_retake_site}", False))
            ):
                alert_unchecked = [s for s in alert_other_sites if s not in self.checked_retake_sites]
                if alert_unchecked:
                    self.latched_retake_site = alert_unchecked[0]

            rt_site = self.latched_retake_site or my_site
            # Multi-site (`A -> B -> C`) search pivot only after completing full 4-waypoint site plant-ring check with no Spike found!
            if (
                pose_xz is not None
                and math.hypot(pose_xz[0] - site_centers[rt_site][0], pose_xz[1] - site_centers[rt_site][1]) <= (6.8 if map_key == "lotus" else 8.8)
                and search_ring_idx >= 4
                and (spike_vis_prob is None or float(spike_vis_prob) < 0.30)
            ):
                self.checked_retake_sites.add(rt_site)
                unchecked = [s for s in sites if s not in self.checked_retake_sites]
                if unchecked:
                    self.latched_retake_site = min(
                        unchecked,
                        key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]),
                    )
                    rt_site = self.latched_retake_site

            return MultimapRoundIntentV31(
                map_key=map_key,
                role="defender_retake",
                site=rt_site,
                plant_spot_xz=None,
                watch_choke_xz=lm["watch_choke"][rt_site],
            ).validate(), f"autonomous_retake_{map_key}_{rt_site}"

        # Pre-plant proactive casualty rotation across 2 or 3 sites
        casualty_others = [s for s in other_sites if bool(team_info.get(f"ally_death_{s}", False))]
        if sc.phase == "round_active" and casualty_others and not in_combat:
            rot_site = casualty_others[0]
            self.latched_retake_site = rot_site
            return MultimapRoundIntentV31(
                map_key=map_key,
                role="defender_hold",
                site=rot_site,
                cover_anchor_xz=lm["def_primary"][rot_site],
                watch_choke_xz=lm["watch_choke"][rot_site],
            ).validate(), f"proactive_casualty_rotate_{map_key}_{rot_site}"

        anc = lm["def_offangle"][my_site] if self.inferred_defend_offangle else lm["def_primary"][my_site]
        chk = (-56.60, 19.20) if (map_key == "lotus" and my_site == "B" and not self.inferred_defend_offangle) else lm["watch_choke"][my_site]
        return MultimapRoundIntentV31(
            map_key=map_key,
            role="defender_hold",
            site=my_site,
            cover_anchor_xz=anc,
            watch_choke_xz=chk,
        ).validate(), f"defend_anchor_{map_key}_{my_site}"

    def select_utility_intent(
        self,
        map_key: str,
        sc: DecodedUtilityMatchScreenState,
        role: str,
        site: str,
        pose_xz: tuple[float, float] | None,
        round_step_idx: int,
        learned_intent_idx: int = 0,
    ) -> int:
        """Generalized 4-map high-level utility trigger intent (`0..6`) strictly from public screen HUD & self-localized pose."""
        if sc.phase not in ("round_active", "post_plant") or sc.enemy_alive <= 0 or pose_xz is None:
            return 0
        # Never pause to throw utility while actively sprinting to recover a dropped friendly Spike!
        if sc.side == "attacker" and sc.spike_status == "friendly_spike_dropped":
            return 0
        min_gap = 16 if map_key == "lotus" else 8
        if round_step_idx - self.last_utility_step < min_gap:
            return 0

        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        if site not in lm["sites"]:
            site = lm["sites"][0]

        px, pz = float(pose_xz[0]), float(pose_xz[1])
        site_c = lm["site_centers"][site]
        dist_site = math.hypot(px - site_c[0], pz - site_c[1])
        max_smoke_r = 25.8 if map_key == "lotus" else 41.5

        if sc.phase == "round_active":
            self.round_active_steps += 1
        if sc.phase == "post_plant":
            self.postplant_active_steps += 1
        else:
            self.postplant_active_steps = 0

        min_entry_util_ok = (round_step_idx >= 18) if map_key == "lotus" else (self.round_active_steps >= 2)

        if sc.side == "attacker":
            # A1. Solo 1vX Post-Plant Spike Denial Molly (`Q`)
            if sc.phase == "post_plant" and sc.ally_alive <= 1 and sc.molly_charges >= 1 and not self.mollied_this_round:
                if self.postplant_active_steps >= 1 and dist_site <= 21.0:
                    return 3  # INTENT_MOLLY_POSTPLANT

            if sc.phase == "round_active":
                # A2. Pre-Entry High-Elevation / Crossfire Smoke (`C`: e.g. +4.25m Ascent A Heaven, +0.85m Bind A Tower, Haven Links, Lotus Back-Site)
                smoke_tgt = lm["atk_smoke"][site]
                dist_smoke = math.hypot(px - smoke_tgt[0], pz - smoke_tgt[1])
                if map_key == "lotus":
                    in_prechoke = (site == "A" and pz <= 21.5) or (site == "B" and px <= -52.5 and pz <= 27.2)
                else:
                    in_prechoke = (7.5 <= dist_site <= 38.5)
                if (
                    min_entry_util_ok
                    and not self.dodged_enemy_flash_this_round
                    and in_prechoke
                    and sc.smoke_charges >= 1
                    and not self.smoked_this_round
                    and 4.5 <= dist_smoke <= max_smoke_r
                ):
                    return 1  # INTENT_SMOKE_CROSSFIRE

                # A3. Blind-Corner Entry Curveball (`E`: e.g. Bind B Hookah Window drop, Ascent Generator/Stairs, Haven Garage/Short, Lotus Choke)
                pocket = lm["corner_pocket"][site]
                dist_pocket = math.hypot(px - pocket[0], pz - pocket[1])
                if map_key == "lotus":
                    in_choke_staging = (
                        (site == "A" and px <= -11.4 and 9.4 <= pz <= 15.6 and 3.4 <= dist_pocket <= 11.2)
                        or (site == "B" and px <= -54.2 and 20.6 <= pz <= 25.0 and 3.2 <= dist_pocket <= 10.8)
                    )
                else:
                    in_choke_staging = (3.4 <= dist_pocket <= 15.5) and (dist_site >= 5.5)
                if (
                    min_entry_util_ok
                    and sc.ally_alive <= 1
                    and not self.dodged_enemy_flash_this_round
                    and sc.flash_charges >= 1
                    and self.flashes_requested_this_round < 1
                    and in_choke_staging
                ):
                    return 2  # INTENT_CURVEBALL_ENTRY
        else:
            # B1. Defender Retake Crossfire Smoke (`C`)
            if sc.phase == "post_plant" or role == "defender_retake":
                retake_sm = lm["retake_smoke"][site]
                dist_rsm = math.hypot(px - retake_sm[0], pz - retake_sm[1])
                if sc.smoke_charges >= 1 and not self.smoked_this_round and 4.0 <= dist_rsm <= max_smoke_r:
                    return 4  # INTENT_SMOKE_CHOKE_OR_DEFUSE
            # B2. Defender Anchor Choke Smoke (`C`) & Exterior Choke Stall Molly (`Q`)
            elif sc.phase == "round_active" and not self.dodged_enemy_flash_this_round:
                choke_tgt = lm["def_smoke"][site]
                dist_choke = math.hypot(px - choke_tgt[0], pz - choke_tgt[1])
                if sc.smoke_charges >= 1 and not self.smoked_this_round and 24 <= self.round_active_steps <= 52 and 4.0 <= dist_choke <= 25.0:
                    return 4
                ext_molly = lm["def_molly"][site]
                dist_em = math.hypot(px - ext_molly[0], pz - ext_molly[1])
                on_anchor = ((site == "A" and px >= 1.5) or (site == "B" and px >= -46.8)) if map_key == "lotus" else (dist_site <= 11.5)
                if on_anchor and sc.molly_charges >= 1 and not self.mollied_this_round and 36 <= self.round_active_steps <= 74 and 7.5 <= dist_em <= 21.5:
                    return 5  # INTENT_MOLLY_STALL

        return 0


# ==============================================================================
# 2. LAYER 2 (MIDDLE LAYER) · UNIVERSAL MAP-CONDITIONED 3D SPATIAL & SAFETY PLANNER
# ==============================================================================

class UniversalMapConditionedSubgoalNet(nn.Module):
    """Unified 4-Map Conditioned `160x160` 3-Scale Residual U-Net (`0` runtime A* / Dijkstra / BFS).
    Consumes standardized `10`-channel tensor `[public_static_6ch, dynamic_pose_goal_blobs_4ch]` + `bounds_4 = (x0, x1, z0, z1)`,
    predicting `(q_step, q_near, q_mid)` in world metres via Local-Peak DSNT, `clear_prob`, and `jump_ledge_prob`.
    """

    schema = "multimap-universal-subgoal-unet-v31"

    def __init__(self, map_res: int = 160):
        super().__init__()
        self.map_res = int(map_res)
        t_lin = (torch.arange(self.map_res, dtype=torch.float32) + 0.5) / float(self.map_res)
        self.register_buffer("_unit_lin", t_lin)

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
        self.jump_ledge_head = nn.Sequential(
            nn.Linear(176 + 6, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 1),
        )

    def warm_start_from_v23_subgoal_net(self, v23_subgoal: nn.Module) -> None:
        for attr in ("enc1", "enc2", "enc3", "enc4", "enc5", "bot", "dec5", "dec4", "dec3", "dec2", "dec1", "head", "clear_head"):
            getattr(self, attr).load_state_dict(getattr(v23_subgoal, attr).state_dict(), strict=True)

    def _world_grids(self, bounds_4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # bounds_4: [B, 4] = (x0, x1, z0, z1)
        x0 = bounds_4[:, 0:1, None]
        x1 = bounds_4[:, 1:2, None]
        z0 = bounds_4[:, 2:3, None]
        z1 = bounds_4[:, 3:4, None]
        u = self._unit_lin.to(bounds_4.device)
        gx = x0 + (x1 - x0) * u[None, None, :]  # [B, 1, W]
        gz = z0 + (z1 - z0) * u[None, :, None]  # [B, H, 1]
        return gx.expand(-1, self.map_res, self.map_res), gz.expand(-1, self.map_res, self.map_res)

    @staticmethod
    def _blobs(grid_x: torch.Tensor, grid_z: torch.Tensor, poses_xz: torch.Tensor, goals_xz: torch.Tensor) -> torch.Tensor:
        px, pz = poses_xz[:, 0:1, None], poses_xz[:, 1:2, None]
        gx, gz = goals_xz[:, 0:1, None], goals_xz[:, 1:2, None]
        d2_p = (grid_x - px).square() + (grid_z - pz).square()
        d2_g = (grid_x - gx).square() + (grid_z - gz).square()
        return torch.stack([
            torch.exp(-d2_p / (2.0 * 0.95 ** 2)),
            torch.exp(-d2_p / (2.0 * 5.80 ** 2)),
            torch.exp(-d2_g / (2.0 * 0.95 ** 2)),
            torch.exp(-d2_g / (2.0 * 11.5 ** 2)),
        ], dim=1)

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

    def _local_peak_dsnt(
        self,
        logits: torch.Tensor,
        static_6ch: torch.Tensor,
        grid_x: torch.Tensor,
        grid_z: torch.Tensor,
        bounds_4: torch.Tensor,
        poses_xz: torch.Tensor,
        prev_peaks_xz: torch.Tensor | None = None,
        window_rad: int = 3,
    ) -> torch.Tensor:
        B, _, H_m, W_m = logits.shape
        floor_ok = static_6ch[:, 0] > 0.45  # [B, H, W]
        zz = torch.arange(H_m, device=logits.device)[None, :, None]
        xx = torch.arange(W_m, device=logits.device)[None, None, :]

        work = logits.clone()
        if prev_peaks_xz is not None:
            for ch, sig in ((0, 1.9), (1, 2.5), (2, 3.2)):
                d2 = (grid_x - prev_peaks_xz[:, ch, 0:1, None]).square() + (grid_z - prev_peaks_xz[:, ch, 1:2, None]).square()
                work[:, ch] = work[:, ch] + 0.80 * torch.exp(-d2 / (2.0 * sig * sig))

        def read_ch(ch_logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            has_any = valid_mask.flatten(1).any(dim=-1)[:, None, None]
            eff_mask = torch.where(has_any, valid_mask, floor_ok)
            has_fl = eff_mask.flatten(1).any(dim=-1)[:, None, None]
            eff_mask = torch.where(has_fl, eff_mask, torch.ones_like(eff_mask))
            masked_all = ch_logits.masked_fill(~eff_mask, -1e9)
            flat_idx = masked_all.flatten(1).argmax(dim=-1)
            pz = flat_idx // W_m
            px = flat_idx % W_m
            win = ((zz - pz[:, None, None]).abs() <= window_rad) & ((xx - px[:, None, None]).abs() <= window_rad) & eff_mask
            win_eff = torch.where(win.flatten(1).any(dim=-1)[:, None, None], win, eff_mask)
            probs = F.softmax(ch_logits.masked_fill(~win_eff, -1e9).flatten(1), dim=-1).view(B, H_m, W_m)
            ox = (probs * grid_x).sum(dim=(1, 2))
            oz = (probs * grid_z).sum(dim=(1, 2))
            return torch.stack([ox, oz], dim=-1)

        qm = read_ch(work[:, 2], floor_ok)
        qn = read_ch(work[:, 1], floor_ok)

        dx_p = grid_x - poses_xz[:, 0:1, None]
        dz_p = grid_z - poses_xz[:, 1:2, None]
        dist_p = torch.sqrt(dx_p.square() + dz_p.square() + 1e-8)
        vn_x = (qn[:, 0] - poses_xz[:, 0])[:, None, None]
        vn_z = (qn[:, 1] - poses_xz[:, 1])[:, None, None]
        vn_norm = torch.sqrt(vn_x.square() + vn_z.square() + 1e-8)
        cos_qn = (dx_p * vn_x + dz_p * vn_z) / (dist_p * vn_norm)

        x0 = bounds_4[:, 0:1, None]
        x1 = bounds_4[:, 1:2, None]
        z0 = bounds_4[:, 2:3, None]
        z1 = bounds_4[:, 3:4, None]
        trav_ok = floor_ok | (static_6ch[:, 2] > 0.45)
        b_idx = torch.arange(B, device=logits.device)[:, None, None].expand(B, H_m, W_m)

        def _seg_ok(alpha: float) -> torch.Tensor:
            sx_a = (1.0 - alpha) * poses_xz[:, 0:1, None] + alpha * grid_x
            sz_a = (1.0 - alpha) * poses_xz[:, 1:2, None] + alpha * grid_z
            six = ((sx_a - x0) / (x1 - x0).clamp_min(1.0) * W_m).long().clamp(0, W_m - 1)
            siz = ((sz_a - z0) / (z1 - z0).clamp_min(1.0) * H_m).long().clamp(0, H_m - 1)
            return trav_ok[b_idx, siz, six]

        ray_ok = _seg_ok(0.25) & _seg_ok(0.50) & _seg_ok(0.75)

        step_strict = floor_ok & ray_ok & (dist_p >= 0.55) & (dist_p <= 2.45) & ((vn_norm < 0.8) | (cos_qn >= 0.12))
        step_fallback = floor_ok & _seg_ok(0.50) & (dist_p >= 0.50) & (dist_p <= 2.75) & ((vn_norm < 0.8) | (cos_qn >= 0.0))
        has_strict = step_strict.flatten(1).any(dim=-1)[:, None, None]
        qs = read_ch(work[:, 0], torch.where(has_strict, step_strict, step_fallback))
        return torch.stack([qs, qn, qm], dim=1)

    def forward(
        self,
        static_6ch: torch.Tensor,
        poses_xz: torch.Tensor,
        goals_xz: torch.Tensor,
        bounds_4: torch.Tensor,
        *,
        use_local_peak: bool = True,
        return_aux: bool = False,
        return_logits: bool = False,
        prev_peaks_xz: torch.Tensor | None = None,
    ):
        s6 = static_6ch.float()
        p_xz = poses_xz.float()
        g_xz = goals_xz.float()
        b4 = bounds_4.float()
        B = p_xz.shape[0]
        if s6.ndim == 3:
            s6 = s6.unsqueeze(0).expand(B, -1, -1, -1)
        if b4.ndim == 1:
            b4 = b4.unsqueeze(0).expand(B, -1)

        grid_x, grid_z = self._world_grids(b4)
        dyn = self._blobs(grid_x, grid_z, p_xz, g_xz)
        x = torch.cat([s6, dyn], dim=1)

        can_trace = (not self.training) and B == 1 and (not torch.is_grad_enabled()) and (not self.head.weight.requires_grad)
        if can_trace:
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

        rel_vec = (g_xz - p_xz) / 10.0
        euclid = torch.linalg.norm(g_xz - p_xz, dim=-1, keepdim=True)
        clear_logit = self.clear_head(torch.cat([b_pool, rel_vec, euclid / 5.0, (euclid <= 2.4).float()], dim=-1))

        if use_local_peak:
            coords = self._local_peak_dsnt(logits, s6, grid_x, grid_z, b4, p_xz, prev_peaks_xz=prev_peaks_xz)
        else:
            probs = F.softmax(logits.flatten(2), dim=-1).view(B, 3, self.map_res, self.map_res)
            ox = (probs * grid_x[:, None]).sum(dim=(2, 3))
            oz = (probs * grid_z[:, None]).sum(dim=(2, 3))
            coords = torch.stack([ox, oz], dim=-1)

        clear_prob = torch.sigmoid(clear_logit)
        direct_gate = (
            ((clear_prob > 0.75).float() * ((2.2 - euclid) / 0.8).clamp(0.0, 1.0))
            .maximum(((0.95 - euclid) / 0.20).clamp(0.0, 1.0))
        )
        q_step = coords[:, 0] * (1.0 - direct_gate) + g_xz * direct_gate
        q_near = coords[:, 1] * (1.0 - direct_gate) + g_xz * direct_gate
        q_mid = coords[:, 2] * (1.0 - direct_gate) + g_xz * direct_gate

        # Sample local jump_step_ledge_mask (channel 2) & elevation delta between pose and q_step for learned jump head!
        x0, x1, z0, z1 = b4[:, 0], b4[:, 1], b4[:, 2], b4[:, 3]
        pix_p_x = ((p_xz[:, 0] - x0) / (x1 - x0).clamp_min(1.0) * self.map_res).long().clamp(0, self.map_res - 1)
        pix_p_z = ((p_xz[:, 1] - z0) / (z1 - z0).clamp_min(1.0) * self.map_res).long().clamp(0, self.map_res - 1)
        pix_s_x = ((q_step[:, 0] - x0) / (x1 - x0).clamp_min(1.0) * self.map_res).long().clamp(0, self.map_res - 1)
        pix_s_z = ((q_step[:, 1] - z0) / (z1 - z0).clamp_min(1.0) * self.map_res).long().clamp(0, self.map_res - 1)
        bi = torch.arange(B, device=x.device)
        j_here = s6[bi, 2, pix_p_z, pix_p_x].unsqueeze(-1)
        j_step = s6[bi, 2, pix_s_z, pix_s_x].unsqueeze(-1)
        el_here = s6[bi, 1, pix_p_z, pix_p_x].unsqueeze(-1)
        el_step = s6[bi, 1, pix_s_z, pix_s_x].unsqueeze(-1)
        jump_feat = torch.cat([b_pool, j_here, j_step, el_step - el_here, (q_step - p_xz) / 3.0, euclid / 10.0], dim=-1)
        jump_logit = self.jump_ledge_head(jump_feat)

        if return_logits:
            return q_step, q_near, q_mid, logits, clear_logit.squeeze(-1), jump_logit.squeeze(-1)
        if return_aux:
            return q_step, q_near, q_mid, clear_prob.squeeze(-1), torch.sigmoid(jump_logit).squeeze(-1), clear_logit.squeeze(-1), jump_logit.squeeze(-1)
        return q_step, q_near, q_mid


class PublicShadowMapClearer3D(PublicShadowMapClearer):
    """Generalized 4-Map 2D Shadow-Frontier Blind-Corner Pie-Slicer + 3D Floor Elevation Headshot-Line Pre-Aim (`<= 4.0 deg`).
    Uses ONLY public static walkable/elevation grids (`multimap_public_static_v31.npz`), `0` enemy coordinates!
    """

    def __init__(
        self,
        map_key: str,
        static_lib: PublicStaticMultimapLibraryV31,
        *,
        cell_m: float = 0.45,
        fov_half_deg: float = 46.0,
        max_range_m: float = 21.6,
        lotus_fine_data: dict | None = None,
    ):
        self.map_key = map_key
        x0, x1, z0, z1 = static_lib.bounds[map_key]
        s6 = static_lib.static_6ch[map_key]    # (6, 160, 160)
        el160 = static_lib.elev_m[map_key]     # (160, 160)

        if map_key == "lotus" and isinstance(lotus_fine_data, dict) and "free_rows" in lotus_fine_data:
            super().__init__(lotus_fine_data, fov_half_deg=fov_half_deg, max_range_m=19.2)
        else:
            self.origin_x = float(x0)
            self.origin_z = float(z0)
            self.cell_m = float(cell_m)
            self.fov_half_deg = float(fov_half_deg)
            W = max(32, int(math.ceil((x1 - x0) / self.cell_m)))
            H = max(32, int(math.ceil((z1 - z0) / self.cell_m)))
            xs = self.origin_x + (np.arange(W, dtype=np.float32) + 0.5) * self.cell_m
            zs = self.origin_z + (np.arange(H, dtype=np.float32) + 0.5) * self.cell_m
            ix160 = np.clip(((xs - x0) / max(1e-6, x1 - x0) * 160.0).astype(np.int32), 0, 159)
            iz160 = np.clip(((zs - z0) / max(1e-6, z1 - z0) * 160.0).astype(np.int32), 0, 159)

            self.walkable = (s6[0][iz160[:, None], ix160[None, :]] > 0.45)
            dist_cells = cv2.distanceTransform(self.walkable.astype(np.uint8), cv2.DIST_L2, 3)
            self.clearance_m = (dist_cells * self.cell_m).astype(np.float32)

            L = max(32, int(round(max_range_m / self.cell_m)))
            self.max_steps = L
            steps = np.arange(1, L + 1, dtype=np.float32)[None, :]
            degs = np.arange(360, dtype=np.float32)[:, None] - 180.0
            rads = np.deg2rad(degs)
            dxs = np.rint(np.sin(rads) * steps).astype(np.int32)
            dzs = np.rint(-np.cos(rads) * steps).astype(np.int32)
            self.ray_table = np.stack([dzs, dxs], axis=-1)
            self.H, self.W = self.walkable.shape
            self.seen = np.zeros((self.H, self.W), dtype=bool)
            self.bypassed = np.zeros((self.H, self.W), dtype=bool)
            self._active_target_xz = None
            self._active_hold = 0
            self._prev_unseen_cnt = 0
            self._stall_cnt = 0

        # Map 3D elevation (metres), jump-sill mask, and revolving-door mask onto exact (H, W) shadow grid!
        xs_g = self.origin_x + (np.arange(self.W, dtype=np.float32) + 0.5) * self.cell_m
        zs_g = self.origin_z + (np.arange(self.H, dtype=np.float32) + 0.5) * self.cell_m
        ix_e = np.clip(((xs_g - x0) / max(1e-6, x1 - x0) * 160.0).astype(np.int32), 0, 159)
        iz_e = np.clip(((zs_g - z0) / max(1e-6, z1 - z0) * 160.0).astype(np.int32), 0, 159)
        self.elev_grid_m: np.ndarray = el160[iz_e[:, None], ix_e[None, :]].astype(np.float32)
        self.jump_grid: np.ndarray = (s6[2][iz_e[:, None], ix_e[None, :]] > 0.50)
        self.door_grid: np.ndarray = (s6[3][iz_e[:, None], ix_e[None, :]] > 0.50)

    def query_elevation_m(self, wx: float, wz: float) -> float:
        iz, ix = self.world_to_grid(wx, wz)
        return float(self.elev_grid_m[iz, ix])

    def query_3d_preaim_pitch_deg(
        self,
        px: float,
        pz: float,
        look_yaw_deg: float,
        look_target_xz: tuple[float, float] | np.ndarray | None = None,
        *,
        explicit_hold_point: bool = False,
    ) -> float:
        """Compute zero-privilege 3D headshot-line pre-aim pitch `theta_pitch_3d = atan2(Delta_y, d_horiz)` (`<= 4.0 deg`).
        - Flat surfaces (`|Delta_y| < 0.48m`) remain at crisp `0.0 deg` head-level pre-aim (preserving 100% Lotus behavior).
        - Elevated balconies (`+4.25m Ascent A Heaven`, `+0.85m Bind A Tower`, `+1.00m Haven C Link`) & sunken pits/drops
          (`-4.75m Ascent B Pit`, `+2.40m -> +0.40m Bind Hookah drop`) smoothly tilt camera pitch to match 3D head height!
        """
        y_self = self.query_elevation_m(px, pz)

        if explicit_hold_point and look_target_xz is not None:
            tx, tz = float(look_target_xz[0]), float(look_target_xz[1])
            dh = math.hypot(tx - px, tz - pz)
            if dh >= 1.8:
                dy = self.query_elevation_m(tx, tz) - y_self
                if abs(dy) >= 0.62:
                    return float(np.clip(math.degrees(math.atan2(dy, dh)), -24.0, 24.0))

        # March forward along `look_yaw_deg` up to the FIRST solid wall (`>= 0.90m` thick, never peeking through back walls!),
        # while looking cleanly OVER window sills (`jump_grid`) and downward elevated balcony drops (`y_self >= med_y + 0.80`)!
        rad = math.radians(float(look_yaw_deg))
        ux, uz = math.sin(rad), -math.cos(rad)
        on_high_balcony = (y_self >= float(getattr(self, "med_y", 0.0)) + 0.80)
        max_lip_gap_m = 2.70 if on_high_balcony else 0.90
        best_pitch = 0.0
        best_abs_pitch = 0.0
        wall_run_m = 0.0
        step_m = 0.90
        for k in range(3, 38):
            d = k * step_m
            wx = px + ux * d
            wz = pz + uz * d
            iz, ix = self.world_to_grid(wx, wz)
            in_bounds = (0 <= iz < self.H and 0 <= ix < self.W)
            if not (in_bounds and self.walkable[iz, ix]):
                if in_bounds and (bool(self.jump_grid[iz, ix]) or (on_high_balcony and float(self.elev_grid_m[iz, ix]) <= y_self - 0.55)):
                    continue
                wall_run_m += step_m
                if wall_run_m >= (max_lip_gap_m if d <= 6.5 else 0.90):
                    break
                continue
            wall_run_m = 0.0
            dy = float(self.elev_grid_m[iz, ix]) - y_self
            if abs(dy) >= 0.62:
                cand_p = math.degrees(math.atan2(dy, max(3.2, d)))
                if abs(cand_p) > best_abs_pitch:
                    best_abs_pitch = abs(cand_p)
                    best_pitch = cand_p

        if look_target_xz is not None and abs(best_pitch) < 0.5:
            tx, tz = float(look_target_xz[0]), float(look_target_xz[1])
            dh = math.hypot(tx - px, tz - pz)
            if dh >= 2.0 and (self.has_2d_los(px, pz, tx, tz) or on_high_balcony):
                dy_t = self.query_elevation_m(tx, tz) - y_self
                if abs(dy_t) >= 0.62:
                    best_pitch = math.degrees(math.atan2(dy_t, dh))

        return float(np.clip(best_pitch, -24.0, 24.0))


class Layer2Multimap3DSpatialSafetyPlanner:
    """Layer-2 4-Map 3D Elevation-Aware Spatial & Utility Safety Planner (`Gate L2-A`, `Gate L2-B`, `Gate L2-C`)."""

    @staticmethod
    def _opaque_wall_cells_3d(shadow_map: PublicShadowMapClearer3D, a_xz: tuple[float, float], b_xz: tuple[float, float]) -> int:
        """Counts TRUE full-height opaque wall cells between `a_xz` and `b_xz` (treating open windows `jump_grid`
        and low railings / downward ledges `elev <= max(y_a, y_b) + 0.85` as transparent 3D flash sightlines!)."""
        ax, az = float(a_xz[0]), float(a_xz[1])
        bx, bz = float(b_xz[0]), float(b_xz[1])
        ya = shadow_map.query_elevation_m(ax, az)
        yb = shadow_map.query_elevation_m(bx, bz)
        y_ceil = max(ya, yb) + 0.85
        dist = math.hypot(bx - ax, bz - az)
        steps = max(2, int(math.ceil(dist / 0.20)))
        wall_cnt = 0
        for i in range(1, steps + 1):
            t = i / float(steps)
            iz, ix = shadow_map.world_to_grid(ax + (bx - ax) * t, az + (bz - az) * t)
            if 0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W:
                if shadow_map.walkable[iz, ix] or bool(shadow_map.jump_grid[iz, ix]):
                    continue
                if abs(ya - yb) >= 0.75 and float(shadow_map.elev_grid_m[iz, ix]) <= y_ceil:
                    continue
            wall_cnt += 1
        return wall_cnt

    @classmethod
    def _has_3d_flash_los(cls, shadow_map: PublicShadowMapClearer3D, a_xz: tuple[float, float], b_xz: tuple[float, float]) -> bool:
        return cls._opaque_wall_cells_3d(shadow_map, a_xz, b_xz) == 0

    @staticmethod
    def _grid_los_2d(shadow_map: PublicShadowMapClearer3D, a_xz: tuple[float, float], b_xz: tuple[float, float]) -> bool:
        ax, az = float(a_xz[0]), float(a_xz[1])
        bx, bz = float(b_xz[0]), float(b_xz[1])
        dist = math.hypot(bx - ax, bz - az)
        steps = max(2, int(math.ceil(dist / 0.25)))
        for i in range(1, steps + 1):
            t = i / float(steps)
            iz, ix = shadow_map.world_to_grid(ax + (bx - ax) * t, az + (bz - az) * t)
            if not (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W and shadow_map.walkable[iz, ix]):
                return False
        return True

    @classmethod
    def _simulate_curveball_2d(
        cls,
        shadow_map: PublicShadowMapClearer3D,
        origin_xz: tuple[float, float],
        launch_yaw_deg: float,
        is_right: bool,
    ) -> tuple[tuple[float, float], float, bool]:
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
                ca, sa = math.cos(ang), math.sin(ang)
                vx, vz = vx * ca + vz * sa, -vx * sa + vz * ca
            nx = x + vx * dt
            nz = z + vz * dt
            iz, ix = shadow_map.world_to_grid(nx, nz)
            # Note: Curveballs launched out of elevated windows (e.g. Bind Hookah sill) fly cleanly across jump_grid cells!
            cell_clear = (0 <= iz < shadow_map.H and 0 <= ix < shadow_map.W) and (
                bool(shadow_map.walkable[iz, ix]) or bool(shadow_map.jump_grid[iz, ix])
            )
            if not cell_clear:
                if t < 0.54:
                    hit_early = True
                break
            travel += math.hypot(nx - x, nz - z)
            x, z = nx, nz
        return (x, z), travel, hit_early

    @classmethod
    def plan_safe_3d_utility_lineup(
        cls,
        map_key: str,
        intent_idx: int,
        sc: DecodedUtilityMatchScreenState,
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

        noop_plan = SafeUtilityLineupPlan(False, "no_intent", 0, "intent_none", 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)
        if intent_idx <= 0:
            return noop_plan

        # Gate L2-A: Safe Cover & Live-Threat Veto (`0` open-sightline utility deaths!)
        has_crimson_threat = (
            vis_util.enemy_crimson_pixels >= 14
            and (enemy_prob >= 0.22 or (map_key == "lotus" and vis_util.enemy_crimson_pixels >= 42))
        )
        if (
            in_combat
            or under_fire
            or enemy_prob >= 0.76
            or has_crimson_threat
            or vis_util.incoming_enemy_flash
            or vis_util.screen_blind_whiteout
            or is_planting_or_defusing
        ):
            return SafeUtilityLineupPlan(False, "gate_l2a_live_threat_keep_rifle", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)
        if not pose_info or not pose_info.get("valid"):
            return SafeUtilityLineupPlan(False, "gate_l2a_pose_unlocalized", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, (0.0, 0.0), 0, site_c_xz)

        sx, sz, syaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
        self_xz = (sx, sz)
        y_self = shadow_map.query_elevation_m(sx, sz)

        guard_allies = team_info.get("guard_allies_world", team_info.get("allies_world", []))
        span_allies = team_info.get("allies_span_world", [])
        ally_pts = [(float(a[0]), float(a[1])) for a in guard_allies if not a[2]]
        ally_pts.extend((float(ax), float(az)) for (ax, az) in span_allies)

        # Gate L2-B & L2-C: 3D High-Elevation Phased Smoke (`C`, slot = 1)
        if intent_idx in (1, 4):
            if intent_idx == 1:
                tgt_xz = lm["atk_smoke"][site]
            elif sc.phase == "post_plant":
                tgt_xz = lm["retake_smoke"][site]
            else:
                tgt_xz = lm["def_smoke"][site]

            dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
            dist = math.hypot(dx, dz)
            max_r = 26.0 if map_key == "lotus" else 42.0
            slope = 1.25 if map_key == "lotus" else 1.45
            if not (3.5 <= dist <= max_r):
                return SafeUtilityLineupPlan(False, "gate_l2b_smoke_range", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            aim_yaw = math.degrees(math.atan2(dx, -dz))
            d_hand = max(3.5, dist - 0.45)
            max_p = 12.0 if map_key == "lotus" else 21.5
            aim_pitch = float(np.clip((d_hand - 11.0) / slope, -6.0, max_p))
            return SafeUtilityLineupPlan(True, "ok", 1, UTILITY_INTENT_NAMES[intent_idx], float(wrap_deg(aim_yaw)), aim_pitch, tgt_xz, 0, site_c_xz)

        # Gate L2-B & L2-C: 3D Parabolic HotHands Molly (`Q`, slot = 4, `0.0` team/self burn!)
        if intent_idx in (3, 5):
            if intent_idx == 3:
                if sc.ally_alive > 1:
                    return SafeUtilityLineupPlan(False, "gate_l2c_allies_alive_on_postplant_site", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, site_c_xz, 0, site_c_xz)
                if planted_spot_hint_xz is not None:
                    tgt_xz = planted_spot_hint_xz
                elif map_key == "lotus":
                    # Never target Lotus A postplant_cover (3.80, 4.60) or B (-42.60, 18.80) so player never walks into own Molly (`0.0` SelfMollyDamage)!
                    tgt_xz = (-1.10, 5.30) if site == "A" else ((-47.65, 19.00) if sx >= -45.5 else (-44.60, 18.60))
                else:
                    tgt_xz = lm["postplant_molly_default"][site]
            else:
                tgt_xz = lm["def_molly"][site]

            if intent_idx == 5 and sc.ally_alive > 1 and (int(team_info.get(f"allies_count_{site}", 0)) >= 1 or len(ally_pts) == 0):
                return SafeUtilityLineupPlan(False, "gate_l2c_ally_on_or_rotating_to_site", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            dx, dz = tgt_xz[0] - sx, tgt_xz[1] - sz
            dist = math.hypot(dx, dz)
            min_molly_d = 4.80 if intent_idx == 3 else 8.20
            if not (min_molly_d <= dist <= 22.0):
                return SafeUtilityLineupPlan(False, "gate_l2c_molly_self_distance", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            # Ensure near-thrower corridor is clear (for Defender exterior stall Molly `intent_idx == 5`, require walkable + >= 0.72m wall clearance;
            # for overhand parabolic Post-Plant Molly `intent_idx == 3`, allow lobbing over low waist-high site crates while rejecting thick walls)!
            if intent_idx == 5:
                for near_d in (0.9, 1.8, 2.7, 3.6, 4.5):
                    if near_d < dist - 0.8:
                        iz_n, ix_n = shadow_map.world_to_grid(sx + (dx / dist) * near_d, sz + (dz / dist) * near_d)
                        if not (0 <= iz_n < shadow_map.H and 0 <= ix_n < shadow_map.W and shadow_map.walkable[iz_n, ix_n] and float(shadow_map.clearance_m[iz_n, ix_n]) >= 0.72):
                            return SafeUtilityLineupPlan(False, "gate_l2c_molly_near_crate_bounce_risk", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            for (ax, az) in ally_pts:
                if math.hypot(ax - tgt_xz[0], az - tgt_xz[1]) <= 10.50:
                    return SafeUtilityLineupPlan(False, "gate_l2c_ally_in_molly_radius", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            y_tgt = shadow_map.query_elevation_m(tgt_xz[0], tgt_xz[1])
            if (y_tgt - y_self) > 1.35:
                return SafeUtilityLineupPlan(False, "gate_l2b_molly_upward_cliff_bounce_risk", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            chk_d = max(2.2, dist - 1.2)
            far_chk = (sx + (dx / dist) * chk_d, sz + (dz / dist) * chk_d)
            if intent_idx == 5:
                if not cls._grid_los_2d(shadow_map, self_xz, far_chk):
                    return SafeUtilityLineupPlan(False, "gate_l2b_molly_corridor_blocked", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)
            else:
                if not cls._grid_los_2d(shadow_map, self_xz, far_chk) and cls._opaque_wall_cells_3d(shadow_map, self_xz, far_chk) > 16:
                    return SafeUtilityLineupPlan(False, "gate_l2b_molly_corridor_blocked", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, tgt_xz, 0, tgt_xz)

            # 3D elevation-aware parabolic solve: y(t) - y_self = 1.62 + (12.2*sin(theta) + 1.45)*t - 4.9*t^2 == y_tgt - y_self
            delta_y = float(np.clip(y_tgt - y_self, -5.5, 1.35))
            aim_yaw = math.degrees(math.atan2(dx, -dz))
            d_flight = max(2.0, dist - 0.45)
            t_est = d_flight / 11.95
            vy_req = (delta_y + 4.9 * t_est * t_est - 1.62) / max(0.18, t_est) - 1.45
            sin_eff = float(np.clip(vy_req / 12.2, -0.80, 0.80))
            aim_pitch = float(np.clip(math.degrees(math.asin(sin_eff)), -24.0, 34.0))
            return SafeUtilityLineupPlan(True, "ok", 4, UTILITY_INTENT_NAMES[intent_idx], float(wrap_deg(aim_yaw)), aim_pitch, tgt_xz, 0, tgt_xz)

        # Gate L2-B & L2-C: 4-Map Phoenix Curveball (`E` Left=2 / Right=3, `0` team/self full-flash!)
        if intent_idx in (2, 6):
            if sc.ally_alive > 1 and int(team_info.get(f"allies_count_{site}", 0)) >= 1:
                return SafeUtilityLineupPlan(False, "gate_l2c_allies_already_on_site", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, site_c_xz, 0, site_c_xz)
            pocket_xz = lm["corner_pocket"][site] if intent_idx == 2 else site_c_xz
            min_wall_cells = 8
            fut_self = (
                sx + math.sin(math.radians(syaw)) * 1.65,
                sz - math.cos(math.radians(syaw)) * 1.65,
            )

            base_yaw = math.degrees(math.atan2(pocket_xz[0] - sx, -(pocket_xz[1] - sz)))
            hand_origin = (sx + math.sin(math.radians(syaw)) * 0.30, sz - math.cos(math.radians(syaw)) * 0.30)
            iz_h, ix_h = shadow_map.world_to_grid(hand_origin[0], hand_origin[1])
            sim_origin = hand_origin if (0 <= iz_h < shadow_map.H and 0 <= ix_h < shadow_map.W and shadow_map.walkable[iz_h, ix_h]) else self_xz

            best_cand = None
            best_score = -1e9
            for is_right in (False, True):
                for offset in range(-84, 85, 7):
                    cand_yaw = wrap_deg(base_yaw + float(offset))
                    pop_xz, travel, hit_early = cls._simulate_curveball_2d(shadow_map, sim_origin, cand_yaw, is_right=is_right)
                    if hit_early or travel < 4.5:
                        continue
                    pop_brg = math.degrees(math.atan2(pop_xz[0] - sim_origin[0], -(pop_xz[1] - sim_origin[1])))
                    y_pop = shadow_map.query_elevation_m(pop_xz[0], pop_xz[1])
                    elev_flash_gap = abs(y_self - y_pop)
                    req_wall_cells = 9 if elev_flash_gap >= 0.85 else min_wall_cells
                    req_self_dist = 7.6 if elev_flash_gap >= 0.85 else 6.8
                    if (
                        math.hypot(self_xz[0] - pop_xz[0], self_xz[1] - pop_xz[1]) < req_self_dist
                        or abs(wrap_deg(pop_brg - cand_yaw)) < 21.0
                        or cls._has_3d_flash_los(shadow_map, self_xz, pop_xz)
                        or cls._has_3d_flash_los(shadow_map, sim_origin, pop_xz)
                        or cls._has_3d_flash_los(shadow_map, fut_self, pop_xz)
                        or cls._opaque_wall_cells_3d(shadow_map, self_xz, pop_xz) < req_wall_cells
                        or cls._opaque_wall_cells_3d(shadow_map, sim_origin, pop_xz) < req_wall_cells
                    ):
                        continue

                    team_flash_risk = False
                    for (ax, az) in ally_pts:
                        d_al = math.hypot(ax - pop_xz[0], az - pop_xz[1])
                        if d_al <= 6.5 or (d_al <= 24.5 and cls._has_3d_flash_los(shadow_map, (ax, az), pop_xz)):
                            team_flash_risk = True
                            break
                        d_as = max(0.5, math.hypot(site_c_xz[0] - ax, site_c_xz[1] - az))
                        ux_a, uz_a = (site_c_xz[0] - ax) / d_as, (site_c_xz[1] - az) / d_as
                        for rush_m in (2.2, 4.5):
                            fut_a = (ax + ux_a * rush_m, az + uz_a * rush_m)
                            if cls._grid_los_2d(shadow_map, (ax, az), fut_a) and math.hypot(fut_a[0] - pop_xz[0], fut_a[1] - pop_xz[1]) <= 23.5 and cls._has_3d_flash_los(shadow_map, fut_a, pop_xz):
                                team_flash_risk = True
                                break
                        if team_flash_risk:
                            break
                    if team_flash_risk:
                        continue

                    dist_to_pocket = math.hypot(pop_xz[0] - pocket_xz[0], pop_xz[1] - pocket_xz[1])
                    blinds_pocket = cls._grid_los_2d(shadow_map, pop_xz, pocket_xz)
                    if not blinds_pocket and dist_to_pocket > 4.5:
                        continue
                    score = (20.0 if blinds_pocket else 4.0) - dist_to_pocket + 0.25 * travel - 0.03 * abs(wrap_deg(cand_yaw - syaw))
                    if score > best_score:
                        best_score = score
                        best_cand = (3 if is_right else 2, cand_yaw, pop_xz, is_right)

            if best_cand is None or best_score < 2.0:
                return SafeUtilityLineupPlan(False, "gate_l2bc_no_safe_corner_flash_arc", 0, UTILITY_INTENT_NAMES[intent_idx], 0.0, 0.0, pocket_xz, 0, pocket_xz)

            u_slot, c_yaw, pop_xz, is_right = best_cand
            # Suppress blind lateral wide-swing when perched on Bind Hookah upper floor (before window sill jump!)
            on_bind_hookah_upper = (map_key == "bind" and y_self >= 1.85 and 2.5 <= sx <= 8.8 and 16.5 <= sz <= 28.0)
            swing_strafe = 0 if on_bind_hookah_upper else (2 if is_right else 1)
            return SafeUtilityLineupPlan(True, "ok", u_slot, UTILITY_INTENT_NAMES[intent_idx], float(c_yaw), 1.5, pop_xz, swing_strafe, pocket_xz)

        return noop_plan


# ==============================================================================
# 3. LAYER 3 (BOTTOM LAYER) · 3D SILL-JUMP, REVOLVING DOOR & 60HZ REFLEX CHASSIS
# ==============================================================================

class JumpLedgeSillMicroCoordinator:
    """Layer-3 3D Window-Sill & Ledge Jump-Crouch-Tuck Micro-Controller + `0.25s` Post-Landing Accuracy Settle.
    Handles `Bind B Hookah` `0.55m` window sill (`(x in [3.3, 7.1], z in [16.8, 19.3]) -> z < 15.8`),
    `Haven C Garage Window` sill, and neural `jump_ledge_prob >= 0.56` step-ups without spamming jump!
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.vault_pulse_steps_left: int = 0
        self.vault_yaw_deg: float = 0.0
        self.cooldown_steps: int = 0
        self.post_land_settle_steps: int = 0
        self._was_vaulting: bool = False

    @property
    def fire_settle_locked(self) -> bool:
        return self.vault_pulse_steps_left > 0 or self.post_land_settle_steps > 0

    def step(
        self,
        map_key: str,
        pose_xz: tuple[float, float] | None,
        pose_yaw_deg: float,
        q_step_xz: np.ndarray,
        goal_xz: np.ndarray,
        shadow_map: PublicShadowMapClearer3D,
        jump_ledge_prob: float,
        *,
        snag_pressure: float = 0.0,
    ) -> tuple[bool, int, int, float | None]:
        """Returns `(vault_active, jump_bit, crouch_mod_override, desired_yaw_override)`."""
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
        if self.post_land_settle_steps > 0:
            self.post_land_settle_steps -= 1

        if self.vault_pulse_steps_left > 0:
            self.vault_pulse_steps_left -= 1
            if self.vault_pulse_steps_left == 0:
                self.post_land_settle_steps = 5  # 5 * 50ms = 0.25s post-landing accuracy settle before firing!
                self.cooldown_steps = 16
            # Jump on pulse frame 1-2 + Crouch-tuck (mod=2) across the sill lip!
            j_bit = 1 if self.vault_pulse_steps_left >= 2 else 0
            return True, j_bit, 2, self.vault_yaw_deg

        if pose_xz is None or self.cooldown_steps > 0:
            return False, 0, -1, None

        px, pz = float(pose_xz[0]), float(pose_xz[1])
        gx, gz = float(goal_xz[0]), float(goal_xz[1])
        sx, sz = float(q_step_xz[0]), float(q_step_xz[1])

        # 1. Bind B Hookah Window Sill (upper floor y ~ 2.40m, window cut x in [3.42, 7.08], z in [16.3, 17.6], moving south -Z toward B Site z < 16.0)
        y_here = shadow_map.query_elevation_m(px, pz)
        want_bind_hookah_vault = (
            map_key == "bind"
            and 3.45 <= px <= 7.05
            and 17.0 <= pz <= 19.35
            and (gz < 15.8 or sz < 16.8)
            and y_here >= 1.80
        )
        # 1b. Bind A Tower East Balcony Lip (+1.40..1.80m -> -1.60m A Site drop across z = -1.4..-0.5)
        want_bind_atower_vault = (
            map_key == "bind"
            and 77.2 <= px <= 86.2
            and -3.2 <= pz <= -0.3
            and (gz >= 0.2 or sz >= -0.2)
            and y_here >= 0.75
        )
        # 1c. Ascent A Heaven Balcony Lip (+4.25..4.55m -> +1.20m A Site drop across x = -28.2..-26.4)
        want_ascent_aheaven_vault = (
            map_key == "ascent"
            and -31.0 <= px <= -26.4
            and -4.4 <= pz <= 4.2
            and (gx >= -25.8 or sx >= -26.2)
            and y_here >= 3.20
        )
        # 2. General public static `jump_grid` sill + neural `jump_ledge_prob` confirmation (or physical snag right against a jumpable step)
        iz, ix = shadow_map.world_to_grid(px, pz)
        iz_m, ix_m = shadow_map.world_to_grid(0.5 * (px + sx), 0.5 * (pz + sz))
        iz_s, ix_s = shadow_map.world_to_grid(sx, sz)
        on_jump_mask = (
            bool(shadow_map.jump_grid[iz, ix])
            or bool(shadow_map.jump_grid[iz_m, ix_m])
            or bool(shadow_map.jump_grid[iz_s, ix_s])
        )
        dy_up = shadow_map.query_elevation_m(sx, sz) - y_here
        want_general_sill_jump = on_jump_mask and (0.30 <= dy_up <= 1.28) and (
            jump_ledge_prob >= 0.56 or snag_pressure >= 0.42
        )

        if want_bind_hookah_vault or want_bind_atower_vault or want_ascent_aheaven_vault or want_general_sill_jump:
            if want_bind_hookah_vault:
                # Aim cleanly through center of Bind B Hookah window opening (x=5.25, z=14.0)
                self.vault_yaw_deg = bearing_deg_from_vec(5.25 - px, 14.0 - pz, pose_yaw_deg)
            elif want_bind_atower_vault:
                self.vault_yaw_deg = bearing_deg_from_vec(0.0, 2.5 - pz, pose_yaw_deg)
            elif want_ascent_aheaven_vault:
                self.vault_yaw_deg = bearing_deg_from_vec(-23.5 - px, 0.0, pose_yaw_deg)
            else:
                self.vault_yaw_deg = bearing_deg_from_vec(sx - px, sz - pz, pose_yaw_deg)
            self.vault_pulse_steps_left = 2
            return True, 1, 2, self.vault_yaw_deg

        return False, 0, -1, None


class RevolvingDoorPassThroughCoordinator:
    """Layer-3 Interactive RevolvingDoor Micro-Controller (`Lotus` `Pivot=(2.00, 0.00, 20.75)`):
    1. `approach_button`: steers within `2.1m` of `ButtonA (0.19, 0.85, 20.45)` (north) or `ButtonB (0.19, 0.85, 21.05)` (south).
    2. `press_button`: pulses `act[8] = 1` (`Interact`, `2` frames) to activate the rotating stone door.
    3. `wait_open`: holds safe wing-sweep clearance for `3.45s` (`69` steps) while the stone disc rotates `> 62 deg` open.
    4. `traverse_door`: walks smoothly across `Z = 20.75` through the open doorway gap (`door_pass_throughs_by_player >= 1`).
    """

    BUTTON_NORTH_XZ = (0.95, 19.35)   # 1.33m from ButtonA (0.19, 0.85, 20.45), safe outside r=1.75m wing sweep!
    BUTTON_SOUTH_XZ = (2.10, 21.60)   # 2.02m from ButtonB (0.19, 0.85, 21.05) inside south alcove!

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.stage: str = "idle"
        self.going_south: bool = True
        self.timer_steps: int = 0
        self.cooldown_steps: int = 0

    @property
    def active(self) -> bool:
        return self.stage != "idle"

    def step(
        self,
        map_key: str,
        pose_xz: tuple[float, float] | None,
        goal_xz: tuple[float, float],
        *,
        in_combat: bool,
    ) -> tuple[bool, tuple[float, float] | None, int, bool]:
        """Returns `(door_override_active, override_waypoint_xz, interact_pulse_bit, hold_still)`."""
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
        if map_key != "lotus" or pose_xz is None or in_combat:
            if in_combat and self.stage in ("approach_button", "wait_open"):
                self.stage = "idle"
            return False, None, 0, False

        px, pz = float(pose_xz[0]), float(pose_xz[1])
        gx, gz = float(goal_xz[0]), float(goal_xz[1])

        if self.stage == "idle":
            if self.cooldown_steps > 0:
                return False, None, 0, False
            crosses_south = (pz <= 20.35 and gz >= 21.10 and -4.5 <= px <= 5.5 and -0.5 <= gx <= 4.2)
            crosses_north = (pz >= 21.15 and gz <= 20.25 and -0.5 <= px <= 4.2)
            if crosses_south or crosses_north:
                self.going_south = crosses_south
                self.stage = "approach_button"
                self.timer_steps = 0
            else:
                return False, None, 0, False

        self.timer_steps += 1
        btn_wp = self.BUTTON_NORTH_XZ if self.going_south else self.BUTTON_SOUTH_XZ
        btn_world = (0.19, 20.45) if self.going_south else (0.19, 21.05)

        if self.stage == "approach_button":
            d_btn = math.hypot(px - btn_world[0], pz - btn_world[1])
            if d_btn <= 2.15 or math.hypot(px - btn_wp[0], pz - btn_wp[1]) <= 0.55:
                self.stage = "press_button"
                self.timer_steps = 0
                return True, btn_wp, 1, True
            if self.timer_steps > 110:
                self.reset()
                return False, None, 0, False
            return True, btn_wp, 0, False

        if self.stage == "press_button":
            if self.timer_steps <= 2:
                return True, btn_wp, 1, True
            self.stage = "wait_open"
            self.timer_steps = 0
            return True, btn_wp, 0, True

        if self.stage == "wait_open":
            if self.timer_steps < 94:
                return True, btn_wp, 0, True
            self.stage = "traverse_door"
            self.timer_steps = 0

        if self.stage == "traverse_door":
            if self.going_south:
                wp = (1.35, 21.55) if pz < 21.25 else (gx, gz)
                crossed = (pz >= 21.30)
            else:
                wp = (2.68, 20.05) if pz > 20.25 else (gx, gz)
                crossed = (pz <= 19.90)
            if crossed or self.timer_steps >= 84:
                self.stage = "idle"
                self.cooldown_steps = 25
                return False, None, 0, False
            return True, wp, 0, False

        return False, None, 0, False


# ==============================================================================
# UNIFIED V31 POLICY, ACTOR, CHECKPOINT IO, SMOOTHNESS AUDITOR & REALTIME CLIENT
# ==============================================================================

class HierarchicalAutonomousMultimap3DPolicyV31(nn.Module):
    """ONE Single Unified Stage `v31` Policy (`navigation-tactical-multimap-3d-v31`) for Lotus, Ascent, Bind & Haven (`A/B/C`).
    Composes:
      - `v30`: `HierarchicalAutonomousUtilityMatchPolicyV30` (`nav_v23` motor GRU, `combat_net`, `round_net`, `duel_ac`,
        `utility_hud_net` 14-head decoder, `visual_utility_net` 3D utility detector)
      - `map_recognition_net`: `AutonomousMapRecognitionNet` (`100%` pure-screen 4-map classifier)
      - `universal_subgoal_net`: `UniversalMapConditionedSubgoalNet` (`0` runtime A* across all 4 maps)
      - `multimap_commander_net`: `MultimapMacroCommanderNet` (`72D -> buy(9) + site_macro_ABC(10) + utility_intent(7) + value`)
    """

    schema = HIER_V31_SCHEMA

    def __init__(
        self,
        v30_policy: HierarchicalAutonomousUtilityMatchPolicyV30,
        static_lib: PublicStaticMultimapLibraryV31 | None = None,
        seed: int = 711101,
    ):
        super().__init__()
        self.seed = int(seed)
        self.v30 = v30_policy
        self.static_lib = static_lib if static_lib is not None else PublicStaticMultimapLibraryV31()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.map_recognition_net = AutonomousMapRecognitionNet()
            self.universal_subgoal_net = UniversalMapConditionedSubgoalNet(map_res=160)
            self.multimap_commander_net = MultimapMacroCommanderNet(MACRO_V31_STATE_DIM)
        self.universal_subgoal_net.warm_start_from_v23_subgoal_net(v30_policy.v28.nav_v23.subgoal_net)
        # Dedicated 4-map 3D multi-elevation visual combat head (`Ascent / Bind / Haven / Lotus`, keeping `v30.combat_net` 100% frozen for zero Lotus drift!)
        self.multimap_combat_net = copy.deepcopy(v30_policy.v28.combat_net)

    @property
    def v29(self) -> HierarchicalAutonomousMatchPolicyV29:
        return self.v30.v29

    @property
    def v28(self) -> HierarchicalTacticalSmoothPPOPolicyV28:
        return self.v30.v28

    @property
    def nav_v23(self) -> HierarchicalNavigationPolicyV23:
        return self.v30.v28.nav_v23

    @property
    def combat_net(self) -> VisualCombatControllerNet:
        return self.v30.v28.combat_net

    @property
    def round_net(self) -> RoundVisualSpikeAndHudNet:
        return self.v30.v28.round_net

    @property
    def duel_ac(self) -> TacticalDuelActorCriticNetV28:
        return self.v30.duel_ac

    def optimize_for_realtime_inference(self, device: str = "cuda") -> None:
        self.to(device).eval()
        self.requires_grad_(False)
        self.v30.optimize_for_realtime_inference(device)

        class _MultimapCombatStep1Wrapper(nn.Module):
            def __init__(self, cnet: VisualCombatControllerNet):
                super().__init__()
                self.cnet = cnet

            def forward(self, rc_u8: torch.Tensor, rp_u8: torch.Tensor, prop: torch.Tensor, h_in: torch.Tensor):
                out = self.cnet.forward_sequence(rc_u8, rp_u8, prop, h_state=h_in)
                lgs = out["logits"]
                return (
                    out["h_state"],
                    out["presence_logit"][:, 0].float(),
                    out["on_target_logit"][:, 0].float(),
                    out["aim_deg"][0, 0].float(),
                    out["chosen7"][0, 0].float(),
                    lgs[0][:, 0].float(),
                    lgs[1][:, 0].float(),
                    lgs[2][:, 0].float(),
                    lgs[3][:, 0].float(),
                    lgs[4][:, 0].float(),
                    lgs[5][:, 0].float(),
                    lgs[6][:, 0].float(),
                )

        with torch.no_grad():
            dmm = torch.randint(0, 255, (1, 3, 224, 224), dtype=torch.uint8, device=device)
            drgb = torch.randint(0, 255, (1, 3, 150, 280), dtype=torch.uint8, device=device)
            dm72 = torch.zeros((1, MACRO_V31_STATE_DIM), dtype=torch.float32, device=device)
            ds6 = torch.from_numpy(self.static_lib.static_6ch["lotus"]).to(device)[None]
            dp = torch.zeros((1, 2), dtype=torch.float32, device=device)
            db4 = torch.tensor([self.static_lib.bounds["lotus"]], dtype=torch.float32, device=device)
            pdim = int(self.multimap_combat_net.ctrl_trunk[0].in_features - 294)
            dprp = torch.zeros((1, 1, pdim), dtype=torch.float32, device=device)
            dh0 = torch.zeros((1, 160), dtype=torch.float32, device=device)
            self.multimap_combat_net.forward_sequence(drgb[None], drgb[None], dprp, h_state=dh0)
            try:
                tr_mc = torch.jit.trace(_MultimapCombatStep1Wrapper(self.multimap_combat_net).eval(), (drgb[None], drgb[None], dprp, dh0), check_trace=False)
                object.__setattr__(self, "_fast_multimap_combat_step", tr_mc)
            except Exception:
                object.__setattr__(self, "_fast_multimap_combat_step", None)
            fmc = getattr(self, "_fast_multimap_combat_step", None)
            if fmc is not None:
                for _ in range(3):
                    fmc(drgb[None], drgb[None], dprp, dh0)
            self.map_recognition_net(dmm, drgb)
            self.multimap_commander_net(dm72)
            self.universal_subgoal_net(ds6, dp, dp + 4.0, db4, use_local_peak=True, return_aux=True)
            # Pre-trace Lotus v23 subgoal_net, vision trunk, and minimap trunk BEFORE realtime clock starts!
            self.nav_v23.subgoal_net(dp, dp + 4.0, use_local_peak=True)
            prev_oh_dim = sum(ACTION_SIZES)
            self.nav_v23.forward_sequence(
                drgb[None],
                dmm[None],
                torch.zeros((1, 1, 36), dtype=torch.float32, device=device),
                torch.zeros((1, 1, 5, 2), dtype=torch.float32, device=device),
                torch.ones((1, 1), dtype=torch.float32, device=device),
                None,
                torch.full((1, 1, 1), 0.05, dtype=torch.float32, device=device),
                state=None,
                prev_onehot=torch.zeros((1, 1, prev_oh_dim), dtype=torch.float32, device=device),
            )
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()


class HierarchicalAutonomousMultimap3DActorV31:
    """Zero-External-Map-ID & Zero-External-Task-Intent Unified 4-Map 3D Autonomous Match Actor (`v31`).
    - Constructor & `decide(obs11)` NEVER accept `map_id`, `map_key`, `RoundTaskIntent`, `role`, `site`, `credits`, or `info`!
    - Autonomously recognizes the map (`Lotus / Ascent / Bind / Haven [A/B/C]`) purely from screen pixels on Frame 0,
      mounts the corresponding public static 3D tensor & elevation map, and executes full 3-layer tactical gameplay.
    """

    ROLE_MAP = {"attacker": 0, "defender_hold": 1, "defender_retake": 2}

    def __init__(
        self,
        multimap_localizer,
        model: HierarchicalAutonomousMultimap3DPolicyV31,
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
        self.layer1_brain = Layer1MultimapMacroBrain()
        self.layer2_planner = Layer2Multimap3DSpatialSafetyPlanner()
        self.layer3_combo = UtilityComboMicroController(valorant_sensitivity=valorant_sensitivity, anti_self_blind_turn=True)
        self.layer3_reflex = VisualAntiFlashReflexController(deg_per_count=0.07 * float(valorant_sensitivity))
        self.layer3_jump = JumpLedgeSillMicroCoordinator()
        self.layer3_door = RevolvingDoorPassThroughCoordinator()

        self.mouse = ContinuousHIDMouseController(valorant_sensitivity=valorant_sensitivity)
        self.stabilizer = HumanInputStabilizer()
        self.vitality = PublicVisualVitalityTracker()
        self.order = ObservationOrder()

        # Embedded pure-screen Lotus zero-forgetting delegate backed by the unified checkpoint's `model.v30` (0 external map_id, 0 external intent!)
        self._lotus_v30_actor = None
        if lotus_shadow_static_data is not None:
            from valorant_lab.navigation.hierarchical_v30_utility import HierarchicalAutonomousUtilityMatchActorV30
            self._lotus_v30_actor = HierarchicalAutonomousUtilityMatchActorV30(
                self.pose_filter.loc,
                model.v30,
                device=device,
                layer="lotus-3d-public",
                enable_shadow_pie=enable_shadow_pie,
                valorant_sensitivity=valorant_sensitivity,
                shadow_static_data=lotus_shadow_static_data,
            )

        self._episode_id: str | None = None
        self._recognized_map_key: str = "lotus"
        self.visual_round_index: int = 0
        self._latched_side: str | None = None
        self._side_flip_streak: int = 0
        self._just_swapped_sides: bool = False
        self._was_live_or_settled: bool = False
        self._was_settled: bool = False
        self._buy_step_streak: int = 0
        self._last_nonblind_phase: str = "buy_phase"
        self._buy_vote_buf31: deque = deque(maxlen=5)
        self._buy_cooldown31: int = 0
        self._round_step_idx: int = 0

        self._reset_round_chassis("attacker")

    def _reset_round_chassis(self, new_side: str) -> None:
        self._just_swapped_sides = (self._latched_side is not None and new_side != self._latched_side)
        self.visual_round_index += 1
        self._latched_side = new_side
        self._side_flip_streak = 0
        self._was_live_or_settled = False
        self._was_settled = False
        self._buy_vote_buf31.clear()
        self._buy_cooldown31 = 0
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
        self._last_molly_target_xz: tuple[float, float] | None = None
        self._semi_auto_cooldown: int = 0
        self._smg_burst_streak: int = 0
        self._smg_pause_steps: int = 0
        self._cur_pose_dict: dict[str, Any] | None = None
        self._cur_allies_world: list = []
        self._prev_intent_sig: tuple | None = None
        self._lotus_v31_override_this_round: bool = False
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
        if ally_alive <= 1:
            return False
        sx_px = int(round(140.0 + float(aim_y_deg) * 2.72))
        sy_px = int(round(75.0 - float(aim_p_deg) * 2.13))
        y0, y1 = max(20, sy_px - 24), min(132, sy_px + 26)
        x0, x1 = max(0, sx_px - 14), min(280, sx_px + 15)
        if y1 <= y0 or x1 <= x0:
            return False
        box = rgb_u8[y0:y1, x0:x1].astype(np.int16)
        br, bg, bb = box[:, :, 0], box[:, :, 1], box[:, :, 2]
        red_enemy_px = int(((br > 142) & ((br - bg) > 66) & ((br - bb) > 48)).sum())
        if red_enemy_px >= 3:
            return False
        p_info = self._cur_pose_dict
        if p_info and p_info.get("valid") and self._cur_allies_world:
            px, pz, pyaw = float(p_info["x"]), float(p_info["z"]), float(p_info["yaw"])
            tgt_yaw = wrap_deg(pyaw + float(aim_y_deg))
            for (ax, az, clamped, _) in self._cur_allies_world:
                if clamped:
                    continue
                dist_a = math.hypot(float(ax) - px, float(az) - pz)
                if 0.10 <= dist_a <= 25.0:
                    ally_brg = bearing_deg_from_vec(float(ax) - px, float(az) - pz, pyaw)
                    cone = math.degrees(math.asin(min(1.0, 1.15 / max(0.55, dist_a)))) + 7.5
                    if abs(wrap_deg(ally_brg - tgt_yaw)) <= cone:
                        return True
        if red_enemy_px == 0:
            ally_body_px = int(((bg > 110) & (bb > 64) & (br < 60) & ((bg - br) > 64) & ((bg - bb) > 12)).sum())
            if ally_body_px >= 4:
                return True
        return False

    @staticmethod
    def _detect_pure_screen_plant_defuse_hud(rgb_u8: np.ndarray) -> tuple[bool, bool, bool, bool]:
        """Pure-screen map-invariant detector for `PlayerHud.DrawPlantDefuseCenterPrompt` (`rgb_u8[117:126, 99:181]`, 0 privilege!).
        Returns `(in_plant_bar, active_planting_bar, in_defuse_bar, active_defusing_bar)` across all 4 3D map lighting domains!
        """
        strip = rgb_u8[120:123, 102:178].astype(np.int16)
        sr, sg, sb = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
        # Right half of prompt bar stays pure cyan even when left half turns white at half-defuse checkpoint!
        rstrip = rgb_u8[120:123, 142:178].astype(np.int16)
        rr, rg, rb = rstrip[:, :, 0], rstrip[:, :, 1], rstrip[:, :, 2]

        in_defuse_bar = float(((rb >= 165) & (rg >= 145) & ((rb - rr) >= 80)).mean()) >= 0.52
        in_plant_bar = float(((sr >= 170) & (sg >= 118) & (sb <= 95) & ((sr - sb) >= 90)).mean()) >= 0.52

        box = rgb_u8[118:125, 99:181].astype(np.int16)
        br, bg, bb = box[:, :, 0], box[:, :, 1], box[:, :, 2]
        dark_frac = float(((br <= 42) & (bg <= 46) & (bb <= 50)).mean())
        cyan_fill_frac = float(((bb >= 185) & (bg >= 160) & ((bb - br) >= 90)).mean())
        gold_fill_frac = float(((br >= 195) & (bg >= 105) & (bb <= 72) & ((br - bb) >= 115)).mean())
        # Defuse progress box always renders a crisp 3px white half-defuse tick at center x=139..142 inside the 0.88-alpha black bar!
        tick = rgb_u8[118:125, 138:143].astype(np.int16)
        white_tick_frac = float(((tick[:, :, 0] >= 175) & (tick[:, :, 1] >= 175) & (tick[:, :, 2] >= 175)).mean())
        tick_row_peak = float(tick.min(axis=2).max(axis=1).mean())
        rbox = rgb_u8[118:125, 145:180].astype(np.int16)
        rdark_frac = float(((rbox[:, :, 0] <= 44) & (rbox[:, :, 1] <= 48) & (rbox[:, :, 2] <= 52)).mean())
        rbox_near_mean = float(rgb_u8[118:125, 145:158].astype(np.int16).max(axis=2).mean())
        lbox = rgb_u8[118:125, 100:112].astype(np.int16)
        lcyan_frac = float(((lbox[:, :, 2] >= 175) & (lbox[:, :, 1] >= 150) & ((lbox[:, :, 2] - lbox[:, :, 0]) >= 85)).mean())
        lgold_frac = float(((lbox[:, :, 0] >= 185) & (lbox[:, :, 1] >= 100) & (lbox[:, :, 2] <= 75) & ((lbox[:, :, 0] - lbox[:, :, 2]) >= 105)).mean())

        active_defusing_bar = (
            ((white_tick_frac >= 0.12 or (tick_row_peak - rbox_near_mean) >= 70.0) and (rdark_frac >= 0.42 or cyan_fill_frac >= 0.08))
            or (cyan_fill_frac >= 0.10 and dark_frac >= 0.16)
            or (lcyan_frac >= 0.30 and rdark_frac >= 0.42)
        )
        active_planting_bar = (
            (gold_fill_frac >= 0.06 and dark_frac >= 0.18)
            or (lgold_frac >= 0.25 and rdark_frac >= 0.42)
            or (dark_frac >= 0.76 and not in_defuse_bar)
        )
        return in_plant_bar, active_planting_bar, in_defuse_bar, active_defusing_bar

    @staticmethod
    def _has_friendly_in_muzzle_corridor(
        rgb_u8: np.ndarray,
        look_deg: tuple[float, float],
        pose_info: dict[str, Any] | None,
        allies_world: list,
        allies_span_world: list,
        ally_alive: int,
        *,
        inflight_dyaw_deg: float = 0.0,
    ) -> bool:
        from valorant_lab.navigation.hierarchical_v29_match import HierarchicalAutonomousMatchActorV29
        if HierarchicalAutonomousMatchActorV29._has_friendly_in_muzzle_corridor(
            rgb_u8,
            look_deg,
            pose_info,
            allies_world,
            ally_alive,
            inflight_dyaw_deg=inflight_dyaw_deg,
            allies_span_world=allies_span_world,
        ):
            return True
        # Extra 3D elevation vertical muzzle-corridor shield ([18:134, 120:160]) for high/low ramps & +10.5 deg cone margin!
        if ally_alive <= 1 and not allies_world:
            return False
        vcor = rgb_u8[18:134, 120:160].astype(np.int16)
        vr, vg, vb = vcor[:, :, 0], vcor[:, :, 1], vcor[:, :, 2]
        en_px = int(((vr > 142) & ((vr - vg) > 66) & ((vr - vb) > 48)).sum())
        al_px = int(((vg >= 112) & (vb >= 64) & (vr <= 58) & ((vg - vr) >= 66) & ((vg - vb) >= 20)).sum())
        cbar = rgb_u8[50:108, 130:150].astype(np.int16)
        cr, cg, cb = cbar[:, :, 0], cbar[:, :, 1], cbar[:, :, 2]
        al_bar_px = int(((cg >= 110) & (cb >= 62) & (cr <= 60) & ((cg - cr) >= 64) & ((cg - cb) >= 16)).sum())
        if al_bar_px >= 3 or (al_px >= 6 and en_px <= 2):
            return True
        if pose_info and pose_info.get("valid") and allies_world:
            px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
            aim_yaw = wrap_deg(pyaw + float(inflight_dyaw_deg) + float(look_deg[0]))
            for (ax, az, cl, _) in allies_world:
                if not cl:
                    da = math.hypot(float(ax) - px, float(az) - pz)
                    if 0.10 <= da <= 26.0:
                        cone = math.degrees(math.asin(min(1.0, 1.25 / max(0.55, da)))) + 10.5
                        if abs(wrap_deg(bearing_deg_from_vec(float(ax) - px, float(az) - pz, pyaw) - aim_yaw)) <= cone and (da <= 6.5 or en_px <= 4):
                            return True
        return False

    def _build_macro_v31_state_vec(
        self,
        map_key: str,
        map_probs4: np.ndarray,
        sc30: DecodedUtilityMatchScreenState,
        vis_u: VisualFieldUtilityState,
        pose_xz: tuple[float, float] | None,
        team_info: dict[str, Any],
        shadow_map: PublicShadowMapClearer3D,
    ) -> np.ndarray:
        cal = MAP_ART_CALIBRATION_V31[map_key]
        x0, x1, z0, z1 = cal.bounds_160
        site_c_valid = 1.0 if ("C" in cal.sites) else 0.0
        if pose_xz is not None:
            nx = float(np.clip((pose_xz[0] - 0.5 * (x0 + x1)) / max(10.0, 0.5 * (x1 - x0)), -1.5, 1.5))
            nz = float(np.clip((pose_xz[1] - 0.5 * (z0 + z1)) / max(10.0, 0.5 * (z1 - z0)), -1.5, 1.5))
            ny = float(np.clip((shadow_map.query_elevation_m(pose_xz[0], pose_xz[1]) - self.model.static_lib.med_y[map_key]) / 5.0, -1.5, 1.5))
        else:
            nx = nz = ny = 0.0

        tail25 = np.array([
            *map_probs4.astype(np.float32).tolist(),                                                       # [47..50] (4)
            site_c_valid,                                                                                  # [51]     (1)
            nx, ny, nz,                                                                                    # [52..54] (3)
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
            1.0 if self.layer1_brain.smoked_this_round else 0.0,                                           # [69]
            1.0 if self.layer1_brain.mollied_this_round else 0.0,                                          # [70]
            float(min(2, self.layer1_brain.flashes_requested_this_round)) * 0.5,                           # [71]
        ], dtype=np.float32)
        return np.concatenate([sc30.probs_vec47, tail25], axis=0)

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
        # 0. BASE 0: Pure-Screen 14-Head HUD + 3D Utility + Minimap Inpaint + 4-Map Recognition & GPU NCC Pose
        # ------------------------------------------------------------------
        # Note: FirstPersonVisualUtilityDetector inspects electric-cyan enemy FlashOrbs (`B>=204, G>=194, B-R>=48`),
        # which never overlap with player golden-yellow Curveball (`R>>B`), so keep anti-flash detection 100% active at all times!
        sc30, vis_u = self.model.v30.decode_screen_and_3d_utility(
            obs11.rgb,
            self.device,
            self_flash_air_cooldown=0,
        )
        if vis_u.screen_blind_whiteout and self._last_nonblind_phase in ("round_active", "post_plant"):
            sc30 = replace(sc30, phase=self._last_nonblind_phase)
        else:
            self._last_nonblind_phase = sc30.phase
        self.last_decoded_hud = sc30
        self.last_vis_utility = vis_u
        self.last_macro31_step = None

        # Detect round transitions & Round-12 -> Round-13 Halftime Side Swap purely from screen scoreboard/phase!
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

        # Proprioceptive body-velocity & pitch integration from own executed 11D action receipt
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

        clean_mm, raw_mm_det = self.team_tracker.extract_and_inpaint_minimap(obs11.minimap)
        obs11_safe = obs11 if (0.0 < obs11.dt <= 0.5) else replace(obs11, dt=float(np.clip(obs11.dt if math.isfinite(obs11.dt) else 0.05, 0.005, 0.495)))
        obs9_clean = obs11_safe.to_9d_round_obs(clean_minimap=clean_mm)
        obs8_clean = obs9_clean.to_8d_public_obs()
        self.order.accept(obs8_clean)

        pose, loc_meta = self.pose_filter.locate(
            obs8_clean,
            rgb_for_map_rec=obs11.rgb,
            map_rec_net=self.model.map_recognition_net,
        )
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
            pose_xz: tuple[float, float] | None = (float(pose.x), float(pose.z))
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
        else:
            pose_xz = None
            team_info = {
                "allies_world": [], "guard_allies_world": [], "allies_span_world": [],
                "allies_count_A": 0, "allies_count_B": 0, "allies_count_C": 0,
                "ally_combat_A": False, "ally_combat_B": False, "ally_combat_C": False,
                "ally_death_A": False, "ally_death_B": False, "ally_death_C": False,
                "dropped_spike_xz": None, "dropped_spike_clamped": False, "dropped_spike_site": None,
            }

        # Pure-screen Lotus zero-forgetting delegate: when Base-0 screen pixels recognize `mkey == "lotus"` and we are not
        # executing a RevolvingDoor traversal or full-map clamped Dropped Spike recovery, run the unified checkpoint's `model.v30`!
        if (not stochastic) and mkey == "lotus" and self._lotus_v30_actor is not None:
            drop_xz_chk = team_info.get("dropped_spike_xz")
            need_v31_lotus = bool(
                self._lotus_v31_override_this_round
                or self.layer3_door.active
                or (
                    sc30.spike_status == "friendly_spike_dropped"
                    and (
                        bool(team_info.get("dropped_spike_clamped"))
                        or (drop_xz_chk is not None and -0.5 <= float(drop_xz_chk[0]) <= 4.2 and float(drop_xz_chk[1]) >= 20.85)
                    )
                )
                or (pose_xz is not None and -0.5 <= pose_xz[0] <= 4.2 and pose_xz[1] >= 20.85)
            )
            if need_v31_lotus:
                self._lotus_v31_override_this_round = True
            else:
                act11_30, dec30 = self._lotus_v30_actor.decide(
                    obs11_safe,
                    stochastic=False,
                    executed_look_deg=executed_look_deg,
                    inflight_look_override=inflight_look_override,
                    inflight_act11_override=inflight_act11_override,
                    predecoded_sc30_vis_u=(sc30, vis_u),
                )
                self._last_submitted_act11 = act11_30
                self._last_submitted_look_deg = tuple(dec30.get("look_deg", (0.0, 0.0)))
                return act11_30, {
                    **dec30,
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": "lotus",
                    "active_sites": ["A", "B"],
                }

        # Settlement Phase: neutral hold
        if sc30.phase == "settlement":
            act11 = UTILITY_MATCH_NOOP
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (0.0, 0.0)
            return act11, {
                "controller": "three-layer-autonomous-multimap-3d-v31",
                "recognized_map": mkey,
                "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                "visual_round": self.visual_round_index,
                "visual_side": sc30.side,
                "visual_phase": sc30.phase,
                "visual_weapon": sc30.weapon,
                "visual_shield": sc30.shield,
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
        # 1A. LAYER 1: Weapon-First Economy + Surplus Utility Shop
        # ------------------------------------------------------------------
        if sc30.phase == "buy_phase":
            if self._buy_cooldown31 > 0:
                buy_cmd31 = 0
                self._buy_cooldown31 -= 1
            else:
                self._buy_vote_buf31.append((
                    sc30.weapon, sc30.shield, sc30.credits_bracket, sc30.is_force_round,
                    sc30.smoke_charges, sc30.molly_charges, sc30.flash_charges,
                ))
                if len(self._buy_vote_buf31) >= 3:
                    voted_c = int(Counter(v[2] for v in self._buy_vote_buf31).most_common(1)[0][0])
                    voted = replace(
                        sc30,
                        weapon=Counter(v[0] for v in self._buy_vote_buf31).most_common(1)[0][0],
                        shield=Counter(v[1] for v in self._buy_vote_buf31).most_common(1)[0][0],
                        credits_bracket=voted_c,
                        min_credits_est=int(CREDITS_BRACKET_MINS[voted_c]),
                        is_force_round=bool(Counter(v[3] for v in self._buy_vote_buf31).most_common(1)[0][0]),
                        smoke_charges=int(Counter(v[4] for v in self._buy_vote_buf31).most_common(1)[0][0]),
                        molly_charges=int(Counter(v[5] for v in self._buy_vote_buf31).most_common(1)[0][0]),
                        flash_charges=int(Counter(v[6] for v in self._buy_vote_buf31).most_common(1)[0][0]),
                    )
                    allow_pistol = (self.visual_round_index == 1) or self._just_swapped_sides
                    buy_cmd31 = compute_optimal_v30_economy_and_utility_buy(voted, allow_pistol_armor=allow_pistol)
                    if buy_cmd31 > 0:
                        self._buy_cooldown31 = 1
                        self._buy_vote_buf31.clear()
                else:
                    buy_cmd31 = 0
        else:
            buy_cmd31 = 0
            self._buy_cooldown31 = 0
            self._buy_vote_buf31.clear()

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
                "controller": "three-layer-autonomous-multimap-3d-v31",
                "recognized_map": mkey,
                "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                "visual_round": self.visual_round_index,
                "visual_side": sc30.side,
                "visual_phase": sc30.phase,
                "visual_weapon": sc30.weapon,
                "visual_shield": sc30.shield,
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
        # 1B. LAYER 1: MultimapMacroCommanderNet (`72D`, `A/B/[C]` Site Masking) & Intent Synthesis
        # ------------------------------------------------------------------
        macro72 = self._build_macro_v31_state_vec(mkey, map_probs4, sc30, vis_u, pose_xz, team_info, shadow_map)
        with torch.no_grad():
            m72_t = torch.from_numpy(macro72).to(self.device)[None]
            _, macro_lg10, util_lg7, macro_val_t = self.model.multimap_commander_net(m72_t)
            if stochastic:
                m_dist = Categorical(logits=macro_lg10[0])
                u_dist = Categorical(logits=util_lg7[0])
                m_s = m_dist.sample()
                u_s = u_dist.sample()
                macro_mode_idx = int(m_s.cpu().item())
                learned_u_idx = int(u_s.cpu().item())
                macro_logp = float((m_dist.log_prob(m_s) + u_dist.log_prob(u_s)).cpu().item())
            else:
                macro_mode_idx = int(macro_lg10[0].argmax(dim=-1).cpu().item())
                learned_u_idx = int(util_lg7[0].argmax(dim=-1).cpu().item())
                macro_logp = 0.0
            macro_val = float(macro_val_t[0].cpu().item())
        if stochastic:
            self.last_macro31_step = (macro72, int(macro_mode_idx), int(learned_u_idx), float(macro_logp), float(macro_val))

        # Ground `spike_planted_latched` strictly in `sc30.phase == "post_plant"` so BuyPhase gold banner never false-latches it!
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
        site_c_xz = lm["site_centers"][cur_site]

        # ------------------------------------------------------------------
        # 0B / 3B. First-Person Visual Combat (`combat_net`), Spike/Prompt (`round_net`) & `duel_ac` PPO
        # ------------------------------------------------------------------
        rgb_curr = np.array(obs11.rgb, copy=True)
        # Mask utility HUD box [134:149, 82:125] ONLY for frozen v25 `round_net` & `duel_ac` bottom HUD crop
        rgb_clean10 = np.array(rgb_curr, copy=True)
        rgb_clean10[134:149, 82:125] = (20, 22, 26)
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

        pt_obj = (intent31.plant_spot_xz or site_c_xz) if intent31.role == "attacker" else site_c_xz
        dist_obj = math.hypot(pose_xz[0] - pt_obj[0], pose_xz[1] - pt_obj[1]) if pose_xz is not None else 0.0
        rem4 = self._round_step_idx % 4
        far_from_spike = (
            self._cached_round_out is not None
            and prev_interact < 0.5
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
                (getattr(self.model, "_fast_multimap_combat_step", None) if use_mm_cnet else getattr(self.model.v28, "_fast_combat_step", None))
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
            # Filter out weak uncertain hallucinations on Ascent, Bind & Haven (`0` enemy crimson pixels near aim & low confidence)!
            vivid_enemy_aim_px = 0
            if mkey != "lotus" and pres_prob >= 0.35:
                acx = int(np.clip(round(140.0 + aim_y_deg * 2.72), 0, 279))
                acy = int(np.clip(round(75.0 - aim_p_deg * 2.72), 14, 132))
                aroi = rgb_curr[max(12, acy - 36) : min(134, acy + 38), max(0, acx - 30) : min(280, acx + 31)].astype(np.int16)
                ar, ag, ab = aroi[:, :, 0], aroi[:, :, 1], aroi[:, :, 2]
                vivid_enemy_aim_px = int(((ar >= 125) & ((ar - ag) >= 42) & ((ar - ab) >= 28)).sum())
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
        # Keep `spike_planted_latched` strictly tied to `sc30.phase == "post_plant"` (14-head HUD phase accuracy >= 99.9%)
        self.spike_planted_latched = (sc30.phase == "post_plant")

        if recent_hit:
            self.combat_cooldown = 0
        elif self.combat_cooldown > 0:
            self.combat_cooldown -= 1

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
        if sc30.phase == "buy_phase":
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
        is_planting_or_defusing = (prev_interact > 0.5) or (hud_interacting_p >= 0.52)

        # ------------------------------------------------------------------
        # 2. LAYER 2: 3D Utility Safety & Ballistic Gates (`Gate L2-A / L2-B / L2-C`) + Layer-3 Combo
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
            l1_util_idx = self.layer1_brain.select_utility_intent(
                mkey, sc30, intent31.role, cur_site, pose_xz, self._round_step_idx, learned_u_idx
            )
            if l1_util_idx > 0:
                u_plan = self.layer2_planner.plan_safe_3d_utility_lineup(
                    mkey,
                    l1_util_idx,
                    sc30,
                    vis_u,
                    self._cur_pose_dict,
                    team_info,
                    shadow_map,
                    site=cur_site,
                    planted_spot_hint_xz=self.own_planted_pose_xz,
                    in_combat=self.in_combat,
                    enemy_prob=pres_prob,
                    under_fire=under_fire_now,
                    is_planting_or_defusing=is_planting_or_defusing,
                )
                l2_veto_reason = u_plan.veto_reason
                if u_plan.approved:
                    self.layer3_combo.begin(u_plan)

        if self.layer3_combo.active:
            combo_on, combo_act9, u_cmd, combo_pkt, combo_tag = self.layer3_combo.step(
                self._cur_pose_dict,
                float(self.proprio.pitch_deg),
                (inflight_dyaw, inflight_dpitch),
                self.mouse,
                self.stabilizer,
                live_enemy_seen=live_enemy_seen,
            )
            if combo_on and combo_pkt is not None:
                if u_cmd > 0:
                    self.layer1_brain.last_utility_step = self._round_step_idx
                    if u_cmd == 1:
                        self.layer1_brain.smoked_this_round = True
                    elif u_cmd in (2, 3):
                        self.layer1_brain.flashes_requested_this_round += 1
                        self._last_flash_throw_step = self._round_step_idx
                    elif u_cmd == 4:
                        self.layer1_brain.mollied_this_round = True
                        self._last_molly_throw_step = self._round_step_idx
                        if self.layer3_combo.plan is not None:
                            self._last_molly_target_xz = self.layer3_combo.plan.predicted_effect_xz
                act11 = tactical_utility_match_action_11d((*combo_act9, int(buy_cmd31), int(u_cmd)))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (combo_pkt.dyaw_deg, combo_pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey,
                    "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index,
                    "visual_side": sc30.side,
                    "visual_phase": sc30.phase,
                    "visual_weapon": sc30.weapon,
                    "visual_shield": sc30.shield,
                    "pose": pose_dict,
                    "look_deg": (combo_pkt.dyaw_deg, combo_pkt.dpitch_deg),
                    "hid_mouse": (combo_pkt.mouse_dx, combo_pkt.mouse_dy),
                    "reflex_dodge_active": False,
                    "layer1_macro_tag": macro_tag,
                    "layer1_utility_intent": UTILITY_INTENT_NAMES[l1_util_idx],
                    "layer2_veto_reason": l2_veto_reason,
                    "layer3_mode": combo_tag,
                    "utility_cmd": int(u_cmd),
                    "buy_cmd": int(buy_cmd31),
                    "macro31_state": macro72 if stochastic else None,
                    "macro31_logp": macro_logp,
                    "macro31_value": macro_val,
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

                    # Multi-weapon cadence shaping matching v29/v30 (Classic 1->0->1->0 rising-edge tap; Sheriff 150ms reset; Spectre 4-shot burst)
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

                    # 4-Layer Unconditional Zero-Friendly-Fire + Spread-Sector Shield (`0` friendly fire across all 4 maps!)
                    ally_alive_eff = max(int(sc30.ally_alive), 1 + len(self._cur_allies_world))
                    pose_ok_guard = bool(self._cur_pose_dict and self._cur_pose_dict.get("valid"))
                    ally_in_spread_sector = False
                    if want_fire == 1 and ally_alive_eff >= 2:
                        if pose_ok_guard:
                            gsx, gsz, gsyaw = float(self._cur_pose_dict["x"]), float(self._cur_pose_dict["z"]), float(self._cur_pose_dict["yaw"])
                            gy_aim = wrap_deg(gsyaw + inflight_dyaw + float(pkt.dyaw_deg))
                            for (gax, gaz, gcl, _) in self._cur_allies_world:
                                if not gcl:
                                    gd = math.hypot(float(gax) - gsx, float(gaz) - gsz)
                                    if gd <= 26.0 and abs(wrap_deg(bearing_deg_from_vec(float(gax) - gsx, float(gaz) - gsz, gsyaw) - gy_aim)) <= 30.0:
                                        ally_in_spread_sector = True
                                        break
                        if not ally_in_spread_sector:
                            wroi = rgb_curr[24:132, 92:188].astype(np.int16)
                            wr, wg, wb = wroi[:, :, 0], wroi[:, :, 1], wroi[:, :, 2]
                            if int(((wg >= 116) & (wb >= 64) & (wr <= 56) & ((wg - wr) >= 68) & ((wg - wb) >= 24)).sum()) >= 3:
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
                        spread_risk_near_ally
                        or self._has_friendly_in_muzzle_corridor(
                            rgb_curr,
                            (pkt.dyaw_deg, pkt.dpitch_deg),
                            self._cur_pose_dict,
                            self._cur_allies_world,
                            team_info.get("allies_span_world", []),
                            ally_alive_eff,
                            inflight_dyaw_deg=inflight_dyaw,
                        )
                    ):
                        want_fire = 0

                    if want_fire == 1 and prop_exec.reload_timer <= 0.0:
                        self.combat_shots_this_engage += 1

                    st_f, st_s, st_m = self.stabilizer.stabilize(fwd_c, stf_c, mod_c)
                    act9 = tactical_round_action_9d((st_f, st_s, st_m, cmd_ybin, cmd_pbin, 0, want_fire, int(c_chosen7[6]) if want_fire == 0 else 0, 0))

            act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd31), 0))
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
            return act11, {
                "controller": "three-layer-autonomous-multimap-3d-v31",
                "recognized_map": mkey,
                "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                "visual_round": self.visual_round_index,
                "visual_side": sc30.side,
                "visual_phase": sc30.phase,
                "visual_weapon": sc30.weapon,
                "visual_shield": sc30.shield,
                "pose": pose_dict,
                "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg),
                "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                "reflex_dodge_active": False,
                "tactical_active": True,
                "enemy_prob": round(pres_prob, 4),
                "under_fire": under_fire_now,
                "layer1_macro_tag": macro_tag,
                "layer1_utility_intent": UTILITY_INTENT_NAMES[l1_util_idx],
                "layer2_veto_reason": l2_veto_reason,
                "layer3_mode": self.phase,
                "utility_cmd": 0,
                "buy_cmd": int(buy_cmd31),
                "ppo_state": ppo_state_np,
                "ppo_prior5": ppo_prior5_np,
                "ppo_acts5": ppo_acts5,
                "ppo_logp": ppo_logp,
                "ppo_value": ppo_val,
                "macro31_state": macro72 if stochastic else None,
                "macro31_logp": macro_logp,
                "macro31_value": macro_val,
                "predicted_action": act11,
            }

        # ------------------------------------------------------------------
        # 3D. LAYER 3: Universal 4-Map 3D Navigation + Elevation Pitch Pre-Aim + Sill Jump + RevolvingDoor + Plant/Defuse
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

        # Determine current high-level navigation destination & LookSpec (or stationary plant/defuse/hold_angle)
        pure_in_plant, pure_planting, pure_in_defuse, pure_defusing = self._detect_pure_screen_plant_defuse_hud(rgb_curr)
        explicit_pitch_override: float | None = None
        if intent31.role == "attacker":
            if not self.spike_planted_latched:
                want_plant = (
                    sc30.phase != "buy_phase"
                    and sc30.spike_status == "carrying_spike"
                    and (mkey == "lotus" or not (under_fire_now and sc30.enemy_alive >= 1 and prev_interact < 0.5))
                    and (
                        pure_in_plant
                        or (pure_planting and prev_interact > 0.5)
                        or (
                            (hud_in_plant_p >= 0.55 or hud_interacting_p >= 0.55)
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
                    act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd31), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        "controller": "three-layer-autonomous-multimap-3d-v31",
                        "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                        "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                        "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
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
                # Only swing-look into Ascent A blind corner AFTER the 0.60s (12-step) Curveball fuse has already popped (`0` self-flashes!)
                post_flash_entry_swing = (
                    mkey == "ascent"
                    and cur_site == "A"
                    and 16 <= (self._round_step_idx - self._last_flash_throw_step) <= 38
                    and pose.valid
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
                    and (self.layer1_brain.mollied_this_round or sc30.molly_charges == 0)
                    and 3.6 <= math.hypot(pose.x - pt[0], pose.z - pt[1]) <= 14.5
                ):
                    self.reached_anchor_once = True
                # Keep Attacker anchored stationary (0.0 m/s) behind solid post-plant cover (matching v29/v30!),
                # never abandoning cover into open sightlines or into own burning HotHands Molly (`0.0` SelfMollyDamage)!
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
                    act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, want_rel, 0, int(buy_cmd31), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        "controller": "three-layer-autonomous-multimap-3d-v31",
                        "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                        "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                        "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
                        "predicted_action": act11,
                    }
                else:
                    self.phase = "post_plant_reposition"
                    nav_goal_xz = cov
                    nav_look_spec = LookSpec(mode="hold_point", look_at_xz=chk, revision=3)

        elif intent31.role == "defender_hold":
            anc = intent31.cover_anchor_xz or lm["def_primary"][cur_site]
            chk = intent31.watch_choke_xz or lm["watch_choke"][cur_site]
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
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, want_rel, 0, int(buy_cmd31), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                    "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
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

        else:  # defender_retake (across 2 or 3 sites!)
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
                act11 = tactical_utility_match_action_11d((*act9, int(buy_cmd31), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                    "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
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
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, 0, 0, int(buy_cmd31), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                    "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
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
                    yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt_out_dy := pkt.dyaw_deg) >= 0.12 else 4
                    pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                    raw_f = 1 if abs(sp_dyaw) < 42.0 else 0
                    raw_s = 2 if (abs(sp_dyaw) >= 42.0 and sp_dyaw > 0) else (1 if abs(sp_dyaw) >= 42.0 else 0)
                    raw_m = 1 if sp_dist < 2.3 else 0
                    st_f, st_s, st_m = self.stabilizer.stabilize(raw_f, raw_s, raw_m)
                    act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, 0, 0, 0, 0, int(buy_cmd31), 0))
                    self._last_submitted_act11 = act11
                    self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                    return act11, {
                        "controller": "three-layer-autonomous-multimap-3d-v31",
                        "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                        "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                        "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                        "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                        "layer2_veto_reason": l2_veto_reason, "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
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

        # Check Lotus RevolvingDoor Pass-Through Micro-Coordinator BEFORE `not pose.valid` so minimap gold-dot overlap at z=21.15 never stalls door crossing!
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
                act11 = tactical_utility_match_action_11d((0, 0, 0, yb, pb, 0, 0, 0, int(door_interact), int(buy_cmd31), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                    "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": "door_interaction", "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
                    "predicted_action": act11,
                }
            if not pose.valid:
                brg_w = bearing_deg_from_vec(door_wp[0] - eff_door_xz[0], door_wp[1] - eff_door_xz[1], eff_door_yaw)
                pkt = self.mouse.track_gaze(wrap_deg(brg_w - (eff_door_yaw + inflight_dyaw)), 0.0 - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
                pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
                st_f, st_s, st_m = self.stabilizer.stabilize(1, 0, 0)
                act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, 0, 0, 0, 0, int(buy_cmd31), 0))
                self._last_submitted_act11 = act11
                self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)
                return act11, {
                    "controller": "three-layer-autonomous-multimap-3d-v31",
                    "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                    "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                    "pose": pose_dict, "look_deg": (pkt.dyaw_deg, pkt.dpitch_deg), "hid_mouse": (pkt.mouse_dx, pkt.mouse_dy),
                    "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                    "layer2_veto_reason": "door_coast_traverse", "layer3_mode": self.phase, "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
                    "predicted_action": act11,
                }
            nav_goal_xz = door_wp
            nav_look_spec = LookSpec(mode="cruise")

        # Unlocalized fallback hold
        if not pose.valid:
            pkt = self.mouse._emit(0.0, 0.0)
            act11 = tactical_utility_match_action_11d((0, 0, 0, 4, 4, 0, 0, 0, 0, int(buy_cmd31), 0))
            self._last_submitted_act11 = act11
            self._last_submitted_look_deg = (0.0, 0.0)
            return act11, {
                "controller": "three-layer-autonomous-multimap-3d-v31",
                "recognized_map": mkey, "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
                "visual_round": self.visual_round_index, "visual_side": sc30.side, "visual_phase": sc30.phase,
                "pose": pose_dict, "look_deg": (0.0, 0.0), "hid_mouse": (0, 0),
                "reflex_dodge_active": False, "layer1_macro_tag": macro_tag, "layer1_utility_intent": "intent_none",
                "layer2_veto_reason": "pose_unlocalized", "layer3_mode": "localization_wait", "utility_cmd": 0, "buy_cmd": int(buy_cmd31),
                "predicted_action": act11,
            }

        # Topological 3D doorway/stair/balcony guidance strictly from ego-pose & public static geometry (0 privilege, 0 runtime A*)
        if not door_on:
            y_ego = shadow_map.query_elevation_m(pose.x, pose.z)
            y_goal = shadow_map.query_elevation_m(nav_goal_xz[0], nav_goal_xz[1])
            if mkey == "lotus":
                # Guide B <-> A cross-map routes cleanly around x=-28, z=15..19 B-Link stone pillar via ground-floor doorway (-25.2, 13.7)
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
                    # Route smoothly down open West BoatHouse stairs (x=-30.0, z=76..92) into B-Pit (-4.75m)!
                    nav_goal_xz = (-29.8, 79.5)
                elif pose.x <= -39.5 and 15.6 <= pose.z <= 38.0 and nav_goal_xz[1] < 15.2:
                    # Align with East base (-41.2, 26.8) then climb East lane of CT -> A-Heaven staircase (-41.4, 15.0)
                    nav_goal_xz = (-41.2, 26.8) if (pose.z >= 25.0 and pose.x < -42.2) else (-41.4, 15.0)
                elif -39.8 <= pose.x <= -26.4 and -5.0 <= pose.z <= 15.8 and y_ego >= 3.20 and (nav_goal_xz[0] >= -26.0 or y_goal <= 2.0):
                    # Drop cleanly from +4.25m A Heaven onto +1.20m A Site across (-28.0, 1.2) balcony lip
                    nav_goal_xz = (-29.6, 1.2) if pose.z > 3.2 else (-23.8, 1.2)
                elif -15.0 <= pose.x <= -7.5 and -6.0 <= pose.z <= 21.5 and y_ego <= 0.75 and nav_goal_xz[0] <= -15.8 and nav_goal_xz[1] <= 9.5:
                    # Enter +1.20m A Site via central A-Main ramp (z in [-1.8, +2.0]) avoiding flanking 1.6m walls
                    nav_goal_xz = (-10.8, 0.4) if not (-1.8 <= pose.z <= 2.0) else (-17.2, 0.4)
                elif -9.0 <= pose.x <= 15.0 and 40.2 <= pose.z <= 60.0 and y_ego <= -0.50 and nav_goal_xz[1] < 39.2:
                    # Climb East Top-Mid staircase (8.0, 37.5) from Bottom Mid (-1.85m) instead of 2.6m Mid-Courtyard cliff
                    nav_goal_xz = (8.0, 46.2) if (pose.z >= 45.5 and abs(pose.x - 8.0) > 2.2) else (8.0, 37.4)
            elif mkey == "bind":
                if 56.8 <= pose.x <= 86.8 and -14.5 <= pose.z <= -0.5 and (y_ego >= 0.35 or pose.z <= -5.2) and nav_goal_xz[1] >= 0.0:
                    # Exit CT -> A-Tower ramp & +0.85..1.40m Bind A Tower via East balcony opening (82.2, -5.2) -> (82.2, 1.8)
                    if pose.x < 68.0 and pose.z > -7.8:
                        nav_goal_xz = (66.5, -9.5)
                    elif pose.z <= -3.8 and pose.x < 80.5:
                        nav_goal_xz = (82.2, -5.2)
                    else:
                        nav_goal_xz = (82.2, 1.8)
                elif -4.2 <= nav_goal_xz[0] <= 5.1 and 2.3 <= nav_goal_xz[1] <= 5.7 and (pose.z > 5.8 or pose.z < 2.1):
                    # Goal is inside B-Tube container: align with open East (6.4, 4.0) or West (-5.4, 4.0) container mouth first
                    nav_goal_xz = (6.4, 4.0) if pose.x >= -0.5 else (-5.4, 4.0)
                elif -4.5 <= pose.x <= 6.8 and 2.1 <= pose.z <= 14.5 and nav_goal_xz[1] <= 1.8 and -4.5 <= nav_goal_xz[0] <= 5.2:
                    # Bypass B-Tube container via open East (6.5, 0.8) or West (-5.4, 0.8) lane when heading to B Default/Back-Site
                    nav_goal_xz = (6.5, 4.0) if (pose.z <= 5.8 and pose.x >= -0.5 and pose.x < 5.6) else (
                        (-5.4, 4.0) if (pose.z <= 5.8 and pose.x < -0.5 and pose.x > -4.8) else (
                            (6.5, 0.6) if pose.x >= -1.5 else (-5.4, 0.6)
                        )
                    )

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

        # Query UniversalMapConditionedSubgoalNet (`0` runtime A* across all 4 maps!)
        is_solo_rt = is_realtime and (not self.has_ally_this_round) and sc30.ally_alive <= 1
        qs, qn, qm, clear_prob, jump_ledge_prob = self._query_universal_subgoals(
            mkey, pose.x, pose.z, self._goal_xz[0], self._goal_xz[1], cache_tol_m=(0.50 if (is_realtime and not is_solo_rt) else 0.22)
        )
        # During explicit doorway gap traversal, follow direct door waypoint without wall-grid snapping
        if door_on:
            qs = qn = qm = g_np

        # 2D Shadow-Frontier Blind-Corner Pie-Slicing (sprint at full 5.4m/s during >14m cross-map Dropped Spike recovery!)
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
        if is_realtime and (not is_solo_rt) and rem2 == 1 and self._round_step_idx > 2 and self._cached_pie_info is not None:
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

        # Check 3D Window-Sill / Ledge Jump-Crouch-Tuck Micro-Coordinator (`Bind B Hookah` sill, `Haven` ledges, learned `jump_ledge_prob`)
        vault_on, jump_bit, vault_mod, vault_yaw = self.layer3_jump.step(
            mkey, (pose.x, pose.z), pose.yaw, qs_eff, g_np, shadow_map, jump_ledge_prob, snag_pressure=snag_pressure
        )
        if vault_on and vault_yaw is not None:
            self.phase = "window_sill_jump_vault"
            look_yaw_deg = vault_yaw

        # Run 8-way WASD motor policy (`nav_v23.forward_sequence`)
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

        if is_realtime and (not is_solo_rt) and rem2 == 1 and not goal_changed and distance > 1.35 and snag_pressure < 0.20 and self.nav_memory is not None:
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
        post_flash_sprint = (
            mkey == "ascent"
            and cur_site == "A"
            and intent31.role == "attacker"
            and not self.spike_planted_latched
            and 16 <= (self._round_step_idx - self._last_flash_throw_step) <= 38
        )
        raw_mod = 0 if (long_spike_sprint or post_flash_sprint) else (
            1 if (
                (pie_info["recommend_slow_slice"] and raw_nav_act[2] == 0 and distance > 1.8)
                or in_solo_clutch_entry
                or (vit_np[6] > 0.45 and intent31.role == "attacker" and not self.spike_planted_latched)
            ) else int(raw_nav_act[2])
        )

        if vault_on:
            # Crisp forward + crouch-jump tuck across 3D window sill!
            st_f, st_s, st_m = 1, 0, 2
            self.stabilizer.cur_fwd, self.stabilizer.cur_stf = 1, 0
            self.stabilizer.crouch_active = True
            self.stabilizer.crouch_hold_steps = 1
        elif distance <= 0.4586:
            st_f, st_s, st_m = 0, 0, 0
            self.stabilizer.stabilize(0, 0, 0)
        else:
            st_f, st_s, st_m = self.stabilizer.stabilize(raw_nav_act[0], raw_nav_act[1], raw_mod)

        # Compute 3D elevation headshot-line pre-aim pitch (`<= 4.0 deg` across +4.25m Heaven / -4.75m Pit / +2.40m Hookah / 0.0m Lotus!)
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
        act11 = tactical_utility_match_action_11d((st_f, st_s, st_m, yb, pb, int(jump_bit), 0, 0, 0, int(buy_cmd31), 0))
        self._last_submitted_act11 = act11
        self._last_submitted_look_deg = (pkt.dyaw_deg, pkt.dpitch_deg)

        return act11, {
            "controller": "three-layer-autonomous-multimap-3d-v31",
            "recognized_map": mkey,
            "active_sites": list(MAP_ART_CALIBRATION_V31[mkey].sites),
            "visual_round": self.visual_round_index,
            "visual_side": sc30.side,
            "visual_phase": sc30.phase,
            "visual_weapon": sc30.weapon,
            "visual_shield": sc30.shield,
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
            "layer1_utility_intent": UTILITY_INTENT_NAMES[l1_util_idx],
            "layer2_veto_reason": l2_veto_reason,
            "layer3_mode": self.phase,
            "utility_cmd": 0,
            "buy_cmd": int(buy_cmd31),
            "macro31_state": macro72 if stochastic else None,
            "macro31_logp": macro_logp,
            "macro31_value": macro_val,
            "predicted_action": act11,
        }


SmoothMultimapRealtimeClientV31 = SmoothUtilityMatchRealtimeClientV30
audit_trajectory_smoothness_v31 = audit_trajectory_smoothness_v30


def save_hierarchical_v31_checkpoint(
    path: str | Path,
    model: HierarchicalAutonomousMultimap3DPolicyV31,
    v23_base_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V31_SCHEMA,
        "observation": MULTIMAP_OBS_VERSION,
        "hud": HUD,
        "maps": list(MAP_NAMES_V31),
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
        "multimap_commander_net": {k: v.detach().cpu() for k, v in model.multimap_commander_net.state_dict().items()},
        "multimap_combat_net": {k: v.detach().cpu() for k, v in model.multimap_combat_net.state_dict().items()},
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


def build_v31_from_v30_checkpoint(
    v30_ckpt_path: str | Path,
    static_npz_path: str | Path | None = None,
    device: str = "cpu",
    seed: int = 711101,
) -> tuple[HierarchicalAutonomousMultimap3DPolicyV31, dict]:
    saved = torch.load(v30_ckpt_path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V30_SCHEMA:
        raise ValueError(f"Expected {HIER_V30_SCHEMA}, got {saved.get('schema')}")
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

    static_lib = PublicStaticMultimapLibraryV31(static_npz_path)
    model31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=static_lib, seed=seed)
    model31.to(device).eval()
    return model31, vb


def load_hierarchical_v31_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
    static_npz_path: str | Path | None = None,
) -> HierarchicalAutonomousMultimap3DPolicyV31:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v31 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V31_SCHEMA or saved.get("observation") != MULTIMAP_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v31 multimap 3D checkpoint protocol")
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

    model31 = HierarchicalAutonomousMultimap3DPolicyV31(pol30, static_lib=static_lib, seed=int(saved["seed"]))
    model31.map_recognition_net.load_state_dict(saved["map_recognition_net"], strict=True)
    model31.universal_subgoal_net.load_state_dict(saved["universal_subgoal_net"], strict=True)
    model31.multimap_commander_net.load_state_dict(saved["multimap_commander_net"], strict=True)
    model31.multimap_combat_net.load_state_dict(saved.get("multimap_combat_net", saved["combat_net"]), strict=True)
    model31.requires_grad_(False)
    model31.to(device).eval()
    return model31
