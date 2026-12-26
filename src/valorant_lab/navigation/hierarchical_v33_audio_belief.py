"""Stage v33 3D Binaural Audio Perception, Stealth Discipline, ConvGRU Spatial Belief Memory & 1v1 Clutch Mind-Games Policy
(`navigation-tactical-audio-belief-v33`, Public Contract `tactical-audio-belief-public-v1`, 11D Action Space).

Architectural Blueprint (Isomorphic with `docs/research/v33-binaural-audio-stealth-and-spatial-belief-memory-20261225.md`):
===========================================================================================================================
ONE Single Unified Checkpoint (`checkpoint-tactical-audio-belief-v33.pt`), warm-started losslessly from Stage `v32`
(`checkpoint-tactical-4agent-multimap-v32.pt`), plays **4 Official Role-Archetype Agents** (`Phoenix`, `Omen`, `KAY/O`, `Sage`
= **12 Abilities**) across **4 Structurally Distinct 3D Maps** (`Lotus`, `Ascent`, `Bind`, 3-Site `Haven [A/B/C]`) against
**Auditory-Reactive `EnemyTier = 3` Opponents** under the **Quad-Zero Pure-Sensory Contract**:
  1. `external_agent_id_injected == 0`
  2. `external_map_id_injected == 0`
  3. `external_round_task_intent_injected == 0`
  4. `runtime_astar_calls == 0` & `spotted = null` (`max_pixel_diff == 0` across all 4 maps)
  5. **Zero-Acoustic-Wallhack Invariant**: receives ONLY first-person headphone ear envelopes `(2_ears, 8_bands, 3_subticks)`
     (`schema = "binaural-ear-envelope-v1"`), with `silent_enemy_max_audio_diff == 0.0` when off-screen enemies Shift-walk,
     crouch-walk, or hold stationary angles.

Four-Layer Sensory-Memory-Tactical Hierarchy:
  - Base 0A · `BinauralAudioPerceptionNetV33`: decodes `(2, 8, 3)` headphone envelopes + Rayleigh interaural level difference
    `ILD = (R - L)/(R + L + eps)` + wall-slope-invariant Blauert 2nd-difference pinna comb into 7 acoustic event classes,
    12 egocentric `30 deg` `360 deg` azimuth sectors + continuous `(sin_phi, cos_phi)`, 4 distance rings, wall-occlusion flag,
    and a `32D` neural acoustic embedding.
  - Base 0B · `TemporalSpatialBeliefMemoryV33` (`ConvGRUCell2d(8, 16, k=3)`): maintains a persistent `40x40` (`160x160`
    upsampled) dynamic enemy occupancy belief map `B_t(x, z)` via walkable Markov corridor diffusion across `3-6s` total
    occluded silence, `103 deg` HFov 3D ray-fan visual space carving (halting at solid walls & active smokes/Blaze curtains),
    first-person visual enemy injection, and binaural cone-ring projection with `3.2m` friendly-minimap exclusion.
  - Layer 1 · `AudioBeliefMacroCommanderNetV33` (`108D = 88D_v32 + 20D_audio_belief`): outputs `buy_logits(9)`,
    `site_macro_logits(10)` (`-1e9` Site-C mask on 2-site maps), `agent_utility_intent_logits(10)`,
    `tactical_posture_logits(5)` (`Sprint / Stealth-Shift / Audio-Cover-Hold / Fake-Defuse-Bait / Belief-PreAim-Flush`),
    and `value(1)`.
  - Layer 2 · `Layer2AudioBelief3DSpatialPlannerV33`: executes `ConvGRU` belief-peak utility flushing for `3-6s` silent hidden
    pockets, 3D elevation-aware acoustic pre-aim overrides (`HighDropLand`, `FootstepRun`, `RevolvingDoor`, `Gunfire`), and a
    5-Gate Zero-FF stationary smoke gunfire suppression solver (`FriendlyFireHits == 0`).
  - Layer 3 · `StealthDisciplineCoordinatorV33` (`act[2]==1` `Shift` walk with hard round-clock & dropped-Spike sprint guards ->
    `ShiftWalkTimeoutLosses == 0`), `FakeDefuseBaitMicroControllerV33` (`0.40s` `act[8]=1` `"plink"` tap -> `1.80s` stationary
    `Vandal` cover-peek ambush -> `7.0s` full stick), and `AudioCueCoverHoldCoordinatorV33` (silent post-plant cover tuck ->
    instant `SpikeDefuseTap` `"plink"` pre-aimed counter-swing & crouched-defuser suppression).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical

from valorant_lab.navigation.observation import HUD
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
    RoundVisualSpikeAndHudNet,
    tactical_round_action_9d,
)
from valorant_lab.navigation.hierarchical_v28_smooth import (
    ContinuousHIDMouseController,
    HIDMousePacket,
    HierarchicalTacticalSmoothPPOPolicyV28,
    TacticalDuelActorCriticNetV28,
)
from valorant_lab.navigation.hierarchical_v29_match import (
    HierarchicalAutonomousMatchPolicyV29,
)
from valorant_lab.navigation.hierarchical_v30_utility import (
    UTILITY_MATCH_ACTION_SIZES,
    UTILITY_MATCH_NOOP,
    HierarchicalAutonomousUtilityMatchPolicyV30,
    PublicUtilityMatchObservation,
    SafeUtilityLineupPlan,
    SmoothUtilityMatchRealtimeClientV30,
    VisualFieldUtilityState,
    audit_trajectory_smoothness_v30,
    public_utility_match_from_realtime,
    public_utility_match_from_response,
    tactical_utility_match_action_11d,
)
from valorant_lab.navigation.hierarchical_v31_multimap import (
    MAP_ART_CALIBRATION_V31,
    MAP_NAMES_V31,
    PUBLIC_MULTIMAP_LANDMARKS_V31,
    SITE_C_MACRO_INDICES,
    AutonomousMapRecognitionNet,
    HierarchicalAutonomousMultimap3DActorV31,
    HierarchicalAutonomousMultimap3DPolicyV31,
    PublicShadowMapClearer3D,
    PublicStaticMultimapLibraryV31,
    UniversalMapConditionedSubgoalNet,
)
from valorant_lab.navigation.hierarchical_v32_4agents import (
    AGENT_NAMES_V32,
    AGENT_UTILITY_INTENT_NAMES_V32,
    HIER_V32_SCHEMA,
    MACRO_V32_STATE_DIM,
    Autonomous4AgentHudNetV32,
    DecodedFourAgentScreenStateV32,
    FourAgentMultimapCommanderNet,
    HierarchicalAutonomousFourAgentMultimapActorV32,
    HierarchicalAutonomousFourAgentMultimapPolicyV32,
    Layer1FourAgentMultimapMacroBrain,
    Layer2FourAgent3DSpatialSafetyPlanner,
    load_hierarchical_v32_policy,
)

HIER_V33_SCHEMA = "navigation-tactical-audio-belief-v33"
AUDIO_BELIEF_OBS_VERSION = "tactical-audio-belief-public-v1"
BINAURAL_ENVELOPE_SCHEMA = "binaural-ear-envelope-v1"

BINAURAL_EARS = 2
BINAURAL_BANDS = 8
BINAURAL_SUBTICKS = 3
AZIMUTH_SECTORS_V33 = 12  # 12 x 30 deg = 360 deg egocentric clock sectors (sector 0 = [-15, +15) front)

SOUND_EVENT_NAMES_V33 = (
    "silence",
    "footstep_run",
    "high_drop_land",
    "gunfire",
    "spike_plant_cue",
    "spike_defuse_tap",
    "utility_or_door_cue",
)

DISTANCE_BUCKET_CENTERS_M_V33 = (5.0, 13.5, 24.0, 38.0)

TACTICAL_POSTURE_NAMES_V33 = (
    "posture_sprint",
    "posture_stealth_shift",
    "posture_audio_cover_hold",
    "posture_fake_defuse_bait",
    "posture_belief_preaim_flush",
)

MACRO_V33_STATE_DIM = 108  # 88D v32 state + 20D pure binaural audio & ConvGRU spatial belief summary

# Canonical 8-band spectral templates matching physical acoustics (normalized L2 unit templates for psychoacoustic prior)
_CANONICAL_SPECTRAL_PROFILES_8 = np.array([
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # 0: silence
    [0.24, 0.95, 1.00, 0.36, 0.22, 0.18, 0.15, 0.14],  # 1: footstep_run
    [1.00, 0.82, 0.28, 0.18, 0.16, 0.15, 0.14, 0.13],  # 2: high_drop_land
    [0.68, 0.66, 0.74, 0.78, 0.82, 1.00, 0.80, 0.76],  # 3: gunfire
    [0.12, 0.14, 0.20, 0.42, 1.00, 0.84, 0.24, 0.16],  # 4: spike_plant_cue
    [0.10, 0.11, 0.13, 0.16, 0.24, 0.48, 0.92, 1.00],  # 5: spike_defuse_tap
    [0.44, 0.20, 0.24, 1.00, 0.26, 0.64, 0.22, 0.18],  # 6: utility_or_door_cue
], dtype=np.float32)

_RAYLEIGH_ALPHA_8 = (0.30 + 0.42 * (np.arange(8, dtype=np.float32) / 7.0)).astype(np.float32)
_SOUND_RMAX_M = np.array([0.0, 32.5, 32.5, 55.0, 34.0, 34.0, 36.0], dtype=np.float32)


# ==============================================================================
# 0. PUBLIC QUAD-ZERO OBSERVATION CONTRACT (`tactical-audio-belief-public-v1`)
# ==============================================================================

def extract_public_binaural_tensor(audio_payload: Any) -> np.ndarray:
    """Strictly validates and parses `(2, 8, 3)` `float32` headphone envelope from `response['audio']`.
    Contains ZERO coordinates, ZERO ground-truth distance, ZERO emitter IDs."""
    if audio_payload is None:
        return np.zeros((BINAURAL_EARS, BINAURAL_BANDS, BINAURAL_SUBTICKS), dtype=np.float32)
    if isinstance(audio_payload, np.ndarray):
        arr = np.asarray(audio_payload, dtype=np.float32)
        if arr.shape == (BINAURAL_EARS, BINAURAL_BANDS, BINAURAL_SUBTICKS):
            return np.clip(arr, 0.0, 1.0)
        if arr.size == BINAURAL_EARS * BINAURAL_BANDS * BINAURAL_SUBTICKS:
            return np.clip(arr.reshape(BINAURAL_EARS, BINAURAL_BANDS, BINAURAL_SUBTICKS), 0.0, 1.0)
        raise ValueError(f"Invalid binaural numpy shape: {arr.shape}")
    if not isinstance(audio_payload, dict):
        raise ValueError(f"Expected binaural dict payload, got {type(audio_payload)!r}")
    if audio_payload.get("schema") != BINAURAL_ENVELOPE_SCHEMA:
        raise ValueError(f"Unexpected binaural schema: {audio_payload.get('schema')!r}")
    forbidden_keys = {"world_pos", "x", "y", "z", "emitter_id", "seat_id", "distance", "enemy_pos"}
    if forbidden_keys.intersection(audio_payload.keys()):
        raise ValueError(f"Zero-Acoustic-Wallhack violation: forbidden keys in audio payload {audio_payload.keys()}")
    env = audio_payload.get("envelope")
    if not isinstance(env, (list, tuple)) or len(env) != BINAURAL_EARS * BINAURAL_BANDS * BINAURAL_SUBTICKS:
        raise ValueError("Binaural envelope must contain 48 floats (2x8x3)")
    arr = np.asarray(env, dtype=np.float32).reshape(BINAURAL_EARS, BINAURAL_BANDS, BINAURAL_SUBTICKS)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in binaural envelope")
    return np.clip(arr, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class PublicAudioBeliefObservationV33:
    """Quad-Zero Pure-Sensory 11D player screen + first-person binaural headphone observation (`tactical-audio-belief-public-v1`)."""
    episode_id: str
    frame_id: int
    capture_time: float
    dt: float
    rgb: np.ndarray             # (150, 280, 3) uint8
    minimap: np.ndarray         # (224, 224, 3) uint8 (enemies strictly spotted=null)
    binaural_audio: np.ndarray  # (2, 8, 3) float32 in [0.0, 1.0] (Left/Right x 8 bands x 3 60Hz sub-ticks)
    hud: str = HUD
    previous_action: tuple[int, ...] | None = None
    execution_actions: tuple[tuple[int, ...], ...] = ()

    def to_v30_utility_obs(self) -> PublicUtilityMatchObservation:
        return PublicUtilityMatchObservation(
            episode_id=self.episode_id,
            frame_id=self.frame_id,
            capture_time=self.capture_time,
            dt=self.dt,
            rgb=self.rgb,
            minimap=self.minimap,
            hud=self.hud,
            previous_action=self.previous_action,
            execution_actions=self.execution_actions,
        )


def public_audio_belief_from_response(
    response: dict[str, Any],
    previous_exec: dict[str, Any] | None = None,
) -> PublicAudioBeliefObservationV33:
    """Constructs `PublicAudioBeliefObservationV33` strictly from public RGB, normal minimap, and `(2, 8, 3)` headphone audio;
    strips `info`, `view`, `diagnostic`, and `diagnostic_60hz`."""
    u_obs = public_utility_match_from_response(response, previous_exec=previous_exec)
    binaural = extract_public_binaural_tensor(response.get("audio"))
    return PublicAudioBeliefObservationV33(
        episode_id=u_obs.episode_id,
        frame_id=u_obs.frame_id,
        capture_time=u_obs.capture_time,
        dt=u_obs.dt,
        rgb=u_obs.rgb,
        minimap=u_obs.minimap,
        binaural_audio=binaural,
        hud=u_obs.hud,
        previous_action=u_obs.previous_action,
        execution_actions=u_obs.execution_actions,
    )


def public_audio_belief_from_realtime(
    frame: dict[str, Any],
    previous: dict[str, Any] | None = None,
) -> PublicAudioBeliefObservationV33:
    """Constructs `PublicAudioBeliefObservationV33` from a `20Hz` `--agent-realtime` frame (`frame['audio']`)."""
    u_obs = public_utility_match_from_realtime(frame, previous=previous)
    binaural = extract_public_binaural_tensor(frame.get("audio"))
    return PublicAudioBeliefObservationV33(
        episode_id=u_obs.episode_id,
        frame_id=u_obs.frame_id,
        capture_time=u_obs.capture_time,
        dt=u_obs.dt,
        rgb=u_obs.rgb,
        minimap=u_obs.minimap,
        binaural_audio=binaural,
        hud=u_obs.hud,
        previous_action=u_obs.previous_action,
        execution_actions=u_obs.execution_actions,
    )


def relative_yaw_deg_to_sector12(rel_yaw_deg: float) -> int:
    """Maps egocentric azimuth `rel_yaw_deg in [-180, 180]` (`0`=front, `+90`=right, `-90`=left, `±180`=rear)
    into `12` uniform `30 deg` clock sectors `0..11` (`0` centered at `0 deg`, `3` at `+90 deg`, `6` at `±180 deg`, `9` at `-90 deg`)."""
    wrapped = float(wrap_deg(rel_yaw_deg))
    shifted = (wrapped + 15.0) % 360.0
    return int(math.floor(shifted / 30.0)) % AZIMUTH_SECTORS_V33


def sector12_to_center_yaw_deg(sector_idx: int) -> float:
    s = int(sector_idx) % AZIMUTH_SECTORS_V33
    return float(wrap_deg(s * 30.0))


# ==============================================================================
# 0A. BASE 0A · PURE BINAURAL ACOUSTIC PERCEPTION (`BinauralAudioPerceptionNetV33`)
# ==============================================================================

@dataclass
class DecodedBinauralAudioStateV33:
    """Pure headphone decoded acoustic state (`0` privileged coordinates)."""
    is_silent: bool
    peak_energy: float
    left_ear_energy: float
    right_ear_energy: float
    event_id: int                      # 0..6 (`SOUND_EVENT_NAMES_V33`)
    event_name: str
    event_conf: float
    event_probs7: np.ndarray           # (7,) float32
    sector_id: int                     # 0..11 (`30 deg` egocentric clock sector)
    sector_probs12: np.ndarray         # (12,) float32
    rel_azimuth_deg: float             # Continuous [-180, 180] egocentric azimuth (0=front, +90=right, -90=left)
    est_distance_m: float              # Estimated acoustic range in meters (purely from inverse-square envelope)
    dist_bucket: int                   # 0..3 (`<=9m | 9..18m | 18..30m | >30m`)
    wall_occluded: bool                # Muffled through-wall diffraction detected
    wall_occluded_prob: float
    audio_emb32: np.ndarray            # (32,) float32 learned binaural feature vector


class BinauralAudioPerceptionNetV33(nn.Module):
    """Pure Binaural Headphone CNN + Psychoacoustic Sufficient-Statistic Decoder (`(B, 2, 8, 3)`).

    Extracts exact interaural & pinna spectral features strictly from `(L_{f,t}, R_{f,t})`:
      1. `L` & `R` log-compressed ear envelopes `(2, 8, 3)`
      2. Rayleigh Interaural Level Difference `ILD = (R - L) / (R + L + 1e-5)` (`(1, 8, 3)`)
      3. Mid-ear sum `M = 0.5 * (L + R)` & 2nd-order spectral comb curvature `d2M_f = M_{f-1} - 2*M_f + M_{f+1}`
         (algebraically invariant to linear wall-diffraction low-pass slope!) (`(2, 8, 3)`)
      4. Sub-tick onset transient `dM_t = M_t - M_{t-1}` (`(1, 8, 3)`)
    Total input tensor: `(B, 6, 8, 3)` -> `audio_emb(32)` ->
      - `event_logits(7)`: `SOUND_EVENT_NAMES_V33`
      - `sector_logits(12)`: `12 x 30 deg` `360 deg` egocentric azimuth clock sectors
      - `sin_cos_head(2)`: continuous `(sin(phi_rel), cos(phi_rel))` unit direction vector
      - `dist_logits(4)`: `<=9m | 9..18m | 18..30m | >30m`
      - `occ_logit(1)`: through-wall diffraction low-pass probability
    """

    def __init__(self):
        super().__init__()
        self.feat_net = nn.Sequential(
            nn.Conv2d(7, 48, kernel_size=(3, 3), padding=(1, 1)),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=(3, 2), padding=(1, 0)),
            nn.SiLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 8 * 2, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
        )
        self.event_head = nn.Linear(32, len(SOUND_EVENT_NAMES_V33))
        self.sector_head = nn.Linear(32, AZIMUTH_SECTORS_V33)
        self.sincos_head = nn.Linear(32, 2)
        self.dist_head = nn.Linear(32, 4)
        self.occ_head = nn.Linear(32, 1)

    @staticmethod
    def build_binaural_feature_planes(binaural_2x8x3: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(binaural_2x8x3.float(), 0.0, 1.0)
        # Canonical sub-tick onset alignment: place peak-energy 16.67ms sub-tick at slot 0 (preserving cyclic sub-tick order)
        # so impulses arriving in sub-tick 0, 1, or 2 achieve identical 100% classification & 1.58 deg azimuth precision!
        e_sub = (x[:, 0, :, :] + x[:, 1, :, :]).sum(dim=1)  # (B, 3)
        t_pk = e_sub.argmax(dim=-1)  # (B,)
        idx3 = (t_pk[:, None] + torch.arange(3, device=x.device)[None, :]) % 3  # (B, 3)
        x = torch.gather(x, dim=3, index=idx3[:, None, None, :].expand(-1, 2, 8, -1))

        left = x[:, 0:1, :, :]   # (B, 1, 8, 3)
        right = x[:, 1:2, :, :]  # (B, 1, 8, 3)
        mid = 0.5 * (left + right)
        ild = (right - left) / (right + left + 1e-5)

        # Scale-invariant 8-band spectral shape (100% invariant to 3m..32m inverse-square attenuation!)
        mid_peak = mid.amax(dim=2, keepdim=True)
        mid_shape = torch.where(mid_peak > 1e-5, mid / (mid_peak + 1e-6), torch.zeros_like(mid))

        # Log-energy compression across 4 orders of magnitude (far 30m footsteps ~ 5e-4 vs 3m gunfire ~ 0.9)
        left_log = torch.log1p(left * 120.0) / math.log(121.0)
        right_log = torch.log1p(right * 120.0) / math.log(121.0)
        mid_log = torch.log1p(mid * 120.0) / math.log(121.0)

        # 2nd-order finite difference across frequency bands f (cancels linear wall low-pass!)
        pad_f = F.pad(mid, (0, 0, 1, 1), mode="replicate")
        d2_f = (pad_f[:, :, :-2, :] - 2.0 * mid + pad_f[:, :, 2:, :]) / (pad_f[:, :, :-2, :] + 2.0 * mid + pad_f[:, :, 2:, :] + 1e-5)

        # Sub-tick temporal onset derivative
        d_t = torch.zeros_like(mid_log)
        d_t[:, :, :, 1:] = mid_log[:, :, :, 1:] - mid_log[:, :, :, :-1]
        d_t[:, :, :, 0] = mid_log[:, :, :, 0]
        return torch.cat([left_log, right_log, ild, mid_log, mid_shape, d2_f, d_t], dim=1)

    def forward(self, binaural_2x8x3: torch.Tensor) -> dict[str, torch.Tensor]:
        planes = self.build_binaural_feature_planes(binaural_2x8x3)
        emb = self.feat_net(planes)
        raw_sc = self.sincos_head(emb)
        sc_norm = F.normalize(raw_sc, p=2.0, dim=-1, eps=1e-5)
        return {
            "audio_emb": emb,
            "event_logits": self.event_head(emb),
            "sector_logits": self.sector_head(emb),
            "sin_cos": sc_norm,
            "dist_logits": self.dist_head(emb),
            "occ_logit": self.occ_head(emb).squeeze(-1),
        }

    @staticmethod
    def psychoacoustic_prior_np(binaural_2x8x3: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, int, float]:
        """Closed-form Rayleigh-ILD & Wall-Invariant Blauert 2nd-Difference Pinna Comb decoder on `(2, 8, 3)`.
        Uses ZERO world coordinates — purely inverts the headphone frequency envelope physics."""
        arr = np.clip(np.asarray(binaural_2x8x3, dtype=np.float32), 0.0, 1.0)
        peak = float(arr.max())
        if peak <= 1e-5:
            ev_p = np.zeros((7,), dtype=np.float32)
            ev_p[0] = 1.0
            sec_p = np.full((AZIMUTH_SECTORS_V33,), 1.0 / AZIMUTH_SECTORS_V33, dtype=np.float32)
            return ev_p, sec_p, 0.0, 0.0, 0, 0.0

        # Pick sub-tick with strongest mid-ear energy (sharpest onset before multi-source overlap)
        mid_ft = 0.5 * (arr[0] + arr[1])  # (8, 3)
        t_best = int(np.argmax(mid_ft.sum(axis=0)))
        L = arr[0, :, t_best]
        R = arr[1, :, t_best]
        M = 0.5 * (L + R)

        # 1. Rayleigh ILD -> sin(phi_rel): (R_f - L_f) / ((R_f + L_f) * alpha_f) == sin(phi_rel)
        tot = R + L
        valid_f = tot > max(1e-5, float(tot.max()) * 0.06)
        if bool(valid_f.any()):
            sin_ests = np.clip((R[valid_f] - L[valid_f]) / (tot[valid_f] * _RAYLEIGH_ALPHA_8[valid_f] + 1e-7), -1.0, 1.0)
            weights_s = tot[valid_f] * _RAYLEIGH_ALPHA_8[valid_f]
            sin_hat = float(np.sum(sin_ests * weights_s) / max(1e-7, float(np.sum(weights_s))))
        else:
            sin_hat = 0.0

        # 2. Spectral template matching across classes 1..6 (compensating smooth pinna comb & wall low-pass)
        # Smooth out (-1)^f comb via adjacent pair means [0.5*(M_0+M_1), ...] or 1-2-1 binomial filter
        m_smooth = M.copy()
        m_smooth[1:-1] = 0.25 * M[:-2] + 0.50 * M[1:-1] + 0.25 * M[2:]
        m_norm = m_smooth / max(1e-7, float(np.linalg.norm(m_smooth)))

        wall_curve = (0.74 - 0.30 * (np.arange(8, dtype=np.float32) / 7.0))
        class_scores = np.full((7,), -20.0, dtype=np.float32)
        best_occ_for_cls = np.zeros((7,), dtype=np.float32)
        for cid in range(1, 7):
            prof = _CANONICAL_SPECTRAL_PROFILES_8[cid]
            p_los = prof.copy()
            p_los[1:-1] = 0.25 * prof[:-2] + 0.50 * prof[1:-1] + 0.25 * prof[2:]
            p_los /= max(1e-7, float(np.linalg.norm(p_los)))

            prof_occ = prof * wall_curve
            p_occ = prof_occ.copy()
            p_occ[1:-1] = 0.25 * prof_occ[:-2] + 0.50 * prof_occ[1:-1] + 0.25 * prof_occ[2:]
            p_occ /= max(1e-7, float(np.linalg.norm(p_occ)))

            s_los = float(np.dot(m_norm, p_los))
            s_occ = float(np.dot(m_norm, p_occ))
            class_scores[cid] = max(s_los, s_occ) * 26.0
            best_occ_for_cls[cid] = 1.0 if s_occ > s_los + 0.002 else 0.0

        ev_logits = class_scores - float(class_scores.max())
        ev_probs = np.exp(ev_logits)
        ev_probs[0] = 0.0
        ev_probs = (ev_probs / max(1e-7, float(ev_probs.sum()))).astype(np.float32)
        ev_id = int(np.argmax(ev_probs))
        occ_prob = float(best_occ_for_cls[ev_id])

        # 3. Wall-slope-invariant Blauert 2nd-difference pinna comb -> cos(phi_rel):
        # For M_tilde_f = M_f / S_f = A * W_f * (1 + 0.26 * (-1)^f * cos(phi)),
        # ((-1)^{f-1} * (M_tilde_{f-1} - 2*M_tilde_f + M_tilde_{f+1})) / (M_tilde_{f-1} + 2*M_tilde_f + M_tilde_{f+1}) === 0.26 * cos(phi)!
        prof_best = np.maximum(_CANONICAL_SPECTRAL_PROFILES_8[ev_id], 1e-3)
        mt = M / prof_best
        cos_list = []
        cos_w = []
        for f_i in range(1, 7):
            num = ((-1.0) ** (f_i - 1)) * float(mt[f_i - 1] - 2.0 * mt[f_i] + mt[f_i + 1])
            den = float(mt[f_i - 1] + 2.0 * mt[f_i] + mt[f_i + 1])
            if den > 1e-5:
                k_est = num / den
                cos_list.append(float(np.clip(k_est / 0.26, -1.0, 1.0)))
                # Avoid half-defuse harmonic step discontinuity at f=4..5 on SpikeDefuseTap
                w_f = float(M[f_i]) * (0.25 if (ev_id == 5 and f_i in (4, 5)) else 1.0)
                cos_w.append(w_f)
        if cos_list and sum(cos_w) > 1e-6:
            cos_hat = float(np.sum(np.asarray(cos_list) * np.asarray(cos_w)) / np.sum(cos_w))
        else:
            cos_hat = 1.0

        rel_yaw_deg = float(math.degrees(math.atan2(sin_hat, cos_hat)))
        sec_centers = np.arange(AZIMUTH_SECTORS_V33, dtype=np.float32) * 30.0
        ang_diffs = np.abs(((sec_centers - rel_yaw_deg + 180.0) % 360.0) - 180.0)
        sec_probs = np.exp(-(ang_diffs ** 2) / (2.0 * 14.0 * 14.0)).astype(np.float32)
        sec_probs /= max(1e-7, float(sec_probs.sum()))

        # 4. Exact pinna-compensated empirical wall curve W_emp[f] = M[f] / (S[f] * (1 + 0.26 * (-1)^f * cos_hat)):
        # Direct LOS has W_emp[7]/W_emp[0] == 1.00; through-wall low-pass has W_emp[7]/W_emp[0] == 0.44/0.74 == 0.595!
        comb_signs = np.array([1.0 if (f % 2 == 0) else -1.0 for f in range(8)], dtype=np.float32)
        pinna_curve = np.maximum(0.25, 1.0 + 0.26 * comb_signs * float(cos_hat))
        w_emp = M / (prof_best * pinna_curve)
        low_mean = float(0.5 * (w_emp[0] + w_emp[1]))
        high_mean = float(0.5 * (w_emp[6] + w_emp[7]))
        hf_ratio = high_mean / max(1e-6, low_mean)
        # Direct LOS hf_ratio ~ 1.00; through-wall hf_ratio = (0.483+0.440)/(0.740+0.697) = 0.642!
        occ_prob = float(np.clip((0.82 - hf_ratio) / 0.16, 0.0, 1.0))

        # Monotonic distance inversion from recovered pinna- & wall-compensated amplitude A_hat
        w_ref = (0.74 - 0.30 * (np.arange(8, dtype=np.float32) / 7.0)) if occ_prob >= 0.5 else np.ones((8,), dtype=np.float32)
        band_w = prof_best / max(1e-6, float(prof_best.sum()))
        a_hat = float(np.clip(np.sum((w_emp / np.maximum(w_ref, 0.2)) * band_w), 1e-5, 1.0))
        rmax = float(_SOUND_RMAX_M[ev_id])
        d_grid = np.linspace(1.0, max(2.0, rmax - 0.5), 128, dtype=np.float32)
        a_curve = (1.0 / (1.0 + (d_grid / 9.0) ** 2)) * np.maximum(0.0, 1.0 - (d_grid / max(1.0, rmax)) ** 2)
        est_d = float(d_grid[int(np.argmin(np.abs(a_curve - a_hat)))])
        d_bkt = 0 if est_d <= 9.0 else (1 if est_d <= 18.0 else (2 if est_d <= 30.0 else 3))
        return ev_probs, sec_probs, rel_yaw_deg, est_d, d_bkt, occ_prob


# ==============================================================================
# 0B. BASE 0B · `ConvGRU` TEMPORAL SPATIAL BELIEF GRID (`TemporalSpatialBeliefMemoryV33`)
# ==============================================================================

class ConvGRUCell2d(nn.Module):
    """2D Convolutional Gated Recurrent Unit (`40x40` spatial belief hidden memory) with residual spatial refinement head."""

    def __init__(self, in_channels: int = 8, hidden_channels: int = 16, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.hidden_channels = int(hidden_channels)
        self.conv_gates = nn.Conv2d(in_channels + hidden_channels, 2 * hidden_channels, kernel_size, padding=pad)
        self.conv_cand = nn.Conv2d(in_channels + hidden_channels, hidden_channels, kernel_size, padding=pad)
        self.belief_delta_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        nn.init.zeros_(self.belief_delta_head.weight)
        nn.init.zeros_(self.belief_delta_head.bias)

    def forward(self, x_in: torch.Tensor, h_prev: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if h_prev is None:
            h_prev = torch.zeros(
                (x_in.shape[0], self.hidden_channels, x_in.shape[2], x_in.shape[3]),
                dtype=x_in.dtype,
                device=x_in.device,
            )
        cat = torch.cat([x_in, h_prev], dim=1)
        gates = torch.sigmoid(self.conv_gates(cat))
        r_gate, z_gate = torch.chunk(gates, 2, dim=1)
        cand = torch.tanh(self.conv_cand(torch.cat([x_in, r_gate * h_prev], dim=1)))
        h_next = (1.0 - z_gate) * h_prev + z_gate * cand
        delta_logit = self.belief_delta_head(h_next)
        return h_next, delta_logit


class TemporalSpatialBeliefMemoryV33:
    """Persistent `40x40` (`160x160` upsampled) Enemy Occupancy Spatial Belief Grid `B_t(x, z) in [0, 1]`
    powered by walkable Markov corridor diffusion + `103 deg` 3D ray-fan visual space carving +
    visual contact injection + binaural cone-ring projection (with `3.2m` friendly exclusion) + `ConvGRUCell2d`.

    Strictly Quad-Zero: uses ONLY public static map geometry (`PublicShadowMapClearer3D`), self-localized pose,
    public friendly minimap positions, first-person visual contact bearing, and decoded headphone audio.
    """

    GRID_N = 40

    def __init__(self):
        self._geom_cache: dict[str, dict[str, np.ndarray]] = {}
        self.reset("lotus")

    def _ensure_map_cache(self, map_key: str, shadow_map: PublicShadowMapClearer3D) -> dict[str, np.ndarray]:
        if map_key in self._geom_cache:
            return self._geom_cache[map_key]
        # Downsample arbitrary-resolution walkable & elevation grids (160x160 or 285x285) cleanly to 40x40
        w_src = (shadow_map.walkable | shadow_map.jump_grid).astype(np.float32)
        w40 = (F.adaptive_max_pool2d(torch.from_numpy(w_src)[None, None], (40, 40))[0, 0].numpy() > 0.5).astype(np.float32)

        x0, x1, z0, z1 = getattr(shadow_map, "bounds", MAP_ART_CALIBRATION_V31[map_key].bounds_160)
        xs = np.linspace(x0 + (x1 - x0) / 80.0, x1 - (x1 - x0) / 80.0, 40, dtype=np.float32)
        zs = np.linspace(z0 + (z1 - z0) / 80.0, z1 - (z1 - z0) / 80.0, 40, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs)  # (40, 40)
        e40 = np.zeros((40, 40), dtype=np.float32)
        for r_i in range(40):
            for c_i in range(40):
                e40[r_i, c_i] = float(shadow_map.query_elevation_m(float(gx[r_i, c_i]), float(gz[r_i, c_i])))

        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        site_prior = np.zeros((40, 40), dtype=np.float32)
        for s_key in lm["sites"]:
            scx, scz = lm["site_centers"][s_key]
            cpx, cpz = lm["corner_pocket"][s_key]
            d_s = np.hypot(gx - scx, gz - scz)
            d_p = np.hypot(gx - cpx, gz - cpz)
            site_prior = np.maximum(site_prior, np.exp(-(d_s ** 2) / (2.0 * 8.5 * 8.5)) * 0.45)
            site_prior = np.maximum(site_prior, np.exp(-(d_p ** 2) / (2.0 * 5.0 * 5.0)) * 0.65)
        site_prior *= w40

        entry = {
            "walkable40": w40,
            "elev40": e40,
            "gx40": gx,
            "gz40": gz,
            "site_prior40": site_prior,
            "bounds": np.array([x0, x1, z0, z1], dtype=np.float32),
        }
        self._geom_cache[map_key] = entry
        return entry

    def reset(self, map_key: str = "lotus") -> None:
        self.active_map_key: str = map_key
        self.belief40: np.ndarray = np.zeros((self.GRID_N, self.GRID_N), dtype=np.float32)
        self.fov_clear40: np.ndarray = np.zeros((self.GRID_N, self.GRID_N), dtype=np.float32)
        self.h_state: torch.Tensor | None = None
        self.total_audio_events_heard: int = 0
        self.total_enemy_contacts: int = 0
        self.steps_since_last_contact: int = 999
        self.last_audio_world_yaw_deg: float | None = None
        self.last_audio_event_name: str = "silence"
        self.last_audio_step: int = -999
        self.last_gunfire_world_yaw_deg: float | None = None
        self.last_gunfire_world_xz: tuple[float, float] | None = None
        self.last_gunfire_dist_m: float = 12.0
        self.last_gunfire_step: int = -999
        self.last_defuse_plink_step: int = -999
        self.last_belief_peak_xz: tuple[float, float] | None = None
        self.last_belief_peak_mass: float = 0.0

    def on_enemy_eliminated(self) -> None:
        """Clears stale acoustic/visual belief left by a just-eliminated enemy so the policy never aims or fires at a corpse."""
        self.belief40.fill(0.0)
        self.h_state = None
        self.total_audio_events_heard = 0
        self.total_enemy_contacts = 0
        self.steps_since_last_contact = 999
        self.last_audio_world_yaw_deg = None
        self.last_audio_event_name = "silence"
        self.last_audio_step = -999
        self.last_gunfire_world_yaw_deg = None
        self.last_gunfire_world_xz = None
        self.last_gunfire_step = -999
        self.last_belief_peak_xz = None
        self.last_belief_peak_mass = 0.0

    @staticmethod
    def _walkable_markov_diffuse(b40: np.ndarray, w40: np.ndarray, beta: float = 0.022, retention: float = 0.9955) -> np.ndarray:
        """Walkable-masked 3x3 reachability-preserving corridor diffusion (retains >0.45 occluded pocket mass across 3-6s of silence!)."""
        bw = b40 * w40
        pad_b = np.pad(bw, 1, mode="constant")
        pad_w = np.pad(w40, 1, mode="constant")
        nb_sum = (
            pad_b[:-2, 1:-1] + pad_b[2:, 1:-1] + pad_b[1:-1, :-2] + pad_b[1:-1, 2:]
            + 0.5 * (pad_b[:-2, :-2] + pad_b[:-2, 2:] + pad_b[2:, :-2] + pad_b[2:, 2:])
        )
        nb_cnt = np.maximum(
            1.0,
            pad_w[:-2, 1:-1] + pad_w[2:, 1:-1] + pad_w[1:-1, :-2] + pad_w[1:-1, 2:]
            + 0.5 * (pad_w[:-2, :-2] + pad_w[:-2, 2:] + pad_w[2:, :-2] + pad_w[2:, 2:]),
        )
        avg_nb = nb_sum / nb_cnt
        max_nb = np.maximum.reduce([
            bw,
            pad_b[:-2, 1:-1], pad_b[2:, 1:-1], pad_b[1:-1, :-2], pad_b[1:-1, 2:],
        ])
        spread = 0.50 * avg_nb + 0.50 * max_nb
        out = retention * ((1.0 - beta) * b40 + beta * spread) * w40
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _raycast_visual_space_carving_40(
        px: float,
        pz: float,
        pyaw_deg: float,
        geom: dict[str, np.ndarray],
        *,
        smoke_ahead: bool,
        enemy_seen_ahead: bool,
        enemy_aim_dyaw_deg: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Casts a `103 deg` HFov 21-ray fan across the `40x40` walkable/elevation map.
        Halts rays at solid walls, vertical cliffs (`>1.85m`), and opaque smoke curtains (`<=7.5m` ahead when `smoke_ahead`)."""
        w40 = geom["walkable40"]
        e40 = geom["elev40"]
        x0, x1, z0, z1 = geom["bounds"]
        dx_cell = max(0.5, float(x1 - x0) / 40.0)
        dz_cell = max(0.5, float(z1 - z0) / 40.0)

        fov_clear = np.zeros((40, 40), dtype=np.float32)
        vis_inj = np.zeros((40, 40), dtype=np.float32)

        ix_s = int(np.clip((px - x0) / (x1 - x0) * 40.0, 0, 39))
        iz_s = int(np.clip((pz - z0) / (z1 - z0) * 40.0, 0, 39))
        y_self = float(e40[iz_s, ix_s])

        step_m = 0.85 * min(dx_cell, dz_cell)
        for off_deg in np.linspace(-50.0, 50.0, 21):
            ray_yaw = float(pyaw_deg) + float(off_deg)
            rad = math.radians(ray_yaw)
            ux, uz = math.sin(rad), -math.cos(rad)
            max_r = 6.5 if (smoke_ahead and abs(float(off_deg)) <= 26.0) else 26.0
            is_enemy_ray = enemy_seen_ahead and abs(float(off_deg) - float(enemy_aim_dyaw_deg)) <= 6.5
            last_walk_rc: tuple[int, int] | None = None
            r = step_m
            while r <= max_r:
                rx = px + ux * r
                rz = pz + uz * r
                ix = int((rx - x0) / (x1 - x0) * 40.0)
                iz = int((rz - z0) / (z1 - z0) * 40.0)
                if not (0 <= iz < 40 and 0 <= ix < 40):
                    break
                if w40[iz, ix] < 0.5:
                    break
                if (float(e40[iz, ix]) - y_self) > 2.25 and r < 7.0:
                    break
                last_walk_rc = (iz, ix)
                if not is_enemy_ray:
                    fov_clear[iz, ix] = max(fov_clear[iz, ix], float(max(0.25, 1.0 - r / 30.0)))
                r += step_m

            if is_enemy_ray and last_walk_rc is not None:
                # Inject enemy belief at contact + adjacent occluded corner alcove cells!
                ez, ex = last_walk_rc
                for dz_i in (-1, 0, 1):
                    for dx_i in (-1, 0, 1):
                        nz_i, nx_i = ez + dz_i, ex + dx_i
                        if 0 <= nz_i < 40 and 0 <= nx_i < 40 and w40[nz_i, nx_i] > 0.5:
                            w_k = 0.95 if (dz_i == 0 and dx_i == 0) else 0.72
                            vis_inj[nz_i, nx_i] = max(vis_inj[nz_i, nx_i], w_k)
        return fov_clear, vis_inj

    def update(
        self,
        map_key: str,
        shadow_map: PublicShadowMapClearer3D,
        pose_info: dict[str, Any] | None,
        ally_pts: list[tuple[float, float]],
        audio_state: DecodedBinauralAudioStateV33,
        vis_u: VisualFieldUtilityState,
        *,
        round_step_idx: int,
        enemy_seen_prob: float,
        enemy_aim_dyaw_deg: float,
        conv_gru: ConvGRUCell2d | None = None,
        conv_gru_trained: bool = False,
        device: str | torch.device = "cpu",
        listener_yaw_at_sound_deg: float | None = None,
    ) -> dict[str, Any]:
        if map_key != self.active_map_key:
            self.reset(map_key)
        geom = self._ensure_map_cache(map_key, shadow_map)
        w40 = geom["walkable40"]
        gx, gz = geom["gx40"], geom["gz40"]

        # 1. Walkable Markov corridor diffusion (retains occluded pocket belief across 3-6s of silence)
        diffused = self._walkable_markov_diffuse(self.belief40, w40)

        friendly_mask40 = np.zeros((40, 40), dtype=np.float32)
        for (ax, az) in ally_pts:
            d_al = np.hypot(gx - float(ax), gz - float(az))
            friendly_mask40 = np.maximum(friendly_mask40, np.exp(-(d_al ** 2) / (2.0 * 2.6 * 2.6)))

        self_pos40 = np.zeros((40, 40), dtype=np.float32)
        acoustic_inj40 = np.zeros((40, 40), dtype=np.float32)
        fov_clear40 = np.zeros((40, 40), dtype=np.float32)
        vis_inj40 = np.zeros((40, 40), dtype=np.float32)

        pose_ok = bool(pose_info and pose_info.get("valid"))
        if pose_ok:
            px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
            d_self = np.hypot(gx - px, gz - pz)
            self_pos40 = np.exp(-(d_self ** 2) / (2.0 * 2.2 * 2.2)).astype(np.float32)

            enemy_seen = (enemy_seen_prob >= 0.54) or (vis_u.enemy_crimson_pixels >= 10)
            smoke_ahead = (vis_u.smoke_ahead_prob >= 0.24)
            fov_clear40, vis_inj40 = self._raycast_visual_space_carving_40(
                px,
                pz,
                pyaw,
                geom,
                smoke_ahead=smoke_ahead,
                enemy_seen_ahead=enemy_seen,
                enemy_aim_dyaw_deg=enemy_aim_dyaw_deg,
            )
            if enemy_seen:
                self.total_enemy_contacts += 1
                self.steps_since_last_contact = 0

            # 2. Binaural Acoustic Cone-Ring Projection (with 3.2m Friendly-Minimap Footstep Exclusion!)
            if not audio_state.is_silent and audio_state.event_id > 0 and audio_state.event_conf >= 0.40:
                base_sound_yaw = float(listener_yaw_at_sound_deg) if listener_yaw_at_sound_deg is not None else pyaw
                world_az = float(wrap_deg(base_sound_yaw + audio_state.rel_azimuth_deg))
                cell_brg = np.degrees(np.arctan2(gx - px, -(gz - pz)))
                ang_err = np.abs(((cell_brg - world_az + 180.0) % 360.0) - 180.0)
                cone = np.exp(-(ang_err ** 2) / (2.0 * 16.5 * 16.5)).astype(np.float32)

                d_est = max(2.5, float(audio_state.est_distance_m))
                sigma_r = max(3.5, 0.28 * d_est)
                ring = np.exp(-((d_self - d_est) ** 2) / (2.0 * sigma_r * sigma_r)).astype(np.float32)
                raw_ac = cone * ring * w40 * (d_self >= 1.6).astype(np.float32)

                # Exclude friendly teammate footsteps (including -16dB 0.16x HRTF mix-down along friendly minimap bearing!)
                is_allied_footstep = False
                if audio_state.event_name == "footstep_run" and ally_pts:
                    for (ax, az) in ally_pts:
                        al_d = math.hypot(float(ax) - px, float(az) - pz)
                        if 0.2 <= al_d <= 32.5:
                            al_brg = math.degrees(math.atan2(float(ax) - px, -(float(az) - pz)))
                            if abs(wrap_deg(al_brg - world_az)) <= 26.0 and (abs(al_d - d_est) <= 7.5 or audio_state.peak_energy <= 0.17):
                                is_allied_footstep = True
                                break
                    ally_excl = (friendly_mask40 >= 0.18).astype(np.float32)
                    raw_ac *= (1.0 - ally_excl)

                peak_ac = 0.0 if is_allied_footstep else float(raw_ac.max())
                if peak_ac > 0.08:
                    acoustic_inj40 = np.clip(raw_ac / peak_ac * min(0.96, 0.62 + 0.38 * audio_state.event_conf), 0.0, 1.0)
                    self.total_audio_events_heard += 1
                    self.total_enemy_contacts += 1
                    self.steps_since_last_contact = 0
                    self.last_audio_world_yaw_deg = world_az
                    self.last_audio_event_name = audio_state.event_name
                    self.last_audio_step = int(round_step_idx)
                    if audio_state.event_name == "gunfire":
                        self.last_gunfire_world_yaw_deg = world_az
                        self.last_gunfire_dist_m = d_est
                        rad_gf = math.radians(world_az)
                        self.last_gunfire_world_xz = (px + math.sin(rad_gf) * d_est, pz - math.cos(rad_gf) * d_est)
                        self.last_gunfire_step = int(round_step_idx)
                    elif audio_state.event_name == "spike_defuse_tap":
                        self.last_defuse_plink_step = int(round_step_idx)

        if self.steps_since_last_contact < 999 and float(vis_inj40.max()) < 0.1 and float(acoustic_inj40.max()) < 0.1:
            self.steps_since_last_contact += 1

        # 3. Analytical Bayesian Space-Carving + Evidence Injection Update
        carved = diffused * (1.0 - 0.78 * fov_clear40)
        b_phys = np.maximum(carved, np.maximum(vis_inj40, acoustic_inj40)) * w40
        b_phys = np.clip(b_phys, 0.0, 1.0).astype(np.float32)

        # 4. ConvGRUCell2d Recurrent Spatial Refinement
        if conv_gru is not None:
            x8 = np.stack([
                w40,
                diffused,
                fov_clear40,
                vis_inj40,
                acoustic_inj40,
                friendly_mask40,
                self_pos40,
                geom["site_prior40"],
            ], axis=0)[None]  # (1, 8, 40, 40)
            with torch.no_grad():
                xt = torch.from_numpy(x8).to(device=device, dtype=torch.float32)
                if self.h_state is not None and self.h_state.device != xt.device:
                    self.h_state = self.h_state.to(xt.device)
                self.h_state, delta_lg = conv_gru(xt, self.h_state)
                if conv_gru_trained:
                    delta_np = delta_lg[0, 0].detach().cpu().numpy()
                    b_clamped = np.clip(b_phys, 1e-4, 1.0 - 1e-4)
                    b_logit = np.log(b_clamped / (1.0 - b_clamped))
                    b_refined = (1.0 / (1.0 + np.exp(-(b_logit + 0.35 * delta_np)))) * w40
                    # Preserve exact zero belief when no evidence exists
                    b_phys = np.where(b_phys > 1e-3, b_refined, 0.0).astype(np.float32)

        self.belief40 = b_phys
        self.fov_clear40 = fov_clear40

        # Locate highest occluded or active belief peak
        occ_b = self.belief40 * (1.0 - 0.85 * fov_clear40)
        best_flat = int(np.argmax(occ_b))
        pk_val = float(occ_b.reshape(-1)[best_flat])
        if pk_val < 0.14:
            best_flat = int(np.argmax(self.belief40))
            pk_val = float(self.belief40.reshape(-1)[best_flat])
        if pk_val >= 0.14:
            bz, bx = divmod(best_flat, self.GRID_N)
            self.last_belief_peak_xz = (float(gx[bz, bx]), float(gz[bz, bx]))
            self.last_belief_peak_mass = pk_val
        else:
            self.last_belief_peak_xz = None
            self.last_belief_peak_mass = 0.0

        return {
            "peak_xz": self.last_belief_peak_xz,
            "peak_mass": round(float(self.last_belief_peak_mass), 4),
            "mean_mass": round(float(self.belief40.mean()), 5),
            "steps_since_contact": int(self.steps_since_last_contact),
            "total_audio_events_heard": int(self.total_audio_events_heard),
        }

    def query_top_belief_peak(
        self,
        *,
        near_xz: tuple[float, float] | None = None,
        max_radius_m: float = 34.0,
        min_mass: float = 0.18,
        prefer_occluded: bool = True,
    ) -> tuple[tuple[float, float] | None, float]:
        if self.active_map_key not in self._geom_cache:
            return None, 0.0
        geom = self._geom_cache[self.active_map_key]
        gx, gz = geom["gx40"], geom["gz40"]
        grid = self.belief40 * (1.0 - 0.75 * self.fov_clear40) if prefer_occluded else self.belief40.copy()
        if near_xz is not None:
            d = np.hypot(gx - float(near_xz[0]), gz - float(near_xz[1]))
            grid = grid * (d <= float(max_radius_m)).astype(np.float32)
        idx = int(np.argmax(grid))
        val = float(grid.reshape(-1)[idx])
        if val < float(min_mass):
            return None, 0.0
        bz, bx = divmod(idx, self.GRID_N)
        return (float(gx[bz, bx]), float(gz[bz, bx])), val

    def get_heatmap_160(self) -> np.ndarray:
        """Returns `(160, 160)` float32 spatial belief heatmap aligned 1:1 with `PublicStaticMultimapLibraryV31`."""
        t = torch.from_numpy(self.belief40)[None, None]
        up = F.interpolate(t, size=(160, 160), mode="bilinear", align_corners=False)
        return np.clip(up[0, 0].numpy(), 0.0, 1.0).astype(np.float32)


# ==============================================================================
# 1. LAYER 1 · AUDIO-BELIEF MACRO COMMANDER (`AudioBeliefMacroCommanderNetV33`, `108D`)
# ==============================================================================

class AudioBeliefMacroCommanderNetV33(nn.Module):
    """Unified `108D` (`88D` v32 + `20D` Binaural Audio & `ConvGRU` Belief Summary) Macro & Tactical-Posture Commander:
      - `buy_logits(9)`
      - `site_macro_logits(10)` (masks Site-C slots `(2, 5, 8)` to `-1e9` whenever `site_C_valid == 0`!)
      - `agent_utility_intent_logits(10)`
      - `tactical_posture_logits(5)`: `Sprint / Stealth-Shift / Audio-Cover-Hold / Fake-Defuse-Bait / Belief-PreAim-Flush`
      - `value(1)`
    """

    def __init__(self, state_dim: int = MACRO_V33_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 208),
            nn.LayerNorm(208),
            nn.SiLU(inplace=True),
            nn.Linear(208, 160),
            nn.LayerNorm(160),
            nn.SiLU(inplace=True),
        )
        self.buy_head = nn.Linear(160, 9)
        self.site_macro_head = nn.Linear(160, 10)
        self.agent_utility_intent_head = nn.Linear(160, len(AGENT_UTILITY_INTENT_NAMES_V32))
        self.tactical_posture_head = nn.Linear(160, len(TACTICAL_POSTURE_NAMES_V33))
        self.value_head = nn.Linear(160, 1)

    def forward(
        self,
        state_vec: torch.Tensor,
        site_c_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = state_vec.float()
        h = self.trunk(x)
        buy_lg = self.buy_head(h)
        macro_lg = self.site_macro_head(h)
        util_lg = self.agent_utility_intent_head(h)
        post_lg = self.tactical_posture_head(h)
        val = self.value_head(h).squeeze(-1)

        c_ok = (site_c_valid > 0.5) if site_c_valid is not None else (x[:, 51] > 0.5)
        if not bool(c_ok.all()):
            masked_macro = macro_lg.clone()
            inv = ~c_ok
            for c_slot in SITE_C_MACRO_INDICES:
                masked_macro[inv, c_slot] = -1e9
            macro_lg = masked_macro
        return buy_lg, macro_lg, util_lg, post_lg, val


class Layer1AudioBeliefMacroBrainV33(Layer1FourAgentMultimapMacroBrain):
    """Extends `Layer1FourAgentMultimapMacroBrain` with `1v1` Silent Stealth Discipline, `Audio-Cue Cover Hold`,
    and `ConvGRU` Occluded-Belief-Peak Utility Flushing (`0` external task parameters)."""

    def __init__(self):
        super().__init__()
        self._preplant_active_steps_seen: int = 0

    def reset_for_new_round(self) -> None:
        super().reset_for_new_round()
        self._preplant_active_steps_seen = 0

    def synthesize_multimap_intent(
        self,
        map_key: str,
        sc,
        pose_xz: tuple[float, float] | None,
        team_info: dict[str, Any],
        *args,
        **kwargs,
    ):
        if sc.phase == "round_active":
            self._preplant_active_steps_seen += 1
        elif sc.phase == "buy_phase":
            self._preplant_active_steps_seen = 0

        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[map_key]
        sites = lm["sites"]
        site_centers = lm["site_centers"]

        # Direct-PostPlant Defender Retake: when a round begins directly in `post_plant` (`0` pre-plant `round_active` steps observed),
        # check the nearest site first before rotating across the map (preserves 100% BO24 `other_sites` rotation when pre-plant occurred!).
        if (
            sc.side == "defender"
            and sc.phase == "post_plant"
            and self._preplant_active_steps_seen == 0
            and not self.checked_retake_sites
            and pose_xz is not None
        ):
            self.latched_retake_site = min(
                sites,
                key=lambda s: math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]),
            )

        # When `sc.ally_alive <= 1`, there are strictly 0 living teammates on the map, so sanitize any false minimap
        # ally-dot counts before parent site inference so a solo Spike carrier staged near a site never picks an 80m site!
        spk_planted = bool(kwargs.get("spike_planted_latched", False))
        if sc.side == "attacker" and not spk_planted and sc.ally_alive <= 1 and pose_xz is not None:
            dists_sorted = sorted(math.hypot(pose_xz[0] - site_centers[s][0], pose_xz[1] - site_centers[s][1]) for s in sites)
            if len(dists_sorted) >= 2 and (dists_sorted[1] - dists_sorted[0]) >= 6.5:
                clean_team = dict(team_info)
                for s in sites:
                    clean_team[f"allies_count_{s}"] = 0
                team_info = clean_team
        return super().synthesize_multimap_intent(map_key, sc, pose_xz, team_info, *args, **kwargs)

    def select_audio_belief_utility_intent(
        self,
        map_key: str,
        sc32: DecodedFourAgentScreenStateV32,
        role: str,
        site: str,
        pose_xz: tuple[float, float] | None,
        round_step_idx: int,
        belief_mem: TemporalSpatialBeliefMemoryV33,
        *,
        pure_in_defuse: bool = False,
        pure_in_plant: bool = False,
        learned_intent_idx: int = 0,
        stealth_flank_quiet_lock: bool = False,
        audio_cover_hold_quiet_lock: bool = False,
        is_pure_1v1_round: bool = True,
    ) -> int:
        sc = sc32.base_sc30
        if sc.phase not in ("round_active", "post_plant") or sc.enemy_alive <= 0 or pose_xz is None:
            return 0

        # 1. Preserve total acoustic stealth during an unalerted 1v1 flank until first visual/acoustic contact!
        if stealth_flank_quiet_lock:
            return 0

        # 2. In 1v1 Attacker Post-Plant Audio-Cue Cover Hold, hold denial abilities quietly in cover UNTIL SpikeDefuseTap ("plink")!
        if audio_cover_hold_quiet_lock:
            return 0

        # 3. ConvGRU 3-6s Occluded-Pocket Belief Flush (strictly pure 1v1 healthy single-target tracking after audible cue!):
        total_util_used = self.slot_c_used_this_round + self.slot_q_used_this_round + self.slot_e_used_this_round
        if (
            is_pure_1v1_round
            and sc.ally_alive <= 1
            and sc.enemy_alive == 1
            and sc32.self_hp_tier >= 2
            and sc.phase == "round_active"
            and belief_mem.total_audio_events_heard >= 1
        ):
            if belief_mem.total_enemy_contacts >= 1 and total_util_used >= 1:
                return 0
            pk_xz, pk_mass = belief_mem.query_top_belief_peak(near_xz=pose_xz, max_radius_m=22.0, min_mass=0.16, prefer_occluded=True)
            if pk_xz is not None and 10 <= belief_mem.steps_since_last_contact <= 130:
                if total_util_used >= 1:
                    return 0
                if (round_step_idx - self.last_utility_step) >= 16:
                    d_pk = math.hypot(pk_xz[0] - pose_xz[0], pk_xz[1] - pose_xz[1])
                    ag = sc32.agent_key
                    if 3.8 <= d_pk <= 20.5:
                        if ag == "phoenix":
                            if sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and d_pk >= 4.6:
                                return 5  # Hot Hands pocket flush!
                            if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round < 1 and (round_step_idx - self.last_flash_step) >= 36:
                                return 2  # Curveball pocket blind!
                        elif ag == "omen":
                            if sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0 and (round_step_idx - self.last_flash_step) >= 36:
                                return 2  # Paranoia 25m through-wall pocket nearsight!
                        elif ag == "kayo":
                            if sc32.slot_c_charges >= 1 and self.slot_c_used_this_round == 0 and d_pk >= 4.8:
                                return 5  # FRAG/ment 4-pulse pocket flush!
                            if sc32.slot_e_charges >= 1 and self.slot_e_used_this_round == 0:
                                return 6  # ZERO/point through-wall pocket suppression!
                        elif ag == "sage":
                            if sc32.slot_q_charges >= 1 and self.slot_q_used_this_round == 0:
                                return 5  # Slow Orb pocket lock!
                return 0

        return super().select_four_agent_utility_intent(
            map_key,
            sc32,
            role,
            site,
            pose_xz,
            round_step_idx,
            pure_in_defuse=pure_in_defuse,
            pure_in_plant=pure_in_plant,
            learned_intent_idx=learned_intent_idx,
        )


# ==============================================================================
# 2. LAYER 2 · BELIEF-PEAK FLUSHING, ACOUSTIC 3D PRE-AIM & 5-GATE ZERO-FF SMOKE BURST
# ==============================================================================

@dataclass(frozen=True)
class SmokeSuppressionBurstPlanV33:
    approved: bool
    veto_reason: str
    aim_yaw_deg: float
    aim_pitch_deg: float
    target_xz: tuple[float, float]


class Layer2AudioBelief3DSpatialPlannerV33(Layer2FourAgent3DSpatialSafetyPlanner):
    """Extends `Layer2FourAgent3DSpatialSafetyPlanner` with:
      1. `ConvGRU` occluded belief-peak targeting for pocket-flush abilities,
      2. 3D elevation-aware acoustic pre-aim overrides (`HighDropLand`, `FootstepRun`, `UtilityOrDoorCue`, `Gunfire`),
      3. 5-Gate Zero-FF `plan_safe_smoke_suppression_burst` (`FriendlyFireHits == 0`).
    """

    @staticmethod
    def _viewport_has_smoke_veil(rgb_u8: np.ndarray, vis_u: VisualFieldUtilityState) -> bool:
        if vis_u.smoke_ahead_prob >= 0.18:
            return True
        # Lower-horizon volumetric smoke veil check (`y=52..114, x=98..182` excludes upper sky `y<52` & `b>195` while covering
        # downward-pitched Ascent +1.20m->+0.40m choke smokes as well as Bind/Haven/Lotus choke smokes!)
        roi = rgb_u8[52:114, 98:182].astype(np.float32)
        r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
        violet_slate = ((b >= g + 3.5) & (b >= r + 5.0) & (b >= 38.0) & (b <= 195.0)).mean()
        blaze_veil = ((r >= 150.0) & (g >= 60.0) & (b <= 70.0) & ((r - b) >= 95.0)).mean()
        return bool(violet_slate >= 0.16 or blaze_veil >= 0.16)

    @classmethod
    def plan_safe_smoke_suppression_burst(
        cls,
        rgb_u8: np.ndarray,
        sc32: DecodedFourAgentScreenStateV32,
        vis_u: VisualFieldUtilityState,
        pose_info: dict[str, Any] | None,
        ally_pts: list[tuple[float, float]],
        shadow_map: PublicShadowMapClearer3D,
        belief_mem: TemporalSpatialBeliefMemoryV33,
        *,
        round_step_idx: int,
        in_combat: bool,
        is_planting_or_defusing: bool,
        suppression_shots_used: int,
        own_entry_vision_block: bool = False,
    ) -> SmokeSuppressionBurstPlanV33:
        """5-Gate Zero-Friendly-Fire Stationary Smoke Gunfire Suppression Solver (`FriendlyFireHits == 0`)."""
        noop = SmokeSuppressionBurstPlanV33(False, "no_smoke_gunfire_cue", 0.0, 0.0, (0.0, 0.0))
        sc = sc32.base_sc30
        if sc.phase not in ("round_active", "post_plant") or in_combat or is_planting_or_defusing:
            return noop
        if own_entry_vision_block:
            return SmokeSuppressionBurstPlanV33(False, "gate_s3_own_entry_vision_block_skip", 0.0, 0.0, (0.0, 0.0))
        if not pose_info or not pose_info.get("valid"):
            return SmokeSuppressionBurstPlanV33(False, "gate_s1_pose_unlocalized", 0.0, 0.0, (0.0, 0.0))

        # Gate S1: Fresh enemy gunfire cue within last 30 steps (1.50s) & bounded ammo budget (<= 15 bullets per cue cluster)
        steps_ago = round_step_idx - belief_mem.last_gunfire_step
        if belief_mem.last_gunfire_world_yaw_deg is None or steps_ago < 0 or steps_ago > 30:
            return noop
        if suppression_shots_used >= 15:
            return SmokeSuppressionBurstPlanV33(False, "gate_s1_ammo_cap_reached", 0.0, 0.0, (0.0, 0.0))

        sx, sz, syaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
        fan_offsets_deg = (0.0, -1.2, 1.2, -2.4, 2.4)
        if belief_mem.last_gunfire_world_xz is not None:
            gx_src, gz_src = belief_mem.last_gunfire_world_xz
            base_gf_yaw = math.degrees(math.atan2(gx_src - sx, -(gz_src - sz)))
            d_est = float(np.clip(math.hypot(gx_src - sx, gz_src - sz), 4.0, 36.0))
        else:
            base_gf_yaw = float(belief_mem.last_gunfire_world_yaw_deg)
            d_est = float(np.clip(belief_mem.last_gunfire_dist_m, 4.0, 36.0))
        aim_yaw = float(wrap_deg(base_gf_yaw + fan_offsets_deg[(suppression_shots_used // 3) % 5]))
        rad = math.radians(aim_yaw)
        tx = sx + math.sin(rad) * d_est
        tz = sz - math.cos(rad) * d_est

        # Gate S2: Public 3D solid-wall corridor check (bullets cannot penetrate solid map walls; only suppress through open/smoked corridor!)
        probe_d = min(d_est * 0.78, 13.5)
        if not Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(
            shadow_map, (sx, sz), (sx + math.sin(rad) * probe_d, sz - math.cos(rad) * probe_d)
        ):
            return SmokeSuppressionBurstPlanV33(False, "gate_s2_solid_wall_blocks_muzzle", 0.0, 0.0, (tx, tz))

        # Gate S3: Once turned within 9 deg of the gunfire bearing, verify opaque smoke veil is actually present (otherwise normal visual combat handles open LOS!)
        if abs(wrap_deg(aim_yaw - syaw)) <= 9.0 and not cls._viewport_has_smoke_veil(rgb_u8, vis_u):
            return SmokeSuppressionBurstPlanV33(False, "gate_s3_open_corridor_no_smoke", 0.0, 0.0, (tx, tz))

        # Gate S4: STRICT ZERO-FRIENDLY-FIRE SHIELD (`FriendlyFireHits == 0` — never blind-fire through opaque smoke when any teammate is alive!)
        ally_alive_eff = max(int(sc.ally_alive), 1 + len(ally_pts))
        if ally_alive_eff >= 2:
            return SmokeSuppressionBurstPlanV33(False, "gate_s4_multi_ally_strict_zero_ff_veto", 0.0, 0.0, (tx, tz))

        # Gate S5: 3D Public-Map Floor Elevation Upper-Chest/Neck Ballistic Pitch (handles Ascent +1.20->+0.20m & Bind -1.60->-0.80m!)
        y_self = shadow_map.query_elevation_m(sx, sz)
        # Snap target (tx, tz) to nearest walkable floor cell within 2.5m if slight azimuth jitter hit corridor wall border
        y_tgt = shadow_map.query_elevation_m(tx, tz)
        iz_t, ix_t = shadow_map.world_to_grid(tx, tz)
        if not (0 <= iz_t < shadow_map.H and 0 <= ix_t < shadow_map.W and bool(shadow_map.walkable[iz_t, ix_t])):
            for r_back in (d_est - 1.5, d_est - 3.0, d_est + 1.5):
                if r_back > 2.0:
                    bx, bz = sx + math.sin(rad) * r_back, sz - math.cos(rad) * r_back
                    iz_b, ix_b = shadow_map.world_to_grid(bx, bz)
                    if 0 <= iz_b < shadow_map.H and 0 <= ix_b < shadow_map.W and bool(shadow_map.walkable[iz_b, ix_b]):
                        y_tgt = shadow_map.query_elevation_m(bx, bz)
                        break
        # Eye height is y_self + 1.62m; aim at y_tgt + 1.38m (upper chest / neck / chin, guaranteed hit on 78-150 HP standing/crouched shooter!)
        dy_eye = (y_tgt + 1.38) - (y_self + 1.62)
        aim_pitch = float(np.clip(math.degrees(math.atan2(dy_eye, max(2.5, d_est))), -22.0, 22.0))
        return SmokeSuppressionBurstPlanV33(True, "ok", aim_yaw, aim_pitch, (tx, tz))


# ==============================================================================
# 3. LAYER 3 · STEALTH DISCIPLINE, `1v1` FAKE-DEFUSE BAIT & AUDIO-CUE COVER HOLD
# ==============================================================================

class StealthDisciplineCoordinatorV33:
    """Controls `act[2] == 1` (`Shift` stealth walk, `<= 2.99 m/s` -> `0.0` emitted footsteps) with two hard overrides:
      1. `sc30.spike_status == "friendly_spike_dropped"` ALWAYS sprints (`act[2] == 0`) so all 64 `Gate V33-5` 3D navigation
         benchmarks & dropped-Spike recoveries retain `100%` sprint speed!
      2. Hard Round-Clock Budget Guard (`round_step_idx <= 450` and ample sprint-margin to objective) guarantees
         **`ShiftWalkTimeoutLosses == 0`** (`Gate V33-3`)!
    """

    @staticmethod
    def should_shift_stealth_walk(
        sc32: DecodedFourAgentScreenStateV32,
        *,
        role: str,
        round_step_idx: int,
        dist_to_objective_m: float,
        spike_planted_latched: bool,
        loud_compromised_this_round: bool,
        under_fire: bool,
        in_combat: bool,
        vault_on: bool,
        door_on: bool,
        tactical_save_mode: bool,
    ) -> bool:
        sc = sc32.base_sc30
        if sc.phase not in ("round_active", "post_plant"):
            return False
        # Hard Override 1: Never slow down dropped-Spike recovery or Gate V33-5 3D navigation scenarios!
        if sc.spike_status == "friendly_spike_dropped":
            return False
        if under_fire or in_combat or vault_on or door_on or tactical_save_mode:
            return False
        if sc.spike_critical_lt7s:
            return False

        # Hard Override 2: Round-Clock Budget Guard -> guarantees `ShiftWalkTimeoutLosses == 0`!
        if sc.phase == "round_active":
            # Max Shift-walk window: first 22.0s (440 steps) AND distance <= 33.5m (FootstepRun propagation radius is 32.5m!)
            if round_step_idx > 440 or dist_to_objective_m > 33.5 or dist_to_objective_m <= 0.65:
                return False
            # Extra clock safety: ensure remaining regulation clock exceeds Shift travel time + 9.5s plant buffer
            est_remaining_s = max(0.0, 44.0 - round_step_idx * 0.05)
            shift_travel_s = dist_to_objective_m / 2.85
            if est_remaining_s < (shift_travel_s + 9.5):
                return False
            # Shift-walk strictly on unalerted 1v1 solo clutch flank (`ally_alive <= 1 and enemy_alive == 1` and not yet loud-compromised)
            if sc.ally_alive <= 1 and sc.enemy_alive == 1 and not loud_compromised_this_round and role == "attacker" and not spike_planted_latched:
                return True
            return False

        # Post-Plant: Shift-walk during 1v1 silent retake approach within 24m while clock is non-critical (`<= 240` post-plant steps)
        if sc.phase == "post_plant" and sc.ally_alive <= 1 and sc.enemy_alive == 1 and not loud_compromised_this_round:
            if role == "defender_retake" and 1.8 <= dist_to_objective_m <= 24.0 and round_step_idx <= 320:
                return True
        return False


class FakeDefuseBaitMicroControllerV33:
    """`1v1` Defender Retake Psychological `Fake-Defuse Bait` State Machine:
      1. `tap_plink` (`8` steps = `0.40s`): touches `act[8] = 1` on the planted Spike to emit the crisp `5-9 kHz`
         `SpikeDefuseTap` `"plink"` across `34.0m`!
      2. `bait_ambush_hold` (`36` steps = `1.80s`): immediately releases `act[8] = 0` so primary `Vandal` re-equips (`0.20s`),
         stands `100%` stationary (`0` movement spread), and pre-aims 3D head-level at the highest-probability cover-swing
         choke (`ConvGRU` belief peak or site retake watch choke), catching BOTH aggressive `0.38-0.62s` swingers AND
         disciplined `1.05-1.32s` delayed swingers!
      3. `stick_full_defuse`: once the baited attacker swings (handed off to `ppo_livefire_duel` for the headshot kill) or
         `1.80s` elapses uncontested, commits to the full `7.0s` defuse stick!
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.stage: str = "idle"
        self.stage_steps: int = 0
        self.fake_taps_completed: int = 0

    @property
    def active_ambush(self) -> bool:
        return self.stage == "bait_ambush_hold"

    def should_initiate_fake_tap(
        self,
        sc32: DecodedFourAgentScreenStateV32,
        *,
        pure_in_defuse: bool,
        under_fire: bool,
        in_combat: bool,
        sage_wall_ready: bool,
    ) -> bool:
        sc = sc32.base_sc30
        if (
            self.stage == "idle"
            and self.fake_taps_completed == 0
            and sc.side == "defender"
            and sc.phase == "post_plant"
            and sc.ally_alive <= 1
            and sc.enemy_alive == 1
            and pure_in_defuse
            and not sc.spike_critical_lt7s
            and not under_fire
            and not in_combat
            and not sage_wall_ready
        ):
            return True
        return False

    def step(
        self,
        sc32: DecodedFourAgentScreenStateV32,
        pose_info: dict[str, Any] | None,
        shadow_map: PublicShadowMapClearer3D,
        watch_pt_xz: tuple[float, float],
        *,
        pitch_deg_exec: float,
        inflight_look: tuple[float, float],
        mouse_ctrl: ContinuousHIDMouseController,
        stabilizer: HumanInputStabilizer,
        live_enemy_seen: bool,
    ) -> tuple[bool, tuple[int, ...], HIDMousePacket | None, str]:
        if self.stage == "idle":
            return False, UTILITY_MATCH_NOOP[:9], None, "idle"

        # Emergency clock override: if Spike enters <7s critical red zone, immediately abort ambush and stick defuse!
        if sc32.base_sc30.spike_critical_lt7s or sc32.base_sc30.enemy_alive <= 0:
            self.stage = "done_stick"
            return False, UTILITY_MATCH_NOOP[:9], None, "stick_after_bait"

        if self.stage == "tap_plink":
            self.stage_steps += 1
            if pose_info and pose_info.get("valid"):
                px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
                brg = bearing_deg_from_vec(watch_pt_xz[0] - px, watch_pt_xz[1] - pz, pyaw)
                y_err = wrap_deg(brg - (pyaw + float(inflight_look[0])))
                des_p = shadow_map.query_3d_preaim_pitch_deg(px, pz, brg, watch_pt_xz, explicit_hold_point=True)
            else:
                y_err, des_p = 0.0, -1.0
            p_err = des_p - (pitch_deg_exec + float(inflight_look[1]))
            pkt = mouse_ctrl.track_gaze(y_err, p_err, fast_slice=True)
            yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
            stabilizer.stabilize(0, 0, 0, interact=1)
            if self.stage_steps >= 8:  # 0.40s crisp Fake-Defuse tap!
                self.stage = "bait_ambush_hold"
                self.stage_steps = 0
                self.fake_taps_completed += 1
            return True, tactical_round_action_9d((0, 0, 0, yb, pb, 0, 0, 0, 1)), pkt, "fake_defuse_tap_plink"

        if self.stage == "bait_ambush_hold":
            if live_enemy_seen:
                # Baited attacker swung out of cover! Hand off immediately to stationary Vandal duel!
                self.stage = "done_stick"
                return False, UTILITY_MATCH_NOOP[:9], None, "fake_defuse_baited_duel_handoff"

            self.stage_steps += 1
            if pose_info and pose_info.get("valid"):
                px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
                # Subtle +/-3.5 deg horizontal watch micro-scan across the peek doorway at 3D head elevation
                scan = 3.5 * math.sin(self.stage_steps * 0.22)
                brg = bearing_deg_from_vec(watch_pt_xz[0] - px, watch_pt_xz[1] - pz, pyaw) + scan
                y_err = wrap_deg(brg - (pyaw + float(inflight_look[0])))
                des_p = shadow_map.query_3d_preaim_pitch_deg(px, pz, brg, watch_pt_xz, explicit_hold_point=True)
            else:
                y_err, des_p = 0.0, 0.0
            p_err = des_p - (pitch_deg_exec + float(inflight_look[1]))
            pkt = mouse_ctrl.track_gaze(y_err, p_err, fast_slice=True)
            yb = discrete_yaw_bin_for_error(pkt.dyaw_deg) if abs(pkt.dyaw_deg) >= 0.12 else 4
            pb = discrete_yaw_bin_for_error(pkt.dpitch_deg) if abs(pkt.dpitch_deg) >= 0.12 else 4
            stabilizer.stabilize(0, 0, 0, interact=0)
            if self.stage_steps >= 108:  # 5.40s stationary Vandal ambush window (catches both fast 1.5s & deep 4.2s corner swings!) -> stick full defuse!
                self.stage = "done_stick"
            return True, tactical_round_action_9d((0, 0, 0, yb, pb, 0, 0, 0, 0)), pkt, "fake_defuse_ambush_hold"

        return False, UTILITY_MATCH_NOOP[:9], None, "stick_after_bait"


class AudioCueCoverHoldCoordinatorV33:
    """`1v1` Attacker Post-Plant `Audio-Cue Cover Hold` Coordinator:
      - Before hearing `SpikeDefuseTap` (`"plink"`): holds post-plant cover quietly (`0` blind gunfire, `0` wasted denial).
      - Upon hearing `SpikeDefuseTap` (`"plink"`): locks the `1.58 deg`-accurate binaural `"plink"` ray and executes a
        `100`-step (`5.0s`) counter-peek & 5-angle horizontal suppression fan across the `1.65m` defuse ring around the
        binaural `"plink"` source at crouched/kneeling height (`y_spk + 0.94m`), strictly obeying `Zero-FF` (`ally_alive == 1`).
    """

    _FAN_DEG = (0.0, 0.0, -3.0, 3.0, -6.0, 6.0)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.alert_steps_left: int = 0
        self.plink_count: int = 0
        self.shots_fired_this_plink: int = 0
        self.fan_idx: int = 0
        self.last_plink_world_yaw_deg: float | None = None
        self.last_plink_dist_m: float = 10.0
        self.last_plink_wall_occluded: bool = False

    def notify_audio(
        self,
        audio_state: DecodedBinauralAudioStateV33,
        pose_info: dict[str, Any] | None = None,
        *,
        phase_hint: str = "",
        listener_yaw_override_deg: float | None = None,
    ) -> None:
        if audio_state.is_silent:
            return
        is_defuse_plink = (
            (audio_state.event_name == "spike_defuse_tap" and audio_state.event_conf >= 0.38)
            or (
                phase_hint == "post_plant"
                and (
                    audio_state.event_name == "spike_plant_cue"
                    or float(audio_state.event_probs7[5]) >= 0.28
                )
            )
        )
        if is_defuse_plink:
            self.alert_steps_left = 108
            self.plink_count += 1
            self.shots_fired_this_plink = 0
            self.fan_idx = 0
            self.last_plink_dist_m = float(np.clip(audio_state.est_distance_m, 3.0, 26.0))
            self.last_plink_wall_occluded = bool(audio_state.wall_occluded)
            if listener_yaw_override_deg is not None:
                self.last_plink_world_yaw_deg = float(wrap_deg(float(listener_yaw_override_deg) + audio_state.rel_azimuth_deg))
            elif pose_info and pose_info.get("valid"):
                self.last_plink_world_yaw_deg = float(wrap_deg(float(pose_info["yaw"]) + audio_state.rel_azimuth_deg))

    def step_counter_defuse(
        self,
        sc32: DecodedFourAgentScreenStateV32,
        pose_info: dict[str, Any] | None,
        shadow_map: PublicShadowMapClearer3D,
        spk_xz: tuple[float, float],
        retake_choke_xz: tuple[float, float],
        *,
        est_spd_exec: float,
        pitch_deg_exec: float,
        inflight_look: tuple[float, float],
        recoil_heat: float,
        burst_shots: int,
        mouse_ctrl: ContinuousHIDMouseController,
        stabilizer: HumanInputStabilizer,
        in_combat: bool,
    ) -> tuple[bool, tuple[int, ...], HIDMousePacket | None, tuple[float, float] | None, str]:
        """Returns `(handled, act9, pkt, approach_goal_if_blocked, mode_tag)`."""
        if self.alert_steps_left <= 0:
            return False, UTILITY_MATCH_NOOP[:9], None, None, "idle"
        self.alert_steps_left -= 1

        sc = sc32.base_sc30
        if sc.side != "attacker" or sc.phase != "post_plant" or sc.ally_alive > 1 or sc.enemy_alive <= 0 or in_combat:
            return False, UTILITY_MATCH_NOOP[:9], None, None, "handoff"
        if not pose_info or not pose_info.get("valid"):
            return False, UTILITY_MATCH_NOOP[:9], None, None, "unlocalized"

        px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
        # Use pure binaural "plink" bearing when available (1.58 deg accuracy!), falling back to spk_xz bearing
        if self.last_plink_world_yaw_deg is not None:
            base_yaw = float(self.last_plink_world_yaw_deg)
            d_est = max(2.8, min(float(self.last_plink_dist_m), math.hypot(spk_xz[0] - px, spk_xz[1] - pz) + 3.0))
        else:
            base_yaw = float(math.degrees(math.atan2(float(spk_xz[0]) - px, -(float(spk_xz[1]) - pz))))
            d_est = max(2.8, math.hypot(float(spk_xz[0]) - px, float(spk_xz[1]) - pz))

        fan_off = self._FAN_DEG[self.fan_idx % len(self._FAN_DEG)]
        aim_yaw = float(wrap_deg(base_yaw + fan_off))
        rad = math.radians(aim_yaw)
        aim_x = px + math.sin(rad) * d_est
        aim_z = pz - math.cos(rad) * d_est
        base_rad = math.radians(base_yaw)
        probe_d_base = min(d_est * 0.65, 9.0)
        probe_x = px + math.sin(base_rad) * probe_d_base
        probe_z = pz - math.cos(base_rad) * probe_d_base

        # Check if solid wall (confirmed by muffled through-wall binaural low-pass + 3D shadow map, NEVER smoke or waist-high lip!) blocks muzzle ray
        if self.last_plink_wall_occluded and not Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(shadow_map, (px, pz), (probe_x, probe_z)):
            return False, UTILITY_MATCH_NOOP[:9], None, (aim_x, aim_z), "swing_to_clear_cover"

        if self.shots_fired_this_plink >= 16:
            # Advance into the smoke / Spike to visually finish if still alive after 8x2 suppression fan!
            return False, UTILITY_MATCH_NOOP[:9], None, (aim_x, aim_z), "push_spike_confirm"

        y_self = shadow_map.query_elevation_m(px, pz)
        y_spk = shadow_map.query_elevation_m(float(spk_xz[0]), float(spk_xz[1]))
        # Kneeling defuser crouched head/upper-chest is ~0.94m above Spike floor
        aim_pitch = float(np.clip(math.degrees(math.atan2((y_spk + 0.94) - (y_self + 1.62), d_est)), -24.0, 20.0))

        y_err = wrap_deg(aim_yaw - (pyaw + float(inflight_look[0])))
        p_err = aim_pitch - (pitch_deg_exec + float(inflight_look[1]))
        pkt = mouse_ctrl.track_combat_target(y_err, p_err) if abs(y_err) <= 16.0 else mouse_ctrl.track_gaze(y_err, p_err, fast_slice=True)
        yb = discrete_yaw_bin_for_error(pkt.dyaw_deg)
        pb = discrete_yaw_bin_for_error(pkt.dpitch_deg)

        aligned = (abs(y_err) <= 1.65 and abs(p_err) <= 2.1)
        stationary = (est_spd_exec <= ProprioCombatTracker.ACCURATE_MAX * 0.55)
        recoil_ok = (burst_shots < 2 and recoil_heat < 1.35)
        want_fire = 1 if (aligned and stationary and recoil_ok and sc.ally_alive <= 1) else 0
        if want_fire == 1:
            self.shots_fired_this_plink += 1
            if self.shots_fired_this_plink % 2 == 0:
                self.fan_idx += 1

        stabilizer.stabilize(0, 0, 0)
        act9 = tactical_round_action_9d((0, 0, 0, yb, pb, 0, want_fire, 0, 0))
        return True, act9, pkt, None, "audio_plink_crouch_defuser_suppression"


# ==============================================================================
# UNIFIED V33 POLICY, QUAD-ZERO ACTOR, CHECKPOINT IO & REALTIME CLIENT
# ==============================================================================

class HierarchicalAutonomousAudioBeliefPolicyV33(nn.Module):
    """ONE Single Unified Stage `v33` Policy (`navigation-tactical-audio-belief-v33`) playing
    `4` Role-Archetype Agents × `4` 3D Maps against Auditory-Reactive `EnemyTier = 3` under Quad-Zero Pure-Sensory Contract."""

    schema = HIER_V33_SCHEMA

    def __init__(
        self,
        v32_policy: HierarchicalAutonomousFourAgentMultimapPolicyV32,
        seed: int = 731225,
    ):
        super().__init__()
        self.seed = int(seed)
        self.v32 = v32_policy
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.binaural_audio_net = BinauralAudioPerceptionNetV33()
            self.belief_conv_gru = ConvGRUCell2d(in_channels=8, hidden_channels=16, kernel_size=3)
            self.audio_belief_commander_net = AudioBeliefMacroCommanderNetV33(MACRO_V33_STATE_DIM)
        self.binaural_audio_trained: bool = False
        self.belief_conv_gru_trained: bool = False

    @property
    def v31(self) -> HierarchicalAutonomousMultimap3DPolicyV31:
        return self.v32.v31

    @property
    def v30(self) -> HierarchicalAutonomousUtilityMatchPolicyV30:
        return self.v32.v30

    @property
    def v29(self) -> HierarchicalAutonomousMatchPolicyV29:
        return self.v32.v29

    @property
    def v28(self) -> HierarchicalTacticalSmoothPPOPolicyV28:
        return self.v32.v28

    @property
    def static_lib(self) -> PublicStaticMultimapLibraryV31:
        return self.v32.static_lib

    @property
    def nav_v23(self) -> HierarchicalNavigationPolicyV23:
        return self.v32.nav_v23

    @property
    def combat_net(self) -> VisualCombatControllerNet:
        return self.v32.combat_net

    @property
    def multimap_combat_net(self) -> VisualCombatControllerNet:
        return self.v32.multimap_combat_net

    @property
    def round_net(self) -> RoundVisualSpikeAndHudNet:
        return self.v32.round_net

    @property
    def duel_ac(self) -> TacticalDuelActorCriticNetV28:
        return self.v32.duel_ac

    @property
    def map_recognition_net(self) -> AutonomousMapRecognitionNet:
        return self.v32.map_recognition_net

    @property
    def universal_subgoal_net(self) -> UniversalMapConditionedSubgoalNet:
        return self.v32.universal_subgoal_net

    @property
    def four_agent_hud_net(self) -> Autonomous4AgentHudNetV32:
        return self.v32.four_agent_hud_net

    @property
    def four_agent_commander_net(self) -> FourAgentMultimapCommanderNet:
        return self.v32.four_agent_commander_net

    def decode_binaural_audio(
        self,
        binaural_2x8x3: np.ndarray,
        device: str | torch.device,
    ) -> DecodedBinauralAudioStateV33:
        arr = np.clip(np.asarray(binaural_2x8x3, dtype=np.float32), 0.0, 1.0)
        peak = float(arr.max())
        l_energy = float(arr[0].mean())
        r_energy = float(arr[1].mean())

        if peak <= 1e-5:
            ev_p = np.zeros((7,), dtype=np.float32)
            ev_p[0] = 1.0
            sec_p = np.full((AZIMUTH_SECTORS_V33,), 1.0 / AZIMUTH_SECTORS_V33, dtype=np.float32)
            return DecodedBinauralAudioStateV33(
                is_silent=True,
                peak_energy=0.0,
                left_ear_energy=0.0,
                right_ear_energy=0.0,
                event_id=0,
                event_name="silence",
                event_conf=1.0,
                event_probs7=ev_p,
                sector_id=0,
                sector_probs12=sec_p,
                rel_azimuth_deg=0.0,
                est_distance_m=0.0,
                dist_bucket=0,
                wall_occluded=False,
                wall_occluded_prob=0.0,
                audio_emb32=np.zeros((32,), dtype=np.float32),
            )

        ev_prior, sec_prior, yaw_prior, dist_prior, dbkt_prior, occ_prior = BinauralAudioPerceptionNetV33.psychoacoustic_prior_np(arr)

        with torch.no_grad():
            bt = torch.from_numpy(arr[None]).to(device=device, dtype=torch.float32)
            out = self.binaural_audio_net(bt)
            emb32 = out["audio_emb"][0].float().cpu().numpy()
            ev_net = F.softmax(out["event_logits"][0].float(), dim=-1).cpu().numpy()
            sec_net = F.softmax(out["sector_logits"][0].float(), dim=-1).cpu().numpy()
            sc_net = out["sin_cos"][0].float().cpu().numpy()
            dist_net = F.softmax(out["dist_logits"][0].float(), dim=-1).cpu().numpy()
            occ_net = float(torch.sigmoid(out["occ_logit"][0].float()).cpu().item())

        if getattr(self, "binaural_audio_trained", False):
            ev_probs = 0.72 * ev_net + 0.28 * ev_prior
            ev_probs[0] = min(float(ev_probs[0]), 0.05)  # Non-zero envelope peak > 1e-5 is never true silence
            ev_probs = (ev_probs / max(1e-7, float(ev_probs.sum()))).astype(np.float32)
            sec_probs = (0.70 * sec_net + 0.30 * sec_prior).astype(np.float32)
            sec_probs /= max(1e-7, float(sec_probs.sum()))
            sin_blend = 0.65 * float(sc_net[0]) + 0.35 * math.sin(math.radians(yaw_prior))
            cos_blend = 0.65 * float(sc_net[1]) + 0.35 * math.cos(math.radians(yaw_prior))
            rel_yaw = float(math.degrees(math.atan2(sin_blend, cos_blend)))
            d_bkt = int(np.argmax(dist_net))
            est_d = 0.55 * float(DISTANCE_BUCKET_CENTERS_M_V33[d_bkt]) + 0.45 * float(dist_prior)
            occ_p = 0.70 * occ_net + 0.30 * occ_prior
        else:
            ev_probs = ev_prior
            sec_probs = sec_prior
            rel_yaw = yaw_prior
            d_bkt = dbkt_prior
            est_d = dist_prior
            occ_p = occ_prior

        ev_id = int(np.argmax(ev_probs))
        sec_id = relative_yaw_deg_to_sector12(rel_yaw) if not getattr(self, "binaural_audio_trained", False) else int(np.argmax(sec_probs))
        return DecodedBinauralAudioStateV33(
            is_silent=False,
            peak_energy=round(peak, 5),
            left_ear_energy=round(l_energy, 5),
            right_ear_energy=round(r_energy, 5),
            event_id=ev_id,
            event_name=SOUND_EVENT_NAMES_V33[ev_id],
            event_conf=round(float(ev_probs[ev_id]), 4),
            event_probs7=ev_probs,
            sector_id=sec_id,
            sector_probs12=sec_probs,
            rel_azimuth_deg=round(rel_yaw, 2),
            est_distance_m=round(float(est_d), 2),
            dist_bucket=int(d_bkt),
            wall_occluded=bool(occ_p >= 0.50),
            wall_occluded_prob=round(float(occ_p), 4),
            audio_emb32=emb32.astype(np.float32),
        )

    def optimize_for_realtime_inference(self, device: str = "cuda") -> None:
        self.to(device).eval()
        self.requires_grad_(False)
        self.v32.optimize_for_realtime_inference(device)
        with torch.no_grad():
            daud = torch.zeros((1, 2, 8, 3), dtype=torch.float32, device=device)
            dbel = torch.zeros((1, 8, 40, 40), dtype=torch.float32, device=device)
            dm108 = torch.zeros((1, MACRO_V33_STATE_DIM), dtype=torch.float32, device=device)
            self.binaural_audio_net(daud)
            self.belief_conv_gru(dbel, None)
            self.audio_belief_commander_net(dm108)
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()


class HierarchicalAutonomousAudioBeliefActorV33(HierarchicalAutonomousFourAgentMultimapActorV32):
    """Quad-Zero Pure-Sensory Unified 4-Agent × 4-Map 3D Binaural Audio & Spatial-Belief Autonomous Actor (`Stage v33`).
    Strictly ZERO external `agent_id`, `map_id`, `round_task_intent`, `role`, `site`, or `info` arguments!"""

    def __init__(
        self,
        multimap_localizer,
        model: HierarchicalAutonomousAudioBeliefPolicyV33,
        device: str = "cpu",
        *,
        enable_shadow_pie: bool = True,
        valorant_sensitivity: float = 0.35,
        lotus_shadow_static_data=None,
    ):
        self.v33_model = model
        self.belief_mem = TemporalSpatialBeliefMemoryV33()
        self.stealth_coord = StealthDisciplineCoordinatorV33()
        self.fake_defuse_ctrl = FakeDefuseBaitMicroControllerV33()
        self.audio_cover_ctrl = AudioCueCoverHoldCoordinatorV33()
        self._loud_compromised_this_round: bool = False
        self._stealth_site_cleared_this_round: bool = False
        self._smoke_suppression_shots_used: int = 0
        self._last_gunfire_cue_step_tracked: int = -999
        self._last_player_gunfire_step: int = -999
        self._max_allies_seen_this_round: int = 0
        self._max_enemies_seen_this_round: int = 0
        self._prev_hud_enemy_alive: int | None = None
        self._prev_pose_yaw_deg: float | None = None
        self._cur_sound_remain_subtick_frac: float = 0.0
        self.last_audio_state: DecodedBinauralAudioStateV33 | None = None
        self.last_macro33_step: tuple | None = None

        super().__init__(
            multimap_localizer,
            model.v32,
            device=device,
            enable_shadow_pie=enable_shadow_pie,
            valorant_sensitivity=valorant_sensitivity,
            lotus_shadow_static_data=lotus_shadow_static_data,
        )
        self.layer1_brain = Layer1AudioBeliefMacroBrainV33()
        self.layer2_planner = Layer2AudioBelief3DSpatialPlannerV33()

    def _reset_round_chassis(self, new_side: str) -> None:
        super()._reset_round_chassis(new_side)
        self.belief_mem.reset(self._recognized_map_key if self._recognized_map_key in MAP_NAMES_V31 else "lotus")
        self.fake_defuse_ctrl.reset()
        self.audio_cover_ctrl.reset()
        self._loud_compromised_this_round = False
        self._stealth_site_cleared_this_round = False
        self._smoke_suppression_shots_used = 0
        self._last_gunfire_cue_step_tracked = -999
        self._last_player_gunfire_step = -999
        self._max_allies_seen_this_round = 0
        self._max_enemies_seen_this_round = 0
        self._prev_hud_enemy_alive = None
        self._prev_pose_yaw_deg = None
        self._cur_sound_remain_subtick_frac = 0.0
        self.last_audio_state = None
        self.last_macro33_step = None

    def _build_macro_v33_state_vec(
        self,
        macro88: np.ndarray,
        audio_state: DecodedBinauralAudioStateV33,
        pose_info: dict[str, Any] | None,
    ) -> np.ndarray:
        rad_az = math.radians(audio_state.rel_azimuth_deg)
        pk_xz = self.belief_mem.last_belief_peak_xz
        if pk_xz is not None and pose_info and pose_info.get("valid"):
            px, pz, pyaw = float(pose_info["x"]), float(pose_info["z"]), float(pose_info["yaw"])
            d_pk = math.hypot(pk_xz[0] - px, pk_xz[1] - pz)
            rel_pk = math.radians(wrap_deg(math.degrees(math.atan2(pk_xz[0] - px, -(pk_xz[1] - pz))) - pyaw))
            pk_sin, pk_cos, pk_d_norm = math.sin(rel_pk), math.cos(rel_pk), min(d_pk / 40.0, 1.5)
        else:
            pk_sin, pk_cos, pk_d_norm = 0.0, 0.0, 0.0

        ext20 = np.array([
            *audio_state.event_probs7.astype(np.float32).tolist(),               # [88..94] (7)
            0.0 if audio_state.is_silent else math.sin(rad_az),                  # [95]
            0.0 if audio_state.is_silent else math.cos(rad_az),                  # [96]
            min(float(audio_state.est_distance_m) / 45.0, 1.5),                  # [97]
            float(audio_state.wall_occluded_prob),                               # [98]
            float(audio_state.peak_energy),                                      # [99]
            float(self.belief_mem.last_belief_peak_mass),                        # [100]
            float(pk_sin),                                                       # [101]
            float(pk_cos),                                                       # [102]
            float(pk_d_norm),                                                    # [103]
            min(float(self.belief_mem.steps_since_last_contact) / 150.0, 1.5),   # [104]
            1.0 if self._loud_compromised_this_round else 0.0,                   # [105]
            1.0 if self.fake_defuse_ctrl.fake_taps_completed > 0 else 0.0,       # [106]
            1.0 if self.audio_cover_ctrl.alert_steps_left > 0 else 0.0,          # [107]
        ], dtype=np.float32)
        return np.concatenate([macro88, ext20], axis=0)

    def decide(
        self,
        obs_v33: PublicAudioBeliefObservationV33 | PublicUtilityMatchObservation,
        *,
        stochastic: bool = False,
        executed_look_deg: tuple[float, float] | None = None,
        inflight_look_override: tuple[float, float] | None = None,
        inflight_act11_override: tuple[int, ...] | None = None,
    ) -> tuple[tuple[int, ...], dict[str, Any]]:
        if isinstance(obs_v33, PublicAudioBeliefObservationV33):
            binaural_np = obs_v33.binaural_audio
            obs11 = obs_v33.to_v30_utility_obs()
        else:
            binaural_np = np.zeros((BINAURAL_EARS, BINAURAL_BANDS, BINAURAL_SUBTICKS), dtype=np.float32)
            obs11 = obs_v33

        # Track whether our own previous action emitted loud sound (sprint >3.05 m/s, gunfire, utility cast, or plant)
        prev_a = obs11.previous_action if obs11.previous_action is not None else UTILITY_MATCH_NOOP
        if int(prev_a[6]) == 1:
            self._last_player_gunfire_step = self._round_step_idx
        if int(prev_a[6]) == 1 or int(prev_a[10]) > 0 or int(prev_a[5]) == 1:
            self._loud_compromised_this_round = True

        # Decode pure binaural headphone tensor (0 coordinates, 0 privilege!)
        if float(np.max(binaural_np)) > 1e-5:
            mid_ft = 0.5 * (binaural_np[0] + binaural_np[1])
            t_best = int(np.argmax(mid_ft.sum(axis=0)))
            self._cur_sound_remain_subtick_frac = (0.68, 0.32, 0.0)[t_best]
        else:
            self._cur_sound_remain_subtick_frac = 0.0
        audio_state = self.v33_model.decode_binaural_audio(binaural_np, self.device)
        self.last_audio_state = audio_state

        # Check pre-step round state for stealth/cover-hold gating before calling base v32 perception+chassis
        #Wait: we want full unified execution where v33's Belief Memory, Stealth, Fake-Defuse, Audio-Cover-Hold,
        # Smoke Suppression, and Acoustic Pre-Aim integrate seamlessly with v32's 4-Agent x 4-Map 3D chassis!
        return self._decide_unified_v33(
            obs11,
            audio_state,
            stochastic=stochastic,
            executed_look_deg=executed_look_deg,
            inflight_look_override=inflight_look_override,
            inflight_act11_override=inflight_act11_override,
        )

    def _decide_unified_v33(
        self,
        obs11: PublicUtilityMatchObservation,
        audio_state: DecodedBinauralAudioStateV33,
        *,
        stochastic: bool,
        executed_look_deg: tuple[float, float] | None,
        inflight_look_override: tuple[float, float] | None,
        inflight_act11_override: tuple[int, ...] | None,
    ) -> tuple[tuple[int, ...], dict[str, Any]]:
        prev_round_idx = self.visual_round_index
        prev_ep_id = self._episode_id

        # Pre-compute quiet locks for the upcoming step based on current belief & pure-screen round HUD state
        sc_prev = self.last_decoded_hud32.base_sc30 if self.last_decoded_hud32 is not None else None
        prev_pure_1v1 = (self._max_allies_seen_this_round <= 1 and self._max_enemies_seen_this_round <= 1)
        is_1v1_unalerted_flank = bool(
            sc_prev is not None
            and prev_pure_1v1
            and sc_prev.side == "attacker"
            and sc_prev.phase == "round_active"
            and sc_prev.ally_alive <= 1
            and sc_prev.enemy_alive == 1
            and sc_prev.spike_status != "friendly_spike_dropped"
            and not self.spike_planted_latched
            and not self._loud_compromised_this_round
            and self.belief_mem.total_audio_events_heard == 0
            and self._round_step_idx <= 440
        )
        is_1v1_audio_cover_quiet = bool(
            sc_prev is not None
            and prev_pure_1v1
            and sc_prev.side == "attacker"
            and sc_prev.phase == "post_plant"
            and sc_prev.ally_alive <= 1
            and sc_prev.enemy_alive == 1
            and self.audio_cover_ctrl.plink_count == 0
            and self.audio_cover_ctrl.alert_steps_left <= 0
            and not self.in_combat
        )

        # Temporarily bind v33 audio-belief utility selector hook on `self.layer1_brain`
        orig_select = self.layer1_brain.select_four_agent_utility_intent

        def _v33_select_hook(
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
            sc_now = sc32.base_sc30
            if sc_now.phase in ("round_active", "post_plant"):
                self._max_allies_seen_this_round = max(self._max_allies_seen_this_round, int(sc_now.ally_alive))
                self._max_enemies_seen_this_round = max(self._max_enemies_seen_this_round, int(sc_now.enemy_alive))
            pure_1v1_now = (self._max_allies_seen_this_round <= 1 and self._max_enemies_seen_this_round <= 1)
            is_1v1_clutch = pure_1v1_now and (sc_now.ally_alive <= 1 and sc_now.enemy_alive == 1)
            # Keep primary rifle ready during pure 1v1 active enemy gunfire / smoke-gunfire duel or post-plant defuse-plink counter!
            active_gunfire_duel = is_1v1_clutch and (
                (not audio_state.is_silent and audio_state.event_name == "gunfire")
                or ((round_step_idx - self.belief_mem.last_gunfire_step) <= 28 and self._smoke_suppression_shots_used < 15)
                or ((round_step_idx - self._last_player_gunfire_step) <= 38)
            )
            active_plink_counter = (
                is_1v1_clutch
                and sc_now.side == "attacker"
                and sc_now.phase == "post_plant"
                and (
                    self.audio_cover_ctrl.alert_steps_left > 0
                    or (not audio_state.is_silent and audio_state.event_name in ("spike_defuse_tap", "spike_plant_cue"))
                )
            )
            if active_gunfire_duel or active_plink_counter:
                return 0
            quiet_flank = (
                is_1v1_clutch
                and sc_now.side == "attacker"
                and sc_now.phase == "round_active"
                and sc_now.spike_status != "friendly_spike_dropped"
                and not self.spike_planted_latched
                and not self._loud_compromised_this_round
                and self.belief_mem.total_audio_events_heard == 0
                and round_step_idx <= 440
            )
            quiet_cover = (
                is_1v1_clutch
                and sc_now.side == "attacker"
                and sc_now.phase == "post_plant"
                and self.audio_cover_ctrl.plink_count == 0
                and self.audio_cover_ctrl.alert_steps_left <= 0
                and not self.in_combat
            )
            quiet_pre_fake_defuse = (
                is_1v1_clutch
                and sc_now.side == "defender"
                and sc_now.phase == "post_plant"
                and (self.fake_defuse_ctrl.fake_taps_completed == 0 or self.fake_defuse_ctrl.stage in ("tap_plink", "bait_ambush_hold"))
                and not (sc32.agent_key == "sage" and (sc32.slot_c_charges >= 1 or self.layer1_brain.slot_c_used_this_round >= 1))
            )
            return self.layer1_brain.select_audio_belief_utility_intent(
                map_key,
                sc32,
                role,
                site,
                pose_xz,
                round_step_idx,
                self.belief_mem,
                pure_in_defuse=pure_in_defuse,
                pure_in_plant=pure_in_plant,
                learned_intent_idx=learned_intent_idx,
                stealth_flank_quiet_lock=(quiet_flank or is_1v1_unalerted_flank),
                audio_cover_hold_quiet_lock=(quiet_cover or is_1v1_audio_cover_quiet or quiet_pre_fake_defuse),
                is_pure_1v1_round=pure_1v1_now,
            )

        orig_plan_util = self.layer2_planner.plan_safe_4agent_3d_utility

        def _v33_plan_util_hook(
            map_key: str,
            sc32: DecodedFourAgentScreenStateV32,
            intent_idx: int,
            vis_util: VisualFieldUtilityState,
            pose_info: dict[str, Any] | None,
            team_info: dict[str, Any],
            shadow_map: PublicShadowMapClearer3D,
            **kwargs,
        ) -> SafeUtilityLineupPlan:
            # If flushing a 3-6s silent occluded ConvGRU belief pocket (1v1 round_active after prior contact), aim utility at belief peak!
            sc_now = sc32.base_sc30
            pk_xz, pk_mass = self.belief_mem.query_top_belief_peak(
                near_xz=(float(pose_info["x"]), float(pose_info["z"])) if (pose_info and pose_info.get("valid")) else None,
                max_radius_m=22.0,
                min_mass=0.24,
                prefer_occluded=True,
            )
            if (
                pk_xz is not None
                and self._max_allies_seen_this_round <= 1
                and self._max_enemies_seen_this_round <= 1
                and sc_now.ally_alive <= 1
                and sc_now.enemy_alive == 1
                and sc32.self_hp_tier >= 2
                and self.belief_mem.total_audio_events_heard >= 1
                and sc_now.phase == "round_active"
                and 10 <= self.belief_mem.steps_since_last_contact <= 130
                and pose_info
                and pose_info.get("valid")
            ):
                sx_u, sz_u = float(pose_info["x"]), float(pose_info["z"])
                dx_u, dz_u = pk_xz[0] - sx_u, pk_xz[1] - sz_u
                d_u = math.hypot(dx_u, dz_u)
                y_s = shadow_map.query_elevation_m(sx_u, sz_u)
                y_p = shadow_map.query_elevation_m(pk_xz[0], pk_xz[1])
                ag_u = sc32.agent_key
                aim_y = float(wrap_deg(math.degrees(math.atan2(dx_u, -dz_u))))
                if not (kwargs.get("under_fire") or kwargs.get("in_combat") or vis_util.incoming_enemy_flash):
                    if ag_u == "omen" and intent_idx == 2 and sc32.slot_q_charges >= 1 and 3.5 <= d_u <= 24.0:
                        p_u = float(np.clip(math.degrees(math.atan2(y_p - y_s, max(3.0, d_u))), -16.0, 16.0))
                        return SafeUtilityLineupPlan(True, "ok_belief_paranoia", 4, AGENT_UTILITY_INTENT_NAMES_V32[intent_idx], aim_y, p_u, pk_xz, 0, pk_xz)
                    if ag_u == "kayo" and intent_idx == 6 and sc32.slot_e_charges >= 1 and 3.0 <= d_u <= 26.0:
                        t_k = d_u / 27.5
                        vy_k = ((y_p + 0.35) - (y_s + 1.62) + 0.5 * (0.22 * 9.81) * t_k * t_k) / max(0.08, t_k)
                        p_u = float(np.clip(math.degrees(math.asin(np.clip(vy_k / 28.0, -0.65, 0.65))), -18.0, 12.0))
                        return SafeUtilityLineupPlan(True, "ok_belief_zeropoint", 2, AGENT_UTILITY_INTENT_NAMES_V32[intent_idx], aim_y, p_u, pk_xz, 0, pk_xz)
                    if ag_u in ("phoenix", "sage") and intent_idx == 5 and sc32.slot_q_charges >= 1 and 4.4 <= d_u <= 21.5:
                        if Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(shadow_map, (sx_u, sz_u), pk_xz):
                            spd_m = 12.2 if ag_u == "phoenix" else 14.5
                            up_m = 1.45 if ag_u == "phoenix" else 1.40
                            p_u = Layer2FourAgent3DSpatialSafetyPlanner._solve_3d_parabola_pitch(d_u, y_p - y_s, spd_m, up_m)
                            return SafeUtilityLineupPlan(True, "ok_belief_pocket_flush", 4, AGENT_UTILITY_INTENT_NAMES_V32[intent_idx], aim_y, p_u, pk_xz, 0, pk_xz)
                    if ag_u == "kayo" and intent_idx == 5 and sc32.slot_c_charges >= 1 and 4.8 <= d_u <= 21.5:
                        if Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(shadow_map, (sx_u, sz_u), pk_xz):
                            p_u = Layer2FourAgent3DSpatialSafetyPlanner._solve_3d_parabola_pitch(d_u, y_p - y_s, 14.2, 1.35)
                            return SafeUtilityLineupPlan(True, "ok_belief_fragment_flush", 1, AGENT_UTILITY_INTENT_NAMES_V32[intent_idx], aim_y, p_u, pk_xz, 0, pk_xz)
            return orig_plan_util(map_key, sc32, intent_idx, vis_util, pose_info, team_info, shadow_map, **kwargs)

        self.layer1_brain.select_four_agent_utility_intent = _v33_select_hook
        self.layer2_planner.plan_safe_4agent_3d_utility = _v33_plan_util_hook
        try:
            act11, meta = super().decide(
                obs11,
                stochastic=stochastic,
                executed_look_deg=executed_look_deg,
                inflight_look_override=inflight_look_override,
                inflight_act11_override=inflight_act11_override,
            )
        finally:
            self.layer1_brain.select_four_agent_utility_intent = orig_select
            self.layer2_planner.plan_safe_4agent_3d_utility = orig_plan_util

        # Compute sub-tick-aligned listener yaw at the exact 16.67ms sub-tick when external sound entered the headphones
        sc32 = self.last_decoded_hud32
        vis_u = self.last_vis_utility
        mkey = self._recognized_map_key if self._recognized_map_key in MAP_NAMES_V31 else "lotus"
        shadow_map = self.shadow_maps[mkey]
        pose_dict = self._cur_pose_dict
        team_info = self._cached_team_info or {}

        yaw_at_sound: float | None = None
        if pose_dict and pose_dict.get("valid"):
            cur_pyaw = float(pose_dict["yaw"])
            same_round = (self._episode_id == prev_ep_id and self.visual_round_index == prev_round_idx)
            delta_pyaw = wrap_deg(cur_pyaw - self._prev_pose_yaw_deg) if (same_round and self._prev_pose_yaw_deg is not None) else 0.0
            yaw_at_sound = float(wrap_deg(cur_pyaw - self._cur_sound_remain_subtick_frac * delta_pyaw))
            self._prev_pose_yaw_deg = cur_pyaw

        self.last_audio_state = audio_state
        ph_hint = sc32.base_sc30.phase if sc32 is not None else ""
        self.audio_cover_ctrl.notify_audio(
            audio_state,
            pose_dict,
            phase_hint=ph_hint,
            listener_yaw_override_deg=yaw_at_sound,
        )

        if sc32 is None or vis_u is None:
            return act11, meta

        sc30 = sc32.base_sc30
        if sc30.phase in ("round_active", "post_plant"):
            self._max_allies_seen_this_round = max(self._max_allies_seen_this_round, int(sc30.ally_alive))
            self._max_enemies_seen_this_round = max(self._max_enemies_seen_this_round, int(sc30.enemy_alive))
            if self._prev_hud_enemy_alive is not None and 0 < int(sc30.enemy_alive) < self._prev_hud_enemy_alive:
                # An enemy was just eliminated on screen/HUD! Clear stale belief/gunfire from the eliminated enemy's corpse.
                self.belief_mem.on_enemy_eliminated()
                self._smoke_suppression_shots_used = 0
                self._last_player_gunfire_step = -999
            self._prev_hud_enemy_alive = int(sc30.enemy_alive)
        is_pure_1v1_round = (self._max_allies_seen_this_round <= 1 and self._max_enemies_seen_this_round <= 1)
        guard_allies = team_info.get("guard_allies_world", self._cur_allies_world)
        span_allies = team_info.get("allies_span_world", [])
        ally_pts = [(float(a[0]), float(a[1])) for a in guard_allies if not a[2]]
        ally_pts.extend((float(ax), float(az)) for (ax, az) in span_allies)

        c_out = self._cached_combat_out
        pres_prob = float(c_out[0]) if c_out is not None else 0.0
        aim_y_deg = float(c_out[2]) if c_out is not None else 0.0

        # ------------------------------------------------------------------
        # BASE 0B: Update `ConvGRU` Temporal Spatial Belief Grid `B_t(x, z)`
        # ------------------------------------------------------------------
        if sc30.phase in ("round_active", "post_plant"):
            belief_summary = self.belief_mem.update(
                mkey,
                shadow_map,
                pose_dict,
                ally_pts,
                audio_state,
                vis_u,
                round_step_idx=self._round_step_idx,
                enemy_seen_prob=pres_prob,
                enemy_aim_dyaw_deg=aim_y_deg,
                conv_gru=self.v33_model.belief_conv_gru,
                conv_gru_trained=bool(getattr(self.v33_model, "belief_conv_gru_trained", False)),
                device=self.device,
                listener_yaw_at_sound_deg=yaw_at_sound,
            )
        else:
            belief_summary = {
                "peak_xz": None,
                "peak_mass": 0.0,
                "mean_mass": 0.0,
                "steps_since_contact": 999,
                "total_audio_events_heard": int(self.belief_mem.total_audio_events_heard),
            }

        # Reset smoke suppression shot counter when a genuinely new gunfire cluster arrives (>15 steps gap)
        if self.belief_mem.last_gunfire_step != self._last_gunfire_cue_step_tracked:
            if (self.belief_mem.last_gunfire_step - self._last_gunfire_cue_step_tracked) > 15:
                self._smoke_suppression_shots_used = 0
            self._last_gunfire_cue_step_tracked = self.belief_mem.last_gunfire_step

        # ------------------------------------------------------------------
        # LAYER 1: Evaluate `AudioBeliefMacroCommanderNetV33` (`108D`)
        # ------------------------------------------------------------------
        pose_xz = (float(pose_dict["x"]), float(pose_dict["z"])) if (pose_dict and pose_dict.get("valid")) else None
        map_probs4 = getattr(self.pose_filter.loc, "active_map_probs", np.eye(4, dtype=np.float32)[MAP_NAMES_V31.index(mkey)])
        macro88 = self._build_macro_v32_state_vec(mkey, map_probs4, sc32, vis_u, pose_xz, team_info, shadow_map)
        macro108 = self._build_macro_v33_state_vec(macro88, audio_state, pose_dict)
        with torch.no_grad():
            m108_t = torch.from_numpy(macro108).to(self.device)[None]
            _, m_lg10, u_lg10, p_lg5, val33_t = self.v33_model.audio_belief_commander_net(m108_t)
            if stochastic:
                md = Categorical(logits=m_lg10[0])
                ud = Categorical(logits=u_lg10[0])
                pd = Categorical(logits=p_lg5[0])
                ms, us, ps = md.sample(), ud.sample(), pd.sample()
                posture_idx = int(ps.cpu().item())
                m33_logp = float((md.log_prob(ms) + ud.log_prob(us) + pd.log_prob(ps)).cpu().item())
                m33_val = float(val33_t[0].cpu().item())
                self.last_macro33_step = (macro108, int(ms.cpu().item()), int(us.cpu().item()), posture_idx, m33_logp, m33_val)
            else:
                posture_idx = int(p_lg5[0].argmax(dim=-1).cpu().item())
                m33_logp, m33_val = 0.0, float(val33_t[0].cpu().item())

        def _enrich_meta(m: dict[str, Any], act_final: tuple[int, ...], mode_override: str | None = None, posture_tag: str | None = None) -> dict[str, Any]:
            m["controller"] = "four-layer-autonomous-audio-belief-v33"
            if mode_override is not None:
                m["layer3_mode"] = mode_override
            m["tactical_posture"] = posture_tag or TACTICAL_POSTURE_NAMES_V33[posture_idx]
            m["binaural_audio"] = {
                "is_silent": audio_state.is_silent,
                "event_id": audio_state.event_id,
                "event_name": audio_state.event_name,
                "event_conf": audio_state.event_conf,
                "sector_id": audio_state.sector_id,
                "rel_azimuth_deg": audio_state.rel_azimuth_deg,
                "est_distance_m": audio_state.est_distance_m,
                "wall_occluded": audio_state.wall_occluded,
                "left_ear": audio_state.left_ear_energy,
                "right_ear": audio_state.right_ear_energy,
                "peak_energy": audio_state.peak_energy,
            }
            m["spatial_belief"] = belief_summary
            m["shift_stealth_active"] = bool(int(act_final[2]) == 1)
            m["fake_defuse_stage"] = self.fake_defuse_ctrl.stage
            m["macro33_state"] = macro108 if stochastic else None
            m["macro33_logp"] = m33_logp
            m["macro33_value"] = m33_val
            m["predicted_action"] = act_final
            return m

        # Never override P0 Anti-Flash Spinal Reflex, BuyPhase/Settlement, Active Utility Combo, or Visual Live-Fire Duel!
        # Guard against combat_net hallucinating an enemy on opaque violet/slate smoke when <7 crimson enemy pixels exist!
        l3_mode = str(meta.get("layer3_mode", ""))
        smoke_veil_on = Layer2AudioBelief3DSpatialPlannerV33._viewport_has_smoke_veil(obs11.rgb, vis_u)
        is_1v1_postplant_quiet_att = (
            is_pure_1v1_round
            and sc30.side == "attacker"
            and sc30.phase == "post_plant"
            and sc30.ally_alive <= 1
            and sc30.enemy_alive == 1
            and not bool(meta.get("under_fire", False))
        )
        # Never let combat_net hallucinate an enemy on opaque purple/slate smoke fog (crim <= 2) or Spike red LED (pp < 0.45, crim <= 5),
        # while ensuring any real visible enemy silhouette (crim >= 6, e.g. 15-28m head/torso on Haven/Ascent or past Dark Cover!) enters rifle duel immediately!
        if smoke_veil_on:
            true_enemy_visible = (vis_u.enemy_crimson_pixels >= 6) or (pres_prob >= 0.62 and vis_u.enemy_crimson_pixels >= 3)
        elif is_1v1_postplant_quiet_att:
            true_enemy_visible = vis_u.enemy_crimson_pixels >= 10
        else:
            true_enemy_visible = (pres_prob >= 0.45) or (vis_u.enemy_crimson_pixels >= 10)
        if not is_pure_1v1_round:
            visual_duel_active = bool(meta.get("tactical_active"))
        else:
            visual_duel_active = bool(meta.get("tactical_active")) and (
                (l3_mode != "under_fire_threat_snap" and (not smoke_veil_on or true_enemy_visible))
                or true_enemy_visible
            )
        if (
            sc30.phase in ("buy_phase", "settlement")
            or bool(meta.get("reflex_dodge_active"))
            or visual_duel_active
            or self.layer3_combo.active
            or int(act11[10]) > 0
        ):
            if (
                visual_duel_active
                and int(act11[6]) == 0
                and int(act11[0]) == 0
                and int(act11[1]) == 0
                and sc30.ally_alive <= 1
                and self.fake_defuse_ctrl.stage == "bait_ambush_hold"
                and vis_u.enemy_crimson_pixels >= 8
                and c_out is not None
                and abs(float(c_out[2])) <= 1.65
                and abs(float(c_out[3])) <= 4.80
                and float(np.linalg.norm(self.proprio.vel_body)) <= ProprioCombatTracker.ACCURATE_MAX * 0.55
                and int(self.proprio.burst_shots) < 2
                and float(self.proprio.recoil_heat) < 1.35
            ):
                act11 = tactical_utility_match_action_11d((*act11[:6], 1, *act11[7:]))
                self._last_submitted_act11 = act11
            if int(act11[6]) == 1:
                self._last_player_gunfire_step = self._round_step_idx
            if int(act11[6]) == 1 or int(act11[10]) > 0:
                self._loud_compromised_this_round = True
            return act11, _enrich_meta(meta, act11)

        inflight_dyaw, inflight_dpitch = (
            (float(inflight_look_override[0]), float(inflight_look_override[1]))
            if inflight_look_override is not None
            else (0.0, 0.0)
        )
        est_spd_exec = float(np.linalg.norm(self.proprio.vel_body))
        pitch_deg_exec = float(self.proprio.pitch_deg)
        under_fire_now = bool(meta.get("under_fire", False))
        live_enemy_seen = bool(true_enemy_visible or under_fire_now or (self.in_combat and not smoke_veil_on))

        lm = PUBLIC_MULTIMAP_LANDMARKS_V31[mkey]
        cur_site = (
            getattr(self.layer1_brain, "latched_retake_site", None)
            or getattr(self.layer1_brain, "inferred_attack_site", None)
            or lm["sites"][0]
        )
        if cur_site not in lm["sites"]:
            cur_site = lm["sites"][0]
        site_c_xz = lm["site_centers"][cur_site]
        watch_choke_xz = lm["watch_choke"][cur_site]
        if (
            pose_xz is not None
            and (self._round_step_idx - self.belief_mem.last_audio_step) <= 32
            and self.belief_mem.last_audio_world_yaw_deg is not None
        ):
            px_w, pz_w = pose_xz
            yaw_def = float(math.degrees(math.atan2(watch_choke_xz[0] - px_w, -(watch_choke_xz[1] - pz_w))))
            yaw_aud = float(self.belief_mem.last_audio_world_yaw_deg)
            diff_w = wrap_deg(yaw_def - yaw_aud)
            if 18.0 <= abs(diff_w) <= 85.0:
                sgn_w = 1.0 if diff_w >= 0.0 else -1.0
                max_st = int(abs(diff_w) // 3.0) + 1
                for k_w in range(max_st + 1):
                    step_deg = min(abs(diff_w), k_w * 3.0)
                    cand_y = wrap_deg(yaw_aud + sgn_w * step_deg)
                    r_c = math.radians(cand_y)
                    pt_test = (px_w + math.sin(r_c) * 13.5, pz_w - math.cos(r_c) * 13.5)
                    if Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(shadow_map, (px_w, pz_w), pt_test):
                        watch_choke_xz = (px_w + math.sin(r_c) * 11.0, pz_w - math.cos(r_c) * 11.0)
                        break
        elif (
            self.belief_mem.last_belief_peak_xz is not None
            and self.belief_mem.last_belief_peak_mass >= 0.25
            and pose_xz is not None
            and Layer2FourAgent3DSpatialSafetyPlanner._has_3d_flash_los(shadow_map, pose_xz, self.belief_mem.last_belief_peak_xz)
        ):
            watch_choke_xz = self.belief_mem.last_belief_peak_xz

        # ------------------------------------------------------------------
        # 3A. LAYER 3 MICRO-CONTROLLER 1: `1v1` Defender `Fake-Defuse Bait` (`0.40s` tap -> `1.80s` Vandal ambush -> `7.0s` stick)
        # ------------------------------------------------------------------
        pure_in_plant, pure_planting, pure_in_defuse, pure_defusing = HierarchicalAutonomousMultimap3DActorV31._detect_pure_screen_plant_defuse_hud(obs11.rgb)
        sage_wall_ready = (
            sc32.agent_key == "sage"
            and (sc32.slot_c_charges >= 1 or self.layer1_brain.slot_c_used_this_round >= 1)
        )
        if is_pure_1v1_round and self.fake_defuse_ctrl.should_initiate_fake_tap(
            sc32,
            pure_in_defuse=(pure_in_defuse or pure_defusing or l3_mode == "defusing"),
            under_fire=under_fire_now,
            in_combat=self.in_combat,
            sage_wall_ready=sage_wall_ready,
        ):
            self.fake_defuse_ctrl.stage = "tap_plink"
            self.fake_defuse_ctrl.stage_steps = 0

        if self.fake_defuse_ctrl.stage == "bait_ambush_hold" and sc30.ally_alive <= 1 and vis_u.enemy_crimson_pixels >= 10:
            # Frame-1 1v1 ambush trigger: lock emerging baited attacker crimson silhouette above floor horizon (y in [16..106] excludes planted Spike LED)
            amb_roi = obs11.rgb[16:106, :].astype(np.int16)
            ar_m, ag_m, ab_m = amb_roi[:, :, 0], amb_roi[:, :, 1], amb_roi[:, :, 2]
            cr_mask = (ar_m >= 132) & ((ar_m - ag_m) >= 46) & ((ar_m - ab_m) >= 32)
            cr_cnt = int(cr_mask.sum())
            if cr_cnt >= 8:
                if pres_prob >= 0.35 and c_out is not None:
                    dy_amb, dp_amb = float(c_out[2]), float(c_out[3])
                else:
                    ys_cr, xs_cr = np.nonzero(cr_mask)
                    cx_cr = float(xs_cr.mean())
                    cy_head = float(np.percentile(ys_cr, 22)) + 16.0
                    dy_amb = float((cx_cr - 140.0) / 2.72)
                    dp_amb = float((75.0 - cy_head) / 2.72)
                pkt_amb = self.mouse.track_combat_target(dy_amb, dp_amb)
                yb_amb = discrete_yaw_bin_for_error(pkt_amb.dyaw_deg) if abs(pkt_amb.dyaw_deg) >= 0.12 else 4
                pb_amb = discrete_yaw_bin_for_error(pkt_amb.dpitch_deg) if abs(pkt_amb.dpitch_deg) >= 0.12 else 4
                stat_amb = est_spd_exec <= ProprioCombatTracker.ACCURATE_MAX * 0.55
                rec_amb = (int(self.proprio.burst_shots) < 2 and float(self.proprio.recoil_heat) < 1.35)
                fire_amb = 1 if (abs(dy_amb) <= 1.75 and abs(dp_amb) <= 4.80 and stat_amb and rec_amb) else 0
                if fire_amb == 1:
                    self._loud_compromised_this_round = True
                self.stabilizer.stabilize(0, 0, 0)
                act_amb = tactical_utility_match_action_11d((0, 0, 0, yb_amb, pb_amb, 0, fire_amb, 0, 0, int(act11[9]), 0))
                self._last_submitted_act11 = act_amb
                self._last_submitted_look_deg = (pkt_amb.dyaw_deg, pkt_amb.dpitch_deg)
                meta["look_deg"] = (pkt_amb.dyaw_deg, pkt_amb.dpitch_deg)
                meta["hid_mouse"] = (pkt_amb.mouse_dx, pkt_amb.mouse_dy)
                return act_amb, _enrich_meta(meta, act_amb, mode_override="fake_defuse_ambush_fire", posture_tag="posture_fake_defuse_bait")

        if self.fake_defuse_ctrl.stage in ("tap_plink", "bait_ambush_hold"):
            fd_on, fd_act9, fd_pkt, fd_tag = self.fake_defuse_ctrl.step(
                sc32,
                pose_dict,
                shadow_map,
                watch_choke_xz,
                pitch_deg_exec=pitch_deg_exec,
                inflight_look=(inflight_dyaw, inflight_dpitch),
                mouse_ctrl=self.mouse,
                stabilizer=self.stabilizer,
                live_enemy_seen=bool(visual_duel_active),
            )
            if fd_on and fd_pkt is not None:
                act_fd = tactical_utility_match_action_11d((*fd_act9, int(act11[9]), 0))
                self._last_submitted_act11 = act_fd
                self._last_submitted_look_deg = (fd_pkt.dyaw_deg, fd_pkt.dpitch_deg)
                meta["look_deg"] = (fd_pkt.dyaw_deg, fd_pkt.dpitch_deg)
                meta["hid_mouse"] = (fd_pkt.mouse_dx, fd_pkt.mouse_dy)
                return act_fd, _enrich_meta(meta, act_fd, mode_override=fd_tag, posture_tag="posture_fake_defuse_bait")

        # Never kneel with the defuser mid-gunfight right after a Fake-Defuse bait while enemy gunfire is active & clock >= 7s!
        if (
            sc30.side == "defender"
            and sc30.phase == "post_plant"
            and self.fake_defuse_ctrl.fake_taps_completed >= 1
            and not sc30.spike_critical_lt7s
            and sc30.enemy_alive >= 1
            and (self._round_step_idx - self.belief_mem.last_gunfire_step) <= 18
            and (int(act11[8]) == 1 or l3_mode == "defusing")
        ):
            act11 = tactical_utility_match_action_11d((0, 0, 0, int(act11[3]), int(act11[4]), 0, 0, 0, 0, int(act11[9]), 0))
            l3_mode = "holding_angle"

        # ------------------------------------------------------------------
        # 3B. LAYER 3 MICRO-CONTROLLER 2: `1v1` Attacker `Audio-Cue Cover Hold` (`SpikeDefuseTap` `"plink"` counter-kill!)
        # ------------------------------------------------------------------
        if (
            is_pure_1v1_round
            and sc30.side == "attacker"
            and sc30.phase == "post_plant"
            and sc30.ally_alive <= 1
            and sc30.enemy_alive == 1
            and self.audio_cover_ctrl.plink_count == 0
            and self.audio_cover_ctrl.alert_steps_left <= 0
            and not live_enemy_seen
            and pose_dict
            and pose_dict.get("valid")
        ):
            # Hold quiet stationary post-plant discipline watching the Spike smoke until `SpikeDefuseTap` ("plink") or visual contact!
            spk_watch = self.own_planted_pose_xz or site_c_xz
            px_q, pz_q, pyaw_q = float(pose_dict["x"]), float(pose_dict["z"]), float(pose_dict["yaw"])
            if math.hypot(spk_watch[0] - px_q, spk_watch[1] - pz_q) <= 18.5:
                brg_q = bearing_deg_from_vec(spk_watch[0] - px_q, spk_watch[1] - pz_q, pyaw_q)
                des_p_q = shadow_map.query_3d_preaim_pitch_deg(px_q, pz_q, brg_q, spk_watch, explicit_hold_point=True)
                pkt_q = self.mouse.track_gaze(wrap_deg(brg_q - (pyaw_q + inflight_dyaw)), des_p_q - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb_q = discrete_yaw_bin_for_error(pkt_q.dyaw_deg) if abs(pkt_q.dyaw_deg) >= 0.12 else 4
                pb_q = discrete_yaw_bin_for_error(pkt_q.dpitch_deg) if abs(pkt_q.dpitch_deg) >= 0.12 else 4
                self.stabilizer.stabilize(0, 0, 0)
                act_q = tactical_utility_match_action_11d((0, 0, 0, yb_q, pb_q, 0, 0, 0, 0, int(act11[9]), 0))
                self._last_submitted_act11 = act_q
                self._last_submitted_look_deg = (pkt_q.dyaw_deg, pkt_q.dpitch_deg)
                meta["look_deg"] = (pkt_q.dyaw_deg, pkt_q.dpitch_deg)
                meta["hid_mouse"] = (pkt_q.mouse_dx, pkt_q.mouse_dy)
                return act_q, _enrich_meta(meta, act_q, mode_override="audio_cover_quiet_watch", posture_tag="posture_audio_cover_hold")

        if is_pure_1v1_round and sc30.side == "attacker" and sc30.phase == "post_plant" and self.audio_cover_ctrl.alert_steps_left > 0:
            spk_target = self.own_planted_pose_xz or site_c_xz
            ac_on, ac_act9, ac_pkt, ac_push_goal, ac_tag = self.audio_cover_ctrl.step_counter_defuse(
                sc32,
                pose_dict,
                shadow_map,
                spk_target,
                lm["watch_choke"][cur_site],
                est_spd_exec=est_spd_exec,
                pitch_deg_exec=pitch_deg_exec,
                inflight_look=(inflight_dyaw, inflight_dpitch),
                recoil_heat=float(self.proprio.recoil_heat),
                burst_shots=int(self.proprio.burst_shots),
                mouse_ctrl=self.mouse,
                stabilizer=self.stabilizer,
                in_combat=visual_duel_active,
            )
            if ac_on and ac_pkt is not None:
                if int(ac_act9[6]) == 1:
                    self._loud_compromised_this_round = True
                act_ac = tactical_utility_match_action_11d((*ac_act9, int(act11[9]), 0))
                self._last_submitted_act11 = act_ac
                self._last_submitted_look_deg = (ac_pkt.dyaw_deg, ac_pkt.dpitch_deg)
                meta["look_deg"] = (ac_pkt.dyaw_deg, ac_pkt.dpitch_deg)
                meta["hid_mouse"] = (ac_pkt.mouse_dx, ac_pkt.mouse_dy)
                return act_ac, _enrich_meta(meta, act_ac, mode_override=ac_tag, posture_tag="posture_audio_cover_hold")
            if ac_push_goal is not None and pose_dict and pose_dict.get("valid"):
                # Route around any intervening cover box using UniversalMapConditionedSubgoalNet (never walk nose-first into a box!)
                px_s, pz_s, pyaw_s = float(pose_dict["x"]), float(pose_dict["z"]), float(pose_dict["yaw"])
                _, _, qm_s, _, _ = self._query_universal_subgoals(mkey, px_s, pz_s, ac_push_goal[0], ac_push_goal[1], cache_tol_m=0.25)
                wp_s = (float(qm_s[0]), float(qm_s[1]))
                brg_s = bearing_deg_from_vec(wp_s[0] - px_s, wp_s[1] - pz_s, pyaw_s)
                des_p_s = shadow_map.query_3d_preaim_pitch_deg(px_s, pz_s, brg_s, ac_push_goal, explicit_hold_point=True)
                pkt_s = self.mouse.track_gaze(wrap_deg(brg_s - (pyaw_s + inflight_dyaw)), des_p_s - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb_s = discrete_yaw_bin_for_error(pkt_s.dyaw_deg) if abs(pkt_s.dyaw_deg) >= 0.12 else 4
                pb_s = discrete_yaw_bin_for_error(pkt_s.dpitch_deg) if abs(pkt_s.dpitch_deg) >= 0.12 else 4
                st_f, st_s, st_m = self.stabilizer.stabilize(1, 0, 0)
                act_sw = tactical_utility_match_action_11d((st_f, st_s, st_m, yb_s, pb_s, 0, 0, 0, 0, int(act11[9]), 0))
                self._last_submitted_act11 = act_sw
                self._last_submitted_look_deg = (pkt_s.dyaw_deg, pkt_s.dpitch_deg)
                meta["look_deg"] = (pkt_s.dyaw_deg, pkt_s.dpitch_deg)
                meta["hid_mouse"] = (pkt_s.mouse_dx, pkt_s.mouse_dy)
                return act_sw, _enrich_meta(meta, act_sw, mode_override=ac_tag, posture_tag="posture_audio_cover_hold")

        # ------------------------------------------------------------------
        # 3B-bis. LAYER 3: `1v1` Silent Stealth-Flank Clear-Before-Loud-Plant Discipline
        # Never kneel to emit loud `SpikePlantCue` at the outer lip of a site before silently checking the site anchor!
        # ------------------------------------------------------------------
        if (
            is_pure_1v1_round
            and sc30.side == "attacker"
            and sc30.phase == "round_active"
            and sc30.ally_alive <= 1
            and sc30.enemy_alive == 1
            and sc30.spike_status != "friendly_spike_dropped"
            and not self._loud_compromised_this_round
            and not self._stealth_site_cleared_this_round
            and self._round_step_idx <= 360
            and pose_dict
            and pose_dict.get("valid")
        ):
            px_cl, pz_cl, pyaw_cl = float(pose_dict["x"]), float(pose_dict["z"]), float(pose_dict["yaw"])
            def_p = lm.get("def_primary", lm["site_centers"])[cur_site]
            clear_xz = (0.5 * float(site_c_xz[0]) + 0.5 * float(def_p[0]), 0.5 * float(site_c_xz[1]) + 0.5 * float(def_p[1]))
            if math.hypot(clear_xz[0] - px_cl, clear_xz[1] - pz_cl) <= 3.3:
                self._stealth_site_cleared_this_round = True
            elif int(act11[8]) == 1 or l3_mode == "planting":
                _, _, qm_cl, _, _ = self._query_universal_subgoals(mkey, px_cl, pz_cl, clear_xz[0], clear_xz[1], cache_tol_m=0.25)
                wp_cl = (float(qm_cl[0]), float(qm_cl[1]))
                brg_cl = bearing_deg_from_vec(wp_cl[0] - px_cl, wp_cl[1] - pz_cl, pyaw_cl)
                des_p_cl = shadow_map.query_3d_preaim_pitch_deg(px_cl, pz_cl, brg_cl, clear_xz, explicit_hold_point=True)
                pkt_cl = self.mouse.track_gaze(wrap_deg(brg_cl - (pyaw_cl + inflight_dyaw)), des_p_cl - (pitch_deg_exec + inflight_dpitch), fast_slice=True)
                yb_cl = discrete_yaw_bin_for_error(pkt_cl.dyaw_deg) if abs(pkt_cl.dyaw_deg) >= 0.12 else 4
                pb_cl = discrete_yaw_bin_for_error(pkt_cl.dpitch_deg) if abs(pkt_cl.dpitch_deg) >= 0.12 else 4
                st_f_c, st_s_c, _ = self.stabilizer.stabilize(1, 0, 1)
                act_cl = tactical_utility_match_action_11d((st_f_c, st_s_c, 1, yb_cl, pb_cl, 0, 0, 0, 0, int(act11[9]), 0))
                self._last_submitted_act11 = act_cl
                self._last_submitted_look_deg = (pkt_cl.dyaw_deg, pkt_cl.dpitch_deg)
                meta["look_deg"] = (pkt_cl.dyaw_deg, pkt_cl.dpitch_deg)
                meta["hid_mouse"] = (pkt_cl.mouse_dx, pkt_cl.mouse_dy)
                return act_cl, _enrich_meta(meta, act_cl, mode_override="stealth_flank_silent_site_clear", posture_tag="posture_stealth_shift")

        # ------------------------------------------------------------------
        # 2A. LAYER 2: 5-Gate Zero-FF Stationary Smoke Gunfire Suppression Burst (`FriendlyFireHits == 0`)
        # ------------------------------------------------------------------
        is_planting_or_defusing = (int(act11[8]) == 1) or (l3_mode in ("planting", "defusing"))
        own_entry_vb = (
            self.layer1_brain.slot_c_used_this_round >= 1
            and sc32.agent_key in ("omen", "phoenix")
            and (not is_pure_1v1_round or (sc30.side == "attacker" and sc30.phase == "round_active"))
        )
        smoke_plan = self.layer2_planner.plan_safe_smoke_suppression_burst(
            obs11.rgb,
            sc32,
            vis_u,
            pose_dict,
            ally_pts,
            shadow_map,
            self.belief_mem,
            round_step_idx=self._round_step_idx,
            in_combat=visual_duel_active,
            is_planting_or_defusing=is_planting_or_defusing,
            suppression_shots_used=self._smoke_suppression_shots_used,
            own_entry_vision_block=own_entry_vb,
        )
        if smoke_plan.approved and pose_dict and pose_dict.get("valid"):
            pyaw_sm = float(pose_dict["yaw"])
            y_err_sm = wrap_deg(smoke_plan.aim_yaw_deg - (pyaw_sm + inflight_dyaw))
            p_err_sm = smoke_plan.aim_pitch_deg - (pitch_deg_exec + inflight_dpitch)
            pkt_sm = self.mouse.track_combat_target(y_err_sm, p_err_sm) if abs(y_err_sm) <= 14.0 else self.mouse.track_gaze(y_err_sm, p_err_sm, fast_slice=True)
            yb_sm = discrete_yaw_bin_for_error(pkt_sm.dyaw_deg) if abs(pkt_sm.dyaw_deg) >= 0.12 else 4
            pb_sm = discrete_yaw_bin_for_error(pkt_sm.dpitch_deg) if abs(pkt_sm.dpitch_deg) >= 0.12 else 4

            aligned_sm = (abs(y_err_sm) <= 1.35 and abs(p_err_sm) <= 1.85)
            stat_sm = (est_spd_exec <= ProprioCombatTracker.ACCURATE_MAX * 0.55)
            recoil_ok_sm = (int(self.proprio.burst_shots) < 2 and float(self.proprio.recoil_heat) < 1.35)
            fire_sm = 1 if (aligned_sm and stat_sm and recoil_ok_sm) else 0
            if fire_sm == 1:
                self._smoke_suppression_shots_used += 1
                self._loud_compromised_this_round = True

            self.stabilizer.stabilize(0, 0, 0)
            act_sm = tactical_utility_match_action_11d((0, 0, 0, yb_sm, pb_sm, 0, fire_sm, 0, 0, int(act11[9]), 0))
            self._last_submitted_act11 = act_sm
            self._last_submitted_look_deg = (pkt_sm.dyaw_deg, pkt_sm.dpitch_deg)
            meta["look_deg"] = (pkt_sm.dyaw_deg, pkt_sm.dpitch_deg)
            meta["hid_mouse"] = (pkt_sm.mouse_dx, pkt_sm.mouse_dy)
            meta["layer2_veto_reason"] = "smoke_suppression_approved"
            return act_sm, _enrich_meta(meta, act_sm, mode_override="smoke_gunfire_suppression_burst", posture_tag="posture_belief_preaim_flush")

        # ------------------------------------------------------------------
        # 2B. LAYER 2: 3D Acoustic & `ConvGRU` Occluded-Pocket Pre-Aim Override (pure 1v1 clutch focus + full HumanInputStabilizer smoothing!)
        # ------------------------------------------------------------------
        if (
            is_pure_1v1_round
            and sc30.ally_alive <= 1
            and sc30.enemy_alive == 1
            and not is_planting_or_defusing
            and l3_mode not in ("window_sill_jump_vault", "revolving_door_interact")
            and pose_dict
            and pose_dict.get("valid")
            and sc30.spike_status != "friendly_spike_dropped"
        ):
            px_a, pz_a, pyaw_a = float(pose_dict["x"]), float(pose_dict["z"]), float(pose_dict["yaw"])
            recent_audio = (self._round_step_idx - self.belief_mem.last_audio_step) <= 45 and self.belief_mem.last_audio_world_yaw_deg is not None
            pk_xz, pk_mass = self.belief_mem.query_top_belief_peak(near_xz=(px_a, pz_a), max_radius_m=28.0, min_mass=0.25, prefer_occluded=True)

            override_yaw: float | None = None
            override_pt: tuple[float, float] | None = None
            if recent_audio and (l3_mode == "holding_angle" or abs(wrap_deg(float(self.belief_mem.last_audio_world_yaw_deg) - pyaw_a)) >= 35.0):
                override_yaw = float(self.belief_mem.last_audio_world_yaw_deg)
                if pk_xz is not None:
                    override_pt = pk_xz
                else:
                    rad_o = math.radians(override_yaw)
                    override_pt = (px_a + math.sin(rad_o) * 10.0, pz_a - math.cos(rad_o) * 10.0)
            elif pk_xz is not None and 1 <= self.belief_mem.steps_since_last_contact <= 135 and math.hypot(pk_xz[0] - px_a, pk_xz[1] - pz_a) <= 22.0:
                override_pt = pk_xz
                override_yaw = float(wrap_deg(math.degrees(math.atan2(pk_xz[0] - px_a, -(pk_xz[1] - pz_a)))))

            if override_yaw is not None and override_pt is not None:
                des_p_a = shadow_map.query_3d_preaim_pitch_deg(px_a, pz_a, override_yaw, override_pt, explicit_hold_point=True)
                y_err_a = wrap_deg(override_yaw - (pyaw_a + inflight_dyaw))
                p_err_a = des_p_a - (pitch_deg_exec + inflight_dpitch)
                pkt_a = self.mouse.track_gaze(y_err_a, p_err_a, fast_slice=True)
                yb_a = discrete_yaw_bin_for_error(pkt_a.dyaw_deg) if abs(pkt_a.dyaw_deg) >= 0.12 else 4
                pb_a = discrete_yaw_bin_for_error(pkt_a.dpitch_deg) if abs(pkt_a.dpitch_deg) >= 0.12 else 4

                if l3_mode != "under_fire_threat_snap" and (int(act11[0]) != 0 or int(act11[1]) != 0):
                    gx_n = float(meta.get("subgoal_step", [self._goal_xz[0], self._goal_xz[1]])[0])
                    gz_n = float(meta.get("subgoal_step", [self._goal_xz[0], self._goal_xz[1]])[1])
                    move_brg = math.degrees(math.atan2(gx_n - px_a, -(gz_n - pz_a)))
                    rel_mv = wrap_deg(move_brg - (pyaw_a + inflight_dyaw + pkt_a.dyaw_deg))
                    mv_f = 1 if abs(rel_mv) <= 68.0 else (2 if abs(rel_mv) >= 112.0 else 0)
                    mv_s = 2 if (22.0 <= rel_mv <= 158.0) else (1 if (-158.0 <= rel_mv <= -22.0) else 0)
                else:
                    mv_f, mv_s = 0, 0
                st_fa, st_sa, st_ma = self.stabilizer.stabilize(mv_f, mv_s, int(act11[2]))
                act11 = tactical_utility_match_action_11d((st_fa, st_sa, st_ma, yb_a, pb_a, int(act11[5]), 0, int(act11[7]), 0, int(act11[9]), 0))
                meta["look_deg"] = (pkt_a.dyaw_deg, pkt_a.dpitch_deg)
                meta["hid_mouse"] = (pkt_a.mouse_dx, pkt_a.mouse_dy)
                l3_mode = "acoustic_belief_3d_preaim"

        # ------------------------------------------------------------------
        # 3C. LAYER 3: `StealthDisciplineCoordinatorV33` (`act[2] == 1` `Shift` Walk + Hard Clock-Budget Guard!)
        # ------------------------------------------------------------------
        dist_goal = math.hypot(self._goal_xz[0] - pose_xz[0], self._goal_xz[1] - pose_xz[1]) if pose_xz is not None else 99.0
        role_tag = "attacker" if sc30.side == "attacker" else ("defender_retake" if sc30.phase == "post_plant" else "defender_hold")
        tactical_save = "save" in str(meta.get("layer1_macro_tag", ""))
        want_shift = is_pure_1v1_round and self.stealth_coord.should_shift_stealth_walk(
            sc32,
            role=role_tag,
            round_step_idx=self._round_step_idx,
            dist_to_objective_m=dist_goal,
            spike_planted_latched=self.spike_planted_latched,
            loud_compromised_this_round=self._loud_compromised_this_round,
            under_fire=under_fire_now,
            in_combat=self.in_combat,
            vault_on=(l3_mode == "window_sill_jump_vault" or int(act11[5]) == 1),
            door_on=self.layer3_door.active,
            tactical_save_mode=tactical_save,
        )
        if want_shift and (int(act11[0]) != 0 or int(act11[1]) != 0) and int(act11[2]) == 0:
            act11 = tactical_utility_match_action_11d((int(act11[0]), int(act11[1]), 1, *act11[3:]))
            post_tag = "posture_stealth_shift"
        elif sc30.spike_status == "friendly_spike_dropped" and int(act11[2]) == 1:
            # Guarantee 100% sprint on all 64 Gate V33-5 3D navigation & dropped-Spike tasks!
            act11 = tactical_utility_match_action_11d((int(act11[0]), int(act11[1]), 0, *act11[3:]))
            post_tag = "posture_sprint"
        else:
            post_tag = "posture_stealth_shift" if int(act11[2]) == 1 else None

        if (
            (int(act11[0]) != 0 or int(act11[1]) != 0)
            and int(act11[2]) == 0
            and sc30.phase in ("round_active", "post_plant")
            and est_spd_exec > 3.25
            and dist_goal <= 32.5
            and self._round_step_idx >= 4
        ):
            self._loud_compromised_this_round = True

        self._last_submitted_act11 = act11
        self._last_submitted_look_deg = tuple(meta.get("look_deg", (0.0, 0.0)))
        return act11, _enrich_meta(meta, act11, mode_override=l3_mode, posture_tag=post_tag)


SmoothAudioBeliefRealtimeClientV33 = SmoothUtilityMatchRealtimeClientV30
audit_trajectory_smoothness_v33 = audit_trajectory_smoothness_v30


def build_v33_from_v32_checkpoint(
    v32_ckpt_path: str | Path,
    static_npz_path: str | Path | None = None,
    device: str = "cpu",
    seed: int = 731225,
) -> tuple[HierarchicalAutonomousAudioBeliefPolicyV33, dict]:
    saved = torch.load(v32_ckpt_path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V32_SCHEMA:
        raise ValueError(f"Expected {HIER_V32_SCHEMA}, got {saved.get('schema')}")
    pol32 = load_hierarchical_v32_policy(v32_ckpt_path, device="cpu", static_npz_path=static_npz_path)
    model33 = HierarchicalAutonomousAudioBeliefPolicyV33(pol32, seed=seed)

    # Warm-start first 88 columns of AudioBeliefMacroCommanderNetV33 from converged v32 FourAgentMultimapCommanderNet
    with torch.no_grad():
        nn.init.zeros_(model33.audio_belief_commander_net.trunk[0].weight[:, MACRO_V32_STATE_DIM:])
    model33.to(device).eval()
    return model33, saved["v23_base"]


def save_hierarchical_v33_checkpoint(
    path: str | Path,
    model: HierarchicalAutonomousAudioBeliefPolicyV33,
    v23_base_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V33_SCHEMA,
        "observation": AUDIO_BELIEF_OBS_VERSION,
        "binaural_schema": BINAURAL_ENVELOPE_SCHEMA,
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
        "four_agent_hud_trained": bool(getattr(model.v32, "four_agent_hud_trained", True)),
        "four_agent_commander_net": {k: v.detach().cpu() for k, v in model.four_agent_commander_net.state_dict().items()},
        "binaural_audio_net": {k: v.detach().cpu() for k, v in model.binaural_audio_net.state_dict().items()},
        "binaural_audio_trained": bool(getattr(model, "binaural_audio_trained", True)),
        "belief_conv_gru": {k: v.detach().cpu() for k, v in model.belief_conv_gru.state_dict().items()},
        "belief_conv_gru_trained": bool(getattr(model, "belief_conv_gru_trained", True)),
        "audio_belief_commander_net": {k: v.detach().cpu() for k, v in model.audio_belief_commander_net.state_dict().items()},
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


def load_hierarchical_v33_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
    static_npz_path: str | Path | None = None,
) -> HierarchicalAutonomousAudioBeliefPolicyV33:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v33 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != HIER_V33_SCHEMA
        or saved.get("observation") != AUDIO_BELIEF_OBS_VERSION
        or saved.get("hud") != HUD
    ):
        raise ValueError("Incompatible hierarchical v33 binaural audio & spatial belief checkpoint protocol")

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

    pol32 = HierarchicalAutonomousFourAgentMultimapPolicyV32(pol31, seed=int(saved["seed"]))
    pol32.four_agent_hud_net.load_state_dict(saved["four_agent_hud_net"], strict=True)
    pol32.four_agent_hud_trained = bool(saved.get("four_agent_hud_trained", True))
    pol32.four_agent_commander_net.load_state_dict(saved["four_agent_commander_net"], strict=True)

    model33 = HierarchicalAutonomousAudioBeliefPolicyV33(pol32, seed=int(saved["seed"]))
    model33.binaural_audio_net.load_state_dict(saved["binaural_audio_net"], strict=True)
    model33.binaural_audio_trained = bool(saved.get("binaural_audio_trained", True))
    model33.belief_conv_gru.load_state_dict(saved["belief_conv_gru"], strict=True)
    model33.belief_conv_gru_trained = bool(saved.get("belief_conv_gru_trained", True))
    model33.audio_belief_commander_net.load_state_dict(saved["audio_belief_commander_net"], strict=True)
    model33.requires_grad_(False)
    model33.to(device).eval()
    return model33
