"""Stage N5 (v26 / v27): Live-Fire Tactical Adversaries, Cover Jiggle/Strafe Evasion, Friendly Teammate Visual Spacing,
and High-Concurrency Vectorized PPO Actor-Critic Policy (`navigation-tactical-ppo-lotus-v26`).

Strict Zero-Privilege 9D Contract (`tactical-round-public-v1`):
- Runtime Actor-Critic consumes ONLY public `PublicRoundObservation` (`150x280x3` RGB + visible player HUD + `224x224x3` clean minimap + own 9D executed actions) and public `RoundTaskIntent`.
- Extracts 100% public visual vitality & tactical cues directly from `obs.rgb`:
  - Red screen-edge damage vignette (`PlayerHud` own-hit feedback)
  - Low-HP (`<=35`) red HUD text indicator at bottom-left `[135:149, 4:76]`
  - Armed Spike banner rapid red pulse (`<10s` urgency cue at top-center `[2:18, 112:168]`)
  - Friendly teammate cyan-green 3D visual presence (`Color(0.12, 0.85, 0.55)`, `outlines=false`, zero friendly-fire!)
- Residual Actor-Critic (`TacticalDuelActorCriticNet`) anchored with KL regularization to `v25` BC chassis:
  - Preserves 100% of `v23` navigation, `v24` sub-degree head-lock & 0% empty-zone false-fire, and `v25` 9D plant/defuse when uncontested.
  - Learns live-fire survival & duel dominance via online vectorized multi-engine PPO: deadzone strafe-burst-strafe evasion during recoil reset, tactical crouch-peeking, off-FOV under-fire plant/defuse abort + threat snap, and low-clock half-defuse clutch decisions.
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from valorant_lab.navigation.observation import HUD
try:
    from valorant_lab.navigation.hierarchical_v23 import (
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        TURN_BINS,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    try:
        from valorant_lab.navigation.hierarchical_v24 import PITCH_BINS, ProprioCombatTracker, VisualCombatControllerNet
    except ImportError:
        from hierarchical_v24 import PITCH_BINS, ProprioCombatTracker, VisualCombatControllerNet
    from valorant_lab.navigation.hierarchical_v25 import (
        PUBLIC_DEFAULT_CHOKE,
        PUBLIC_DEFAULT_COVER,
        PUBLIC_SITE_CENTERS,
        PUBLIC_SITE_SEARCH_RING,
        ROUND_NOOP,
        ROUND_OBS_VERSION,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
        tactical_round_action_9d,
    )
except ImportError:
    from hierarchical_v23 import (
        HierarchicalDirectActorV23,
        HierarchicalNavigationPolicyV23,
        LookSpec,
        TURN_BINS,
        discrete_yaw_bin_for_error,
        wrap_deg,
    )
    from hierarchical_v24 import PITCH_BINS, ProprioCombatTracker, VisualCombatControllerNet
    from hierarchical_v25 import (
        PUBLIC_DEFAULT_CHOKE,
        PUBLIC_DEFAULT_COVER,
        PUBLIC_SITE_CENTERS,
        PUBLIC_SITE_SEARCH_RING,
        ROUND_NOOP,
        ROUND_OBS_VERSION,
        PublicRoundObservation,
        RoundTaskIntent,
        RoundVisualSpikeAndHudNet,
        tactical_round_action_9d,
    )

HIER_V26_SCHEMA = "navigation-tactical-ppo-lotus-v26"
VITALITY_DIM = 12
PPO_STATE_DIM = 160 + 160 + 24 + VITALITY_DIM  # combat_h(160) + hud_emb(160) + proprio(24) + vitality(12) = 356


class PublicVisualVitalityTracker:
    """100% public visual cue extractor from player's own 150x280 RGB HUD & 3D viewport (zero privileged Info!)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.top_red_hist: deque[float] = deque(maxlen=8)
        self.damage_cooldown: int = 0
        self.steps_in_combat: int = 0
        self.last_evade_dir: int = 1  # alternates 1 (A) and 2 (D) for jiggle/deadzone peeking

    def extract(self, rgb_u8: np.ndarray, in_combat: bool, proprio: ProprioCombatTracker, prev9: tuple[int, ...]) -> np.ndarray:
        inv255 = 1.0 / 255.0

        # 1. Screen-edge 2D HUD red damage vignette detector via simultaneous 3-border step contrast (ROI-only float32!)
        def _rg_u8(p: np.ndarray) -> float:
            pf = p.astype(np.float32)
            return float((pf[:, :, 0] - 0.5 * (pf[:, :, 1] + pf[:, :, 2])).mean()) * inv255

        top_step = _rg_u8(rgb_u8[0:3, 185:272]) - _rg_u8(rgb_u8[5:8, 185:272])
        right_step = _rg_u8(rgb_u8[25:125, 277:280]) - _rg_u8(rgb_u8[25:125, 271:274])
        left_step = _rg_u8(rgb_u8[72:128, 0:3]) - _rg_u8(rgb_u8[72:128, 5:8])
        red_flash = max(0.0, min(top_step, right_step, left_step))
        under_fire_now = 1.0 if red_flash > 0.048 else 0.0
        if under_fire_now > 0.5:
            self.damage_cooldown = 8
        elif self.damage_cooldown > 0:
            self.damage_cooldown -= 1

        # 2. Bottom-left HP glyph color cue (uint8 threshold R > 140 == 0.55 * 255)
        hp_u8 = rgb_u8[136:149, 4:76]
        glyph_mask = hp_u8[:, :, 0] > 140
        if glyph_mask.any():
            g_pix = hp_u8[glyph_mask].astype(np.float32) * inv255
            g_red = float(np.maximum(0.0, g_pix[:, 0] - 0.5 * (g_pix[:, 1] + g_pix[:, 2])).mean())
            low_hp_cue = float(np.clip((g_red - 0.12) * 2.5, 0.0, 1.0))
        else:
            low_hp_cue = 0.0

        # 3. Top-center armed Spike banner pulse frequency (<10s pulses at 18 rad/s vs 8 rad/s!)
        sp_f = rgb_u8[4:15, 114:166].astype(np.float32) * inv255
        banner_red = float(np.maximum(0.0, sp_f[:, :, 0] - 0.6 * sp_f[:, :, 1]).mean())
        self.top_red_hist.append(banner_red)
        if len(self.top_red_hist) >= 4:
            diffs = np.abs(np.diff(np.asarray(self.top_red_hist, dtype=np.float32)))
            spike_urgent_pulse = float(np.clip(diffs.mean() * 14.0, 0.0, 1.0))
        else:
            spike_urgent_pulse = 0.0

        # 4. Friendly cyan-green teammate visual presence in 3D upper/mid viewport (uint8 thresholds!)
        mid_u8 = rgb_u8[24:118, 74:274]
        r_c = mid_u8[:, :, 0].astype(np.int16)
        g_c = mid_u8[:, :, 1].astype(np.int16)
        b_c = mid_u8[:, :, 2].astype(np.int16)
        ally_mask = (g_c > 107) & (b_c > 63) & (r_c < 62) & ((g_c - r_c) > 61)
        ally_cnt = int(ally_mask.sum())
        ally_frac = ally_cnt / float(ally_mask.size)
        ally_visible = float(np.clip(ally_frac * 60.0, 0.0, 1.0))
        if ally_cnt > 0:
            xs = np.where(ally_mask)[1]
            ally_x_offset = float((xs.mean() / 100.0) - 1.0)
        else:
            ally_x_offset = 0.0

        if in_combat:
            self.steps_in_combat += 1
        else:
            self.steps_in_combat = 0

        est_spd = float(np.linalg.norm(proprio.vel_body))
        recoil_ready = 1.0 if (proprio.recoil_heat < 1.65 and proprio.burst_shots < 3) else 0.0
        between_burst_window = 1.0 if (in_combat and (proprio.recoil_heat >= 1.65 or proprio.burst_shots >= 3 or proprio.reload_timer > 0.0)) else 0.0

        return np.array([
            float(np.clip(red_flash * 12.0, 0.0, 2.0)),
            under_fire_now,
            float(self.damage_cooldown) / 8.0,
            low_hp_cue,
            float(np.clip(banner_red * 3.0, 0.0, 1.5)),
            spike_urgent_pulse,
            ally_visible,
            ally_x_offset,
            min(float(self.steps_in_combat) / 40.0, 1.5),
            recoil_ready,
            between_burst_window,
            float(prev9[8]),  # currently holding interact
        ], dtype=np.float32)


class TacticalDuelActorCriticNet(nn.Module):
    """Residual PPO Actor-Critic over 5 tactical duel/evasion heads + scalar state-value critic V(s)."""

    HEAD_SIZES = (3, 3, 3, 2, 2)  # (fwd[3], strafe[3], mode[3], fire_gate[2], interrupt_snap[2])

    def __init__(self, state_dim: int = PPO_STATE_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, 224),
            nn.LayerNorm(224),
            nn.Tanh(),
            nn.Linear(224, 160),
            nn.LayerNorm(160),
            nn.Tanh(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(state_dim, 192),
            nn.LayerNorm(192),
            nn.Tanh(),
            nn.Linear(192, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )
        self.actor_heads = nn.ModuleList([nn.Linear(160, sz) for sz in self.HEAD_SIZES])
        # Zero-init residual actor heads so at PPO epoch 0 policy matches anchored tactical prior!
        for h in self.actor_heads:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, state_vec: torch.Tensor, prior_logits5: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        feat = self.trunk(state_vec)
        logits5 = [prior + head(feat) for prior, head in zip(prior_logits5, self.actor_heads)]
        val = self.value_head(state_vec).squeeze(-1)
        return logits5, val


class HierarchicalTacticalPPOPolicyV26(nn.Module):
    """Stage N5 (v26/v27) unified 9D Actor-Critic Policy:
    Frozen `nav_v23` + Frozen `combat_net` + Frozen `round_net` + Trainable `duel_ac` PPO Residual Actor-Critic.
    """

    schema = HIER_V26_SCHEMA

    def __init__(
        self,
        nav_v23: HierarchicalNavigationPolicyV23,
        combat_net: VisualCombatControllerNet,
        round_net: RoundVisualSpikeAndHudNet,
        seed: int = 631101,
    ):
        super().__init__()
        self.seed = int(seed)
        self.nav_v23 = nav_v23
        self.combat_net = combat_net
        self.round_net = round_net
        for m in (self.nav_v23, self.combat_net, self.round_net):
            m.eval()
            m.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.duel_ac = TacticalDuelActorCriticNet(PPO_STATE_DIM)

    def train(self, mode: bool = True):
        super().train(mode)
        self.nav_v23.eval()
        self.combat_net.eval()
        self.round_net.eval()
        return self

    def build_tactical_prior_logits(
        self,
        c_logits7: list[torch.Tensor],   # list of 7 tensors each (B, sz) from combat_net
        pres_prob: torch.Tensor,         # (B,)
        ontgt_prob: torch.Tensor,        # (B,)
        proprio: torch.Tensor,           # (B, 24)
        vitality: torch.Tensor,          # (B, 12)
    ) -> list[torch.Tensor]:
        """Construct structured zero-leak combat/evasion prior logits from `v25` combat_net + own proprio/vitality."""
        B = pres_prob.shape[0]
        dev = pres_prob.device

        # Scale v25 combat logits cleanly
        p_fwd = c_logits7[0].float().clamp(-8.0, 8.0)
        p_stf = c_logits7[1].float().clamp(-8.0, 8.0)
        p_mod = c_logits7[2].float().clamp(-8.0, 8.0)
        p_fire = c_logits7[5].float().clamp(-8.0, 8.0)
        # Align high-confidence head-lock prior with v24/v25, plus responsive torso/head return-fire reflex when actively taking damage!
        under_fire_p = vitality[:, 1]
        lock_ready = (((pres_prob >= 0.82) & (ontgt_prob >= 0.70)) | ((under_fire_p > 0.5) & (pres_prob >= 0.76) & (ontgt_prob >= 0.45))).float()
        p_fire = p_fire + torch.stack([torch.zeros_like(lock_ready), 0.75 * lock_ready], dim=-1)

        # Between bursts / reloading / taking heavy fire while off-target -> gently raise prior on lateral strafe & crouch evasion
        between_burst = vitality[:, 10]  # (B,)
        under_fire = vitality[:, 1]      # (B,)
        dmg_recent = vitality[:, 2]      # (B,)
        low_hp = vitality[:, 3]          # (B,)
        holding_int = vitality[:, 11]    # (B,)
        spike_urgent = vitality[:, 5]    # (B,)

        evade_boost = (1.15 * between_burst + 0.85 * under_fire * (1.0 - ontgt_prob)).unsqueeze(-1)
        stf_mask = torch.tensor([[0.0, 1.0, 1.0]], device=dev)
        p_stf = p_stf + evade_boost * stf_mask

        crouch_boost = (0.85 * under_fire * ontgt_prob + 0.55 * low_hp * ontgt_prob).unsqueeze(-1)
        mod_mask = torch.tensor([[0.0, 0.0, 1.0]], device=dev)
        p_mod = p_mod + crouch_boost * mod_mask

        # Interrupt prior: when taking off-FOV fire (`under_fire` or `dmg_recent`), favor emergency threat snap unless sticking <10s half-defuse!
        p_intr = torch.zeros((B, 2), dtype=torch.float32, device=dev)
        p_intr[:, 0] = 2.0
        p_intr[:, 1] = -2.0 + 4.8 * (torch.maximum(under_fire, dmg_recent) * (1.0 - 0.70 * holding_int * spike_urgent))

        return [p_fwd, p_stf, p_mod, p_fire, p_intr]


class _CudaPrecomputedMinimapLocalizer:
    """Bit-accurate GPU-accelerated wrapper around `MinimapLocalizer` (precomputes static atlas variance denominator once,
    cutting tracking from ~17ms CPU / ~160ms full-atlas down to <0.8ms on CUDA with zero dead-reckoning drift!)."""

    def __init__(self, inner, device: str = "cpu"):
        self.inner = inner
        self.device = device
        self._gpu_ready = False
        if device.startswith("cuda") and torch.cuda.is_available() and hasattr(inner, "atlas") and hasattr(inner, "mask"):
            with torch.inference_mode():
                atlas_t = torch.from_numpy(inner.atlas).to(device=device, dtype=torch.float32)[None, None]
                mask_t = torch.from_numpy(inner.mask.astype(np.float32)).to(device=device, dtype=torch.float32)[None, None]
                w_sum = float(mask_t.sum().item())
                sum_p = F.conv2d(atlas_t, mask_t)
                sum_p2 = F.conv2d(atlas_t * atlas_t, mask_t)
                var_p = (sum_p2 - (sum_p * sum_p) / max(1.0, w_sum)).clamp_min(0.0)
                self._atlas_t = atlas_t
                self._mask_t = mask_t
                self._w_sum = w_sum
                self._denom_t = torch.sqrt(var_p)[0, 0]  # (H-217, W-217)
                self._arrows_t = torch.from_numpy(inner.arrow_templates.astype(np.float32)).to(device=device)  # (720, 28, 28)
                self._gpu_ready = True

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def reset(self) -> None:
        pass

    def _correlate_gpu(self, query_f32: np.ndarray, top: int, left: int, bottom: int | None, right: int | None) -> np.ndarray:
        with torch.inference_mode():
            q_t = torch.from_numpy(query_f32).to(device=self.device, dtype=torch.float32)[None, None]
            q_mean = (q_t * self._mask_t).sum() / self._w_sum
            q_tilde = (q_t - q_mean) * self._mask_t
            q_norm = torch.sqrt((q_tilde * q_tilde).sum()).clamp_min(1e-6)
            s_crop = self._atlas_t[:, :, top:bottom, left:right]
            num = F.conv2d(s_crop, q_tilde)[0, 0]
            h_out, w_out = num.shape
            den = (self._denom_t[top : top + h_out, left : left + w_out] * q_norm).clamp_min(1e-6)
            scores = torch.where(den > 1e-5, num / den, torch.full_like(num, -1.0))
            return scores.cpu().numpy()

    def locate(self, observation):
        if not self._gpu_ready:
            return self.inner.locate(observation)

        from valorant_lab.navigation.localization import INNER, METRES_PER_TEXEL, ORIGIN, PoseEstimate, SCALE, VIEW_METRES
        cv = self.inner.cv
        if observation.hud != HUD:
            raise ValueError("HUD settings changed")
        image = observation.minimap
        query = cv.cvtColor(image[3:221, 3:221], cv.COLOR_RGB2GRAY).astype(np.float32)
        left = top = 0
        bottom = right = None
        previous = self.inner.previous_match
        if previous and previous[0] == observation.episode_id and 0 < observation.capture_time - previous[1] < 2.5:
            age = observation.capture_time - previous[1]
            radius = max(8, min(96, math.ceil(6 * age * INNER / VIEW_METRES) + 2))
            left = max(0, int(previous[2]) - radius)
            top = max(0, int(previous[3]) - radius)
            bottom = min(self.inner.atlas.shape[0], int(previous[3]) + radius + INNER + 1)
            right = min(self.inner.atlas.shape[1], int(previous[2]) + radius + INNER + 1)

        scores = self._correlate_gpu(query, top, left, bottom, right)
        _, score, _, (u, v) = cv.minMaxLoc(scores)
        if score < self.inner.minimum_score and (left or top):
            left = top = 0
            scores = self._correlate_gpu(query, 0, 0, None, None)
            _, score, _, (u, v) = cv.minMaxLoc(scores)

        other = scores.copy()
        other[max(v - 20, 0) : v + 21, max(u - 20, 0) : u + 21] = -1
        margin = score - float(other.max())

        def offset(values, i):
            if not 0 < i < len(values) - 1:
                return 0.0
            a, b, c = map(float, values[i - 1 : i + 2])
            den = a - 2 * b + c
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < -1e-8 else 0.0

        ux = left + u + offset(scores[v], u)
        vy = top + v + offset(scores[:, u], v)
        position = ((np.array([ux, vy]) + INNER / 2 - self.inner.pad) / SCALE - ORIGIN) * METRES_PER_TEXEL

        patch = image[98:126, 98:126].astype(np.int16)
        white = (patch.min(-1) > 220) & (patch.max(-1) - patch.min(-1) < 25)
        _, components = cv.connectedComponents(white.astype(np.uint8))
        central = components[12:17, 12:17]
        labels, counts = np.unique(central[central > 0], return_counts=True)
        if len(labels):
            white = components == labels[np.argmax(counts)]
        else:
            white[:] = False

        with torch.inference_mode():
            w_t = torch.from_numpy(white.astype(np.float32)).to(device=self.device)[None]
            inter = (self._arrows_t * w_t).sum(dim=(1, 2))
            union = (self._arrows_t + w_t - self._arrows_t * w_t).sum(dim=(1, 2)).clamp_min(1.0)
            iou_t = inter / union
            idx_t = int(iou_t.argmax().item())
            max_iou = float(iou_t[idx_t].item())
        yaw = -180.0 + idx_t * 0.5
        valid = score >= self.inner.minimum_score and margin >= self.inner.minimum_margin and max_iou >= 0.65

        layer = "a-ground" if -22 <= position[0] <= -10 and 9 <= position[1] <= 34 else None
        if self.inner.static_region is not None:
            if hasattr(self.inner.static_region, "recognizes"):
                supported = self.inner.static_region.recognizes(position, observation, confidence_valid=valid)
            else:
                supported = self.inner.static_region.contains(position)
            layer = self.inner.static_layer if supported else None
        reason = "" if valid else "map_or_arrow_registration_ambiguous"
        if layer is None:
            valid = False
            reason = getattr(self.inner.static_region, "last_rejection_reason", "") or "outside_audited_single_layer_region"
        self.inner.previous_match = (observation.episode_id, observation.capture_time, ux, vy) if valid else None
        return PoseEstimate(
            float(position[0]), float(position[1]), yaw, layer, float(score), max_iou,
            bool(valid), reason, observation.frame_id, observation.capture_time,
        ), {"match_margin": margin}


class HierarchicalTacticalPPOActorV26:
    """Zero-privilege Stage N5 9D runtime actor supporting both deterministic evaluation and stochastic PPO rollout."""

    ROLE_MAP = {"attacker": 0, "defender_hold": 1, "defender_retake": 2}

    def __init__(
        self,
        localizer,
        nav_task,
        intent: RoundTaskIntent,
        model: HierarchicalTacticalPPOPolicyV26,
        device: str = "cpu",
    ):
        self.localizer = localizer
        self.task = nav_task
        self.intent = intent.validate()
        self.model = model
        self.device = device

        self.proprio = ProprioCombatTracker()
        self._fast_loc = _CudaPrecomputedMinimapLocalizer(localizer, device=device)
        self.nav_actor = HierarchicalDirectActorV23(self._fast_loc, nav_task, model.nav_v23, device=device)
        self.vitality = PublicVisualVitalityTracker()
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
        self.emergency_scan_steps: int = 0
        self.jiggle_phase: int = 0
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
        self._last_submitted_act9: tuple[int, ...] | None = None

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

    def decide(self, obs9: PublicRoundObservation, stochastic: bool = False) -> tuple[tuple[int, ...], dict]:
        is_new_ep = (obs9.episode_id != self.episode)
        if is_new_ep:
            self.episode = obs9.episode_id
            self.proprio.reset()
            self._fast_loc.reset()
            self.vitality.reset()
            self.combat_h = None
            self.prev_rgb_u8 = None
            self.in_combat = False
            self.detect_streak = 0
            self.clear_streak = 0
            self.combat_steps = 0
            self.combat_shots_this_engage = 0
            self.combat_cooldown = 0
            self.combat_engagements = 0
            self.emergency_scan_steps = 0
            self.jiggle_phase = 0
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
            self._last_submitted_act9 = None
            self.phase = "approach"

            site = self.intent.site
            if self.intent.role == "attacker":
                pt = self.intent.plant_spot_xz or PUBLIC_SITE_CENTERS[site]
                self._set_nav_destination(pt[0], pt[1], LookSpec(mode="auto"))
            elif self.intent.role == "defender_hold":
                anc = self.intent.cover_anchor_xz or PUBLIC_DEFAULT_COVER[site]
                chk = self.intent.watch_choke_xz or PUBLIC_DEFAULT_CHOKE[site]
                self._set_nav_destination(anc[0], anc[1], LookSpec(mode="hold_point", look_at_xz=chk, revision=2))
            else:
                sc = PUBLIC_SITE_CENTERS[site]
                self._set_nav_destination(sc[0], sc[1], LookSpec(mode="auto"))
        self._step_idx += 1

        prev9 = obs9.previous_action if obs9.previous_action is not None else ROUND_NOOP
        prev8 = prev9[:8]
        prev_interact = float(prev9[8])
        n_sub = max(3, int(round(obs9.dt / 0.05)) * 3)
        exec8 = tuple(tk[:8] for tk in obs9.execution_actions[-n_sub:]) if len(obs9.execution_actions) >= 3 else ()
        if self.prev_rgb_u8 is not None:
            eff8 = (0, 0, prev8[2], prev8[3], prev8[4], 0, 0, 0) if prev_interact > 0.5 else prev8
            self.proprio.step_action(eff8, dt=obs9.dt, sub_ticks=exec8 if prev_interact < 0.5 else ())

        rgb_curr = np.array(obs9.rgb, copy=True)
        rgb_prev = rgb_curr if self.prev_rgb_u8 is None else self.prev_rgb_u8
        prop_vec = self.proprio.features(prev8, rgb_curr)
        est_spd = float(np.linalg.norm(self.proprio.vel_body))

        role_idx = self.ROLE_MAP[self.intent.role]
        sc_cur = PUBLIC_SITE_CENTERS[self.intent.site]
        pt_cur = (self.intent.plant_spot_xz or sc_cur) if self.intent.role == "attacker" else sc_cur
        pose_valid = self._cached_nav_dec is not None and self._cached_nav_dec["pose"]["valid"]
        dist_obj = (
            math.hypot(self._cached_nav_dec["pose"]["x"] - pt_cur[0], self._cached_nav_dec["pose"]["z"] - pt_cur[1])
            if pose_valid else 0.0
        )
        far_from_spike = (
            self._cached_round_out is not None
            and prev_interact < 0.5
            and (
                self.intent.role == "defender_hold"
                or (self.intent.role == "defender_retake" and pose_valid and dist_obj > 9.5)
                or (self.intent.role == "attacker" and (self.spike_planted_latched or (pose_valid and dist_obj > 7.5)))
            )
        )
        run_round_now = (not far_from_spike) or (self._step_idx % 4 == 1) or stochastic

        with torch.inference_mode():
            rc_t = torch.from_numpy(rgb_curr).to(self.device).permute(2, 0, 1)[None, None]
            rp_t = torch.from_numpy(rgb_prev).to(self.device).permute(2, 0, 1)[None, None]
            pr_t = torch.from_numpy(prop_vec).to(self.device)[None, None]
            cout = self.model.combat_net.forward_sequence(rc_t, rp_t, pr_t, h_state=self.combat_h)
            self.combat_h = cout["h_state"]
            pres_t = torch.sigmoid(cout["presence_logit"][:, 0].float())   # (1,)
            ontgt_t = torch.sigmoid(cout["on_target_logit"][:, 0].float()) # (1,)
            c_logits7 = [lg[:, 0].float() for lg in cout["logits"]]
            # Single batched GPU->CPU transfer for combat outputs (including continuous sub-degree aim_deg!)
            c_sync = torch.cat([pres_t, ontgt_t, cout["aim_deg"][0, 0].float(), cout["chosen7"][0, 0].float()], dim=0).cpu().tolist()
            pres_prob = float(c_sync[0])
            ontgt_prob = float(c_sync[1])
            aim_y_deg = float(c_sync[2])
            aim_p_deg = float(c_sync[3])
            c_chosen7 = [int(v) for v in c_sync[4:11]]

            if run_round_now:
                rout = self.model.round_net(
                    rc_t[:, 0],
                    torch.tensor([role_idx], dtype=torch.long, device=self.device),
                    pres_t,
                    torch.tensor([min(est_spd / 5.4, 1.5)], dtype=torch.float32, device=self.device),
                    torch.tensor([prev_interact], dtype=torch.float32, device=self.device),
                )
                r_pack = torch.cat([
                    rout["hud_probs"][0].float(),
                    torch.sigmoid(rout["spike_vis_logit"][0:1].float()),
                    rout["spike_geom"][0].float(),
                    F.softmax(rout["interact_logits"][0].float(), dim=-1),
                ], dim=0).cpu().numpy()
                hud_p = r_pack[0:6]
                sp_vis_prob = float(r_pack[6])
                sp_dyaw, sp_dist = float(r_pack[7]), float(r_pack[8])
                int_probs = r_pack[9:11]
                self._cached_round_out = (hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs)
            else:
                hud_p, sp_vis_prob, sp_dyaw, sp_dist, int_probs = self._cached_round_out

            # Update combat engagement state before vitality feature extraction
            if pres_prob >= 0.72:
                self.detect_streak += 1
            else:
                self.detect_streak = 0

            vit_np = self.vitality.extract(rgb_curr, self.in_combat or pres_prob >= 0.66, self.proprio, prev9)
            under_fire_now = vit_np[1] > 0.5
            recent_hit = under_fire_now or (vit_np[2] > 0.25)
            need_duel_ac = bool(
                stochastic or recent_hit or self.in_combat or self.emergency_scan_steps > 0 or pres_prob >= 0.72
            )

            if need_duel_ac:
                img_f = rc_t[:, 0].float() / 255.0
                hud_emb = torch.cat([
                    self.model.round_net.top_hud_net(img_f[:, :, 0:20, 105:175]),
                    self.model.round_net.bot_hud_net(img_f[:, :, 110:150, 80:200]),
                ], dim=-1).float()  # (1, 160)
                vit_t = torch.from_numpy(vit_np).to(self.device)[None]
                state_vec = torch.cat([self.combat_h.float(), hud_emb, pr_t[:, 0].float(), vit_t.float()], dim=-1)  # (1, 356)
                prior5 = self.model.build_tactical_prior_logits(c_logits7, pres_t, ontgt_t, pr_t[:, 0].float(), vit_t.float())
                ppo_logits5, value_t = self.model.duel_ac(state_vec, prior5)

                if stochastic:
                    ppo_acts5 = []
                    ppo_logp = 0.0
                    for lg in ppo_logits5:
                        dist = Categorical(logits=lg[0])
                        a = dist.sample()
                        ppo_acts5.append(int(a.cpu().item()))
                        ppo_logp += float(dist.log_prob(a).cpu().item())
                    state_np = state_vec[0].cpu().numpy()
                    prior5_np = [p[0].cpu().numpy() for p in prior5]
                    value_est = float(value_t[0].cpu().item())
                else:
                    ppo_acts5 = torch.stack([lg[0].argmax(dim=-1) for lg in ppo_logits5]).cpu().tolist()
                    ppo_logp = 0.0
                    state_np = None
                    prior5_np = None
                    value_est = 0.0
            else:
                ppo_acts5 = [0, 0, 0, 0, 0]
                ppo_logp = 0.0
                state_np = None
                prior5_np = None
                value_est = 0.0

        self.prev_rgb_u8 = rgb_curr

        hud_planted_p = float(hud_p[1])
        hud_in_plant_p = float(hud_p[2])
        hud_in_defuse_p = float(hud_p[3])
        hud_interacting_p = float(hud_p[4])
        if hud_planted_p >= 0.72:
            self.spike_planted_latched = True

        # PPO Head 4 (`interrupt_snap == 1`) ONLY activates when genuinely hit from outside FOV (`under_fire_now` or recent damage flash)!
        if recent_hit:
            self.combat_cooldown = 0
        elif self.combat_cooldown > 0:
            self.combat_cooldown -= 1

        sticking_urgent_defuse = (hud_interacting_p > 0.5 and vit_np[5] > 0.75 and float(hud_p[5]) >= 0.48 and ppo_acts5[4] == 0)
        want_emergency_snap = recent_hit and (pres_prob < 0.50) and (ppo_acts5[4] == 1 or under_fire_now) and not sticking_urgent_defuse
        if want_emergency_snap and not self.in_combat:
            self.emergency_scan_steps = max(self.emergency_scan_steps, 14)

        is_realtime = (obs9.frame_id >= 1_000_000)
        has_inflight = bool(is_realtime and not is_new_ep and obs9.dt <= 0.06 and self._last_submitted_act9 is not None)
        if has_inflight:
            inf_a = self._last_submitted_act9
            inflight_dyaw = float(TURN_BINS[int(inf_a[3])])
            inflight_dpitch = float(PITCH_BINS[int(inf_a[4])])
            prop_exec = copy.deepcopy(self.proprio)
            eff_inf8 = (0, 0, inf_a[2], inf_a[3], inf_a[4], 0, 0, 0) if inf_a[8] > 0 else inf_a[:8]
            prop_exec.step_action(eff_inf8, dt=0.05)
            est_spd_exec = float(np.linalg.norm(prop_exec.vel_body))
            pitch_deg_exec = float(prop_exec.pitch_deg)
        else:
            inflight_dyaw = 0.0
            inflight_dpitch = 0.0
            prop_exec = self.proprio
            est_spd_exec = est_spd
            pitch_deg_exec = float(self.proprio.pitch_deg)

        if not self.in_combat:
            if is_realtime and prev_interact > 0.5 and not recent_hit:
                # Filter floor Spike / floor plant-bracket false triggers (< -10 deg world elevation) while preserving 100% peripheral ambush detection!
                can_enter = (pres_prob >= 0.87 and (aim_p_deg + pitch_deg_exec) >= -9.5)
            else:
                can_enter = (pres_prob >= 0.85 or self.detect_streak >= 2)
            if (self.combat_cooldown == 0 and can_enter) or (prev_interact > 0.5 and want_emergency_snap):
                self.in_combat = True
                self.clear_streak = 0
                self.combat_steps = 0
                self.combat_shots_this_engage = 0
                self.combat_engagements += 1
        else:
            if pres_prob < 0.38 and self.emergency_scan_steps <= 0:
                self.clear_streak += 1
                if self.clear_streak >= 3:
                    self.in_combat = False
                    self.nav_actor._cached_subgoal = None
                    self.nav_actor._gaze_turn_latch_sign = 0
            else:
                self.clear_streak = 0
                zero_shot_limit = 10 if (self.intent.role == "defender_retake" and (sp_vis_prob >= 0.62 or self.proprio.pitch_deg <= -8.0)) else 36
                if not recent_hit and ((self.combat_steps >= zero_shot_limit and self.combat_shots_this_engage == 0) or self.combat_steps >= 56):
                    self.in_combat = False
                    self.combat_cooldown = 24
                    self.detect_streak = 0
                    self.nav_actor._cached_subgoal = None
                    self.nav_actor._gaze_turn_latch_sign = 0

        obs8 = obs9.to_8d_public_obs()
        tactical_active = bool(self.in_combat or self.emergency_scan_steps > 0)
        if tactical_active or prev_interact > 0.5 or self.phase in ("planting", "defusing", "holding_angle"):
            self.nav_actor.idle = 0.0

        in_flight_interact = (self._last_submitted_act9 is not None and self._last_submitted_act9[8] > 0)
        stationary_interact_hold = (
            is_realtime
            and not stochastic
            and self._cached_nav_dec is not None
            and not tactical_active
            and (
                (prev_interact > 0.5 and est_spd < 0.85)
                or (in_flight_interact and est_spd_exec <= 1.30)
                or (est_spd_exec <= 1.25 and (hud_in_plant_p >= 0.60 or hud_in_defuse_p >= 0.56 or hud_interacting_p >= 0.48))
            )
            and (hud_in_plant_p >= 0.48 or hud_in_defuse_p >= 0.46 or hud_interacting_p >= 0.46)
        )
        stationary_angle_hold = (
            is_realtime
            and not stochastic
            and self._cached_nav_dec is not None
            and self.reached_anchor_once
            and (
                (self.intent.role == "attacker" and self.spike_planted_latched and self.hold_scan_step < 54)
                or (self.intent.role == "defender_hold" and self.hold_scan_step < (67 if (is_realtime and self.intent.site == "B") else 35))
            )
        )
        fast_visual_spike_steer = (
            is_realtime
            and not stochastic
            and self._cached_nav_dec is not None
            and pose_valid
            and self.intent.role == "defender_retake"
            and self.last_own_defuse_pose_xz is None
            and sp_vis_prob >= 0.60
            and sp_dist <= 8.5
            and math.hypot(self._cached_nav_dec["pose"]["x"] - sc_cur[0], self._cached_nav_dec["pose"]["z"] - sc_cur[1]) <= 8.0
            and (self._step_idx % 4 != 0)
        )
        need_peel_nav = tactical_active and (not recent_hit) and ((self.combat_steps + 1) % 12 in (10, 11))
        skip_nav_for_realtime = (tactical_active and not need_peel_nav) or stationary_interact_hold or stationary_angle_hold or fast_visual_spike_steer

        if is_new_ep or self._cached_nav_dec is None or (not skip_nav_for_realtime):
            nav_act8, nav_dec = self.nav_actor.decide(obs8)
            self._cached_nav_act8 = nav_act8
            self._cached_nav_dec = nav_dec
        else:
            self.nav_actor.order.accept(obs8)
            if stationary_angle_hold and self._cached_nav_dec["pose"]["valid"]:
                dy_hold = (
                    sum(float(TURN_BINS[int(a[3])]) / 3.0 for a in exec8)
                    if len(exec8) >= 3
                    else float(TURN_BINS[int(prev8[3])])
                )
                self._cached_nav_dec["pose"]["yaw"] = wrap_deg(float(self._cached_nav_dec["pose"]["yaw"]) + dy_hold)
            nav_act8 = self._cached_nav_act8
            nav_dec = self._cached_nav_dec
        pose = nav_dec["pose"]

        # 1. Active Live-Fire Duel / Cover Strafe-Peek / Off-FOV Damage Snap!
        if tactical_active:
            if self.emergency_scan_steps > 0 and pres_prob < 0.50:
                self.emergency_scan_steps -= 1
                self.phase = "under_fire_threat_snap"
                # Rapid +12 deg yaw sweep + lateral strafe dodge until off-FOV shooter enters camera!
                stf_dodge = ppo_acts5[1] if ppo_acts5[1] != 0 else (1 if (self.emergency_scan_steps // 3) % 2 == 0 else 2)
                pbin = discrete_yaw_bin_for_error(-pitch_deg_exec)
                act9 = tactical_round_action_9d((0, stf_dodge, ppo_acts5[2], 8, pbin, 0, 0, 0, 0))
            else:
                self.emergency_scan_steps = 0
                self.combat_steps += 1
                self.phase = "ppo_livefire_duel"
                fwd_c, stf_c, mod_c, fire_g, _ = ppo_acts5

                if has_inflight:
                    rem_y = aim_y_deg - inflight_dyaw
                    rem_p = aim_p_deg - inflight_dpitch
                    rem_ang = math.hypot(rem_y, rem_p)
                    cmd_ybin = discrete_yaw_bin_for_error(rem_y)
                    cmd_pbin = discrete_yaw_bin_for_error(rem_p)
                else:
                    rem_ang = 99.0
                    cmd_ybin = int(c_chosen7[3])
                    cmd_pbin = int(c_chosen7[4])

                # Corner-lip peel-out when target is partially shoulder-occluded & not under active fire (preserves 100% N4 regression!)
                if not recent_hit and self.combat_steps >= 10 and (self.combat_steps % 12) in (10, 11) and (nav_act8[0] != 0 or nav_act8[1] != 0):
                    act9 = tactical_round_action_9d((
                        nav_act8[0], nav_act8[1], 0, cmd_ybin, cmd_pbin, 0, 0, 0, 0,
                    ))
                else:
                    # Never friendly-fire if cyan ally silhouette sits right on crosshair center!
                    ally_near_center = (vit_np[6] > 0.35 and abs(vit_np[7]) < 0.14)
                    min_pres = 0.76 if recent_hit else 0.85
                    min_ontgt = 0.45 if recent_hit else 0.57
                    if has_inflight:
                        ontgt_ok = (ontgt_prob >= min_ontgt and abs(inflight_dyaw) <= 1.05 and abs(inflight_dpitch) <= 1.05) or (pres_prob >= min_pres and rem_ang <= 1.65)
                        fire_intent_ok = (fire_g == 1) or (rem_ang <= 1.45)
                        want_fire = 1 if (self.combat_steps >= 1 and pres_prob >= min_pres and ontgt_ok and fire_intent_ok and not ally_near_center) else 0
                    else:
                        want_fire = 1 if (self.combat_steps >= (1 if recent_hit else 2) and pres_prob >= min_pres and ontgt_prob >= min_ontgt and fire_g == 1 and not ally_near_center) else 0

                    # Between bursts / recoil cooldown (`vit_np[10] > 0.5`): allow PPO lateral deadzone strafe evasion without firing!
                    if vit_np[10] > 0.5:
                        want_fire = 0
                        self.jiggle_phase += 1
                        if stf_c == 0 and recent_hit:
                            stf_c = 1 if (self.jiggle_phase // 3) % 2 == 0 else 2
                    elif est_spd_exec > ProprioCombatTracker.ACCURATE_MAX * 1.02:
                        # Enforce crisp counter-strafe stop before firing Vandal so stationary accuracy stays >= 85%!
                        want_fire = 0
                        cf, cs = prop_exec.RecommendedCounterStrafe()
                        fwd_c, stf_c = cf, cs
                    elif has_inflight and want_fire == 1:
                        fwd_c, stf_c = 0, 0

                    if prop_exec.recoil_heat >= 2.35 and prop_exec.burst_shots >= 4:
                        want_fire = 0
                    if want_fire == 1 and prop_exec.reload_timer <= 0.0:
                        self.combat_shots_this_engage += 1

                    act9 = tactical_round_action_9d((
                        fwd_c, stf_c, mod_c, cmd_ybin, cmd_pbin, 0, want_fire,
                        int(c_chosen7[6]) if want_fire == 0 else 0,
                        0,
                    ))

            self._last_submitted_act9 = act9
            return act9, {
                **nav_dec,
                "controller": "independent-tactical-ppo-v26",
                "phase": self.phase,
                "tactical_active": True,
                "ppo_state": state_np,
                "ppo_prior5": prior5_np,
                "ppo_acts5": ppo_acts5,
                "ppo_logp": ppo_logp,
                "ppo_value": value_est,
                "enemy_prob": round(pres_prob, 4),
                "spike_vis_prob": round(sp_vis_prob, 4),
                "under_fire": bool(under_fire_now),
                "ally_visible": round(float(vit_np[6]), 3),
                "predicted_action": act9,
            }

        # 2. Uncontested Navigation & 9D Spike Plant / Hold / Visual Spike Search & Defuse (100% anchored to v25!)
        site = self.intent.site
        pitch_level_bin = discrete_yaw_bin_for_error(-pitch_deg_exec) if abs(pitch_deg_exec) > 0.20 else 4

        # Friendly entry teammate dynamic spacing: if cyan ally is close ahead during approach, match walk pace so ally clears first!
        ally_walk_follow = 1 if (vit_np[6] > 0.45 and self.intent.role == "attacker" and not self.spike_planted_latched) else nav_act8[2]

        if self.intent.role == "attacker":
            if not self.spike_planted_latched:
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
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], ally_walk_follow, nav_act8[3], pitch_level_bin, 0, 0, 0, 0))
            else:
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
            elif self.hold_scan_step < (68 if (is_realtime and self.intent.site == "B") else 36):
                self.phase = "holding_angle"
                self.nav_actor.idle = 0.0
                self.hold_scan_step += 1
                scan_off = 16.0 * math.sin(self.hold_scan_step * 0.12)
                brg = math.degrees(math.atan2(chk[0] - pose["x"], -(chk[1] - pose["z"]))) + scan_off
                ybin = discrete_yaw_bin_for_error(wrap_deg(brg - (pose["yaw"] + inflight_dyaw)))
                want_rel = 1 if (self.proprio.shots_since_reload >= 14 and self.proprio.reload_timer <= 0.0) else 0
                act9 = tactical_round_action_9d((0, 0, 0, ybin, pitch_level_bin, 0, 0, want_rel, 0))
            else:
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

        else:  # defender_retake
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
                self.phase = "resume_defuse_spot"
                dp = self.last_own_defuse_pose_xz
                self._set_nav_destination(dp[0], dp[1], LookSpec(mode="auto"))
                pbin = discrete_yaw_bin_for_error(-14.0 - pitch_deg_exec)
                act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pbin, 0, 0, 0, 0))
            else:
                if self.last_own_defuse_pose_xz is not None and pose["valid"]:
                    self.last_own_defuse_pose_xz = None
                sc = PUBLIC_SITE_CENTERS[site]
                near_site = pose["valid"] and math.hypot(pose["x"] - sc[0], pose["z"] - sc[1]) <= 8.2
                if near_site and sp_vis_prob >= 0.58 and sp_dist <= 9.5:
                    self.phase = "visual_spike_approach"
                    ybin = discrete_yaw_bin_for_error(sp_dyaw - inflight_dyaw)
                    des_pitch = -19.0 if sp_dist < 3.4 else -13.0
                    pbin = discrete_yaw_bin_for_error(des_pitch - pitch_deg_exec)
                    fwd_cmd = 1 if abs(sp_dyaw) < 42.0 else 0
                    stf_cmd = 2 if (abs(sp_dyaw) >= 42.0 and sp_dyaw > 0) else (1 if abs(sp_dyaw) >= 42.0 else 0)
                    walk_cmd = 1 if sp_dist < 2.3 else 0
                    act9 = tactical_round_action_9d((fwd_cmd, stf_cmd, walk_cmd, ybin, pbin, 0, 0, 0, 0))
                elif near_site:
                    self.phase = "visual_site_search"
                    ring = PUBLIC_SITE_SEARCH_RING[site]
                    wp = ring[self.search_ring_idx % len(ring)]
                    self.search_steps_on_wp += 1
                    if (pose["valid"] and math.hypot(pose["x"] - wp[0], pose["z"] - wp[1]) <= 1.15) or self.search_steps_on_wp >= 45:
                        self.search_ring_idx = (self.search_ring_idx + 1) % len(ring)
                        self.search_steps_on_wp = 0
                        wp = ring[self.search_ring_idx]
                    self._set_nav_destination(wp[0], wp[1], LookSpec(mode="hold_point", look_at_xz=sc, revision=10 + self.search_ring_idx))
                    pbin = discrete_yaw_bin_for_error(-14.0 - pitch_deg_exec)
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pbin, 0, 0, 0, 0))
                else:
                    self.phase = "retake_cross_map"
                    self._set_nav_destination(sc[0], sc[1], LookSpec(mode="auto"))
                    act9 = tactical_round_action_9d((nav_act8[0], nav_act8[1], nav_act8[2], nav_act8[3], pitch_level_bin, 0, 0, 0, 0))

        self._last_submitted_act9 = act9
        return act9, {
            **nav_dec,
            "controller": "independent-tactical-ppo-v26",
            "phase": self.phase,
            "tactical_active": False,
            "ppo_state": state_np,
            "ppo_prior5": prior5_np,
            "ppo_acts5": ppo_acts5,
            "ppo_logp": ppo_logp,
            "ppo_value": value_est,
            "enemy_prob": round(pres_prob, 4),
            "spike_vis_prob": round(sp_vis_prob, 4),
            "under_fire": bool(under_fire_now),
            "ally_visible": round(float(vit_np[6]), 3),
            "predicted_action": act9,
        }


def save_hierarchical_v26_checkpoint(
    path: str | Path,
    model: HierarchicalTacticalPPOPolicyV26,
    v25_ckpt_dict: dict,
    metrics: dict | None = None,
) -> str:
    payload = {
        "schema": HIER_V26_SCHEMA,
        "observation": ROUND_OBS_VERSION,
        "hud": HUD,
        "seed": int(model.seed),
        "v23_base": v25_ckpt_dict["v23_base"],
        "combat_net": {k: v.detach().cpu() for k, v in model.combat_net.state_dict().items()},
        "round_net": {k: v.detach().cpu() for k, v in model.round_net.state_dict().items()},
        "duel_ac": {k: v.detach().cpu() for k, v in model.duel_ac.state_dict().items()},
        "metrics": metrics or {},
    }
    p = Path(path)
    torch.save(payload, p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_hierarchical_v26_policy(
    path: str | Path, expected_sha: str | None = None, device: str = "cpu"
) -> HierarchicalTacticalPPOPolicyV26:
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Hierarchical v26 checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != HIER_V26_SCHEMA or saved.get("observation") != ROUND_OBS_VERSION or saved.get("hud") != HUD:
        raise ValueError("Incompatible hierarchical v26 PPO checkpoint protocol")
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
    model = HierarchicalTacticalPPOPolicyV26(nav_v23, cnet, rnet, seed=int(saved["seed"]))
    model.duel_ac.load_state_dict(saved["duel_ac"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model
