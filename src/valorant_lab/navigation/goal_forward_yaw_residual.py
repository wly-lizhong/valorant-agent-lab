"""Zero-init and orthogonal-composed decoupled approach-forward (head 0) and smooth-yaw (head 3) residuals (v20).

Supports:
- v20-v1..v3: decoupled dual-optimizer training of ApproachForwardGoalResidual (head 0) and
  SmoothYawGoalResidual (head 3) over 100%-frozen v16 R101;
- v20-v4 (COMPOSED_VERSION): 0-update provenance-verified orthogonal composition of verified R107
  localized near-goal ForwardGoalResidual ([0.465m, 0.850m], 9,091 params on head 0, free of
  train-055 0.77m stationary-turn braking) with verified R115 ymass-trust CorridorSmoothYawResidual
  (9,609 params on head 3, cap=1.5, <=0.530m arrival cutoff, 313.5deg old-train & 48/48 new-train)
  over their bit-for-bit identical frozen R101 v16 backbone.
No privileged truth, no route/waypoint hints, and no runtime action overrides.
"""
import copy
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

from .forward_goal_residual import (
     ForwardGoalResidual,
    GOAL_BASIS_SIZE,
    LOCALIZED_VERSION as V17_LOCALIZED_VERSION,
    public_near_goal_features,
)
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

V1_VERSION = 'public-approach-forward-and-smooth-yaw-residual-v1'
CORRIDOR_VERSION = 'public-approach-forward-and-corridor-smooth-yaw-v2'
TRUST_CORRIDOR_VERSION = 'public-approach-forward-and-r101-trust-smooth-yaw-v3'
COMPOSED_VERSION = 'orthogonal-r107-forward-r115-smooth-yaw-v4'
R54_CALIBRATED_HEAD3_VERSION = 'public-clean-approach-forward-and-r54-expert-kl-head3-v5'
CONVEX_GATE_HEAD3_VERSION = 'public-clean-approach-forward-and-convex-corridor-gate-head3-v6'
NONCRUISE_BOUNDED_GATE_VERSION = 'public-clean-approach-forward-and-noncruise-full-bounded-cruise-gate-v7'
P54_NOOP_MODULATED_GATE_VERSION = 'public-clean-nonterminal-forward-and-r54-noop-modulated-gate-v8'
DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION = 'public-clean-nonterminal-forward-and-deadlock-release-bounded-cruise-gate-v9'
DEADLOCK_NOOP_MODULATED_CLEAN_VERSION = 'public-clean-nonbraking-moving-kl-fwd-and-deadlock-r54-noop-gate-v10'
HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION = 'public-clean-moving-kl-fwd-and-hemisphere-stat-bounded-cruise-gate-v11'
INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION = 'public-inband-aligned-fwd-and-cruise-only-dual-deadlock-hemisphere-gate-v12'
SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION = 'public-soft-decel-free-inband-fwd-and-cruise-dual-deadlock-hemisphere-gate-v13'
INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION = 'public-soft-decel-free-fwd-and-inv-noop-cruise-antiphase-gate-v14'
BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION = 'public-soft-decel-free-fwd-and-bounded-cruise-antiphase-gate-v15'
STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION = 'public-stat-turn-protected-fwd-and-bounded-cruise-antiphase-gate-v16'
STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION = 'public-stat-turn-head0-and-straight-cruise-antiphase-gate-v17'
VERSION = STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
SUPPORTED_VERSIONS = (
    V1_VERSION,
    CORRIDOR_VERSION,
    TRUST_CORRIDOR_VERSION,
    COMPOSED_VERSION,
    R54_CALIBRATED_HEAD3_VERSION,
    CONVEX_GATE_HEAD3_VERSION,
    NONCRUISE_BOUNDED_GATE_VERSION,
    P54_NOOP_MODULATED_GATE_VERSION,
    DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
    DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
    HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
    INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
    SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
    INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
    BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
    STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
    STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
)
TRAINABLE_PREFIXES = ('forward_goal_residual.', 'yaw_goal_residual.')
V5_TRAINABLE_PREFIXES = ('forward_goal_residual.', 'state_action_residual.heads.3.')
V6_TRAINABLE_PREFIXES = ('forward_goal_residual.', 'corridor_yaw_gate.')
FWD_PARAMS_EXPECTED = 9091
YAW_V1_PARAMS_EXPECTED = 10345
YAW_CORRIDOR_PARAMS_EXPECTED = 9609
SAR_HEAD3_PARAMS_EXPECTED = 18569
CORRIDOR_GATE_PARAMS_EXPECTED = 9441
CORRIDOR_GATE_INIT_BIAS = -1.2
BOUNDED_CRUISE_GATE_INIT_BIAS = -2.0
BOUNDED_CRUISE_GATE_FLOOR = 0.45
YAW_PARAMS_EXPECTED = YAW_CORRIDOR_PARAMS_EXPECTED
LEGACY_YAW_CAP_LOGITS = 3.0
TRUST_YAW_CAP_LOGITS = 1.5
YAW_CAP_LOGITS = TRUST_YAW_CAP_LOGITS


def trainable_prefixes_for_v20(version):
    if version in (
        CONVEX_GATE_HEAD3_VERSION,
        NONCRUISE_BOUNDED_GATE_VERSION,
        P54_NOOP_MODULATED_GATE_VERSION,
        DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    ):
        return V6_TRAINABLE_PREFIXES
    if version == R54_CALIBRATED_HEAD3_VERSION:
        return V5_TRAINABLE_PREFIXES
    if version in (V1_VERSION, CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION, COMPOSED_VERSION):
        return TRAINABLE_PREFIXES
    raise ValueError('Unknown v20 version')


def yaw_cap_for_version(version):
    if version in (TRUST_CORRIDOR_VERSION, COMPOSED_VERSION):
        return TRUST_YAW_CAP_LOGITS
    if version in (V1_VERSION, CORRIDOR_VERSION):
        return LEGACY_YAW_CAP_LOGITS
    raise ValueError('Unknown v20 version')


def public_approach_forward_envelope(goals):
    """Smooth differentiable bandpass over [0.465m, 1.850m] visible distance."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    inner = torch.sigmoid((dist_m - 0.465) / 0.015)
    outer = torch.sigmoid((1.850 - dist_m) / 0.200)
    return (inner * outer)[..., None]


def public_corridor_yaw_envelope(goals):
    """Smooth inner arrival cutoff: <4% at <=0.482m inside goal circle, >99.9% for >=0.65m corridors."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    return torch.sigmoid((dist_m - 0.530) / 0.015)[..., None]


def public_forward_hemisphere_stat_support(goals):
    """Smooth support envelope over public cos(goal_angle)=goals[...,4] for stationary obstacle-escape vs rear-goal reorientation."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    return torch.sigmoid((goals[..., 4:5] + 0.35) / 0.05)


def compute_unaligned_same_side_stat_turn_head0_mask(model, fusion_z, previous_actions, goals, base0_r54_logits):
    """Protect active R54 stationary reorientation (prev0==0 & base0==0 & y54/y101 same turn side) outside (d<=1.35m, cos>=0.935) from premature 0->1 stepping."""
    if (fusion_z.shape[-1] != 256 or goals.shape[-1] != 16 or
            previous_actions.shape[-1] != 8 or base0_r54_logits.shape[-1] != 3 or
            fusion_z.shape[:-1] != goals.shape[:-1] or
            previous_actions.shape[:-1] != goals.shape[:-1] or
            base0_r54_logits.shape[:-1] != goals.shape[:-1]):
        raise ValueError('Aligned 256-dim fusion, 8-slot previous_actions, 16-dim goals, and 3-class base0_r54_logits required')
    with torch.no_grad():
        det_base0 = base0_r54_logits.detach()
        c0_z = torch.zeros(fusion_z.shape[:-1], dtype=torch.long, device=fusion_z.device)
        hf1 = torch.cat([fusion_z.detach(), model.condition[0](c0_z)], dim=-1)
        b1 = model.heads[1](hf1)
        c1_54 = b1.argmax(dim=-1)
        hf2_54 = torch.cat([hf1, model.condition[1](c1_54)], dim=-1)
        b2_54 = model.heads[2](hf2_54)
        if model.backward_residual is not None:
            b2_54 = b2_54 + model.backward_residual(2, hf2_54, c0_z)
        c2_54 = b2_54.argmax(dim=-1)
        hf3_54 = torch.cat([hf2_54, model.condition[2](c2_54)], dim=-1)
        b3_54 = model.heads[3](hf3_54)
        if model.backward_residual is not None:
            b3_54 = b3_54 + model.backward_residual(3, hf3_54, c0_z)
        y54 = b3_54.argmax(dim=-1)

        c1_101 = (b1 + model.state_action_residual(1, hf1, forward_choice=c0_z)).argmax(dim=-1)
        hf2_101 = torch.cat([hf1, model.condition[1](c1_101)], dim=-1)
        b2_101 = model.heads[2](hf2_101)
        if model.backward_residual is not None:
            b2_101 = b2_101 + model.backward_residual(2, hf2_101, c0_z)
        b2_101 = b2_101 + model.state_action_residual(2, hf2_101, forward_choice=c0_z)
        c2_101 = b2_101.argmax(dim=-1)
        hf3_101 = torch.cat([hf2_101, model.condition[2](c2_101)], dim=-1)
        b3_101 = model.heads[3](hf3_101)
        if model.backward_residual is not None:
            b3_101 = b3_101 + model.backward_residual(3, hf3_101, c0_z)
        b3_101 = b3_101 + model.state_action_residual(3, hf3_101, forward_choice=c0_z)
        y101 = b3_101.argmax(dim=-1)

        dist_m = goals[..., 2] * 25.0
        cos_g = goals[..., 4]
        same_side = ((y54 < 4) & (y101 < 4)) | ((y54 > 4) & (y101 > 4))
        return (
            (previous_actions[..., 0] == 0) &
            (det_base0.argmax(dim=-1) == 0) &
            same_side &
            ((cos_g < 0.935) | (dist_m > 1.350))
        )


class ApproachForwardGoalResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256 + GOAL_BASIS_SIZE, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fusion_z, goals):
        if fusion_z.shape[-1] != 256 or goals.shape[-1] != 16 or fusion_z.shape[:-1] != goals.shape[:-1]:
            raise ValueError('Aligned 256-dim fusion and 16-dim public goals required')
        g = public_near_goal_features(goals)
        delta = self.net(torch.cat([fusion_z, g], dim=-1))
        return delta * public_approach_forward_envelope(goals)


class SmoothYawGoalResidual(nn.Module):
    def __init__(self, *, corridor_safe=True, yaw_cap=TRUST_YAW_CAP_LOGITS):
        super().__init__()
        self.corridor_safe = bool(corridor_safe)
        self.yaw_cap = float(yaw_cap)
        if not 0.5 <= self.yaw_cap <= 3.0:
            raise ValueError('Bounded positive yaw_cap required')
        in_dim = (280 + 9 + 1) if self.corridor_safe else (280 + GOAL_BASIS_SIZE + 9)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 9),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, head3_features, goals, previous_yaw):
        if (head3_features.shape[-1] != 280 or goals.shape[-1] != 16 or
                head3_features.shape[:-1] != goals.shape[:-1] or
                previous_yaw.shape != goals.shape[:-1]):
            raise ValueError('Aligned 280-dim head3 features, 16-dim goals, and previous_yaw required')
        prev_oh = F.one_hot(previous_yaw.long().clamp(0, 8), 9).to(dtype=head3_features.dtype)
        cap = self.yaw_cap
        if self.corridor_safe:
            goal_changed = goals[..., 15:16]
            raw = self.net(torch.cat([head3_features, prev_oh, goal_changed], dim=-1))
            bounded = cap * torch.tanh(raw / cap)
            return bounded * public_corridor_yaw_envelope(goals)
        g = public_near_goal_features(goals)
        raw = self.net(torch.cat([head3_features, g, prev_oh], dim=-1))
        return cap * torch.tanh(raw / cap)


def build_v20_forward_module(version):
    if version == COMPOSED_VERSION:
        return ForwardGoalResidual(localized=True)
    if version in (
        V1_VERSION, CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION,
        R54_CALIBRATED_HEAD3_VERSION, CONVEX_GATE_HEAD3_VERSION,
        NONCRUISE_BOUNDED_GATE_VERSION, P54_NOOP_MODULATED_GATE_VERSION,
        DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION, DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION, INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION, INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION, STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    ):
        return ApproachForwardGoalResidual()
    raise ValueError('Unknown v20 version')


class CorridorResidualGate(nn.Module):
    """Corridor-safe learned convex scalar gate over frozen R101 Head-3 residual."""

    def __init__(
        self,
        *,
        init_bias=CORRIDOR_GATE_INIT_BIAS,
        cruise_floor=0.0,
        noncruise_full_release=False,
        r54_noop_modulated=False,
        deadlock_only_stat_release=False,
        deadlock_r54_noop_modulated=False,
        hemisphere_stat_release=False,
        cruise_only_dual_deadlock_hemisphere=False,
        inv_noop_cruise_antiphase_hemisphere=False,
        bounded_cruise_antiphase_hemisphere=False,
        straight_cruise_antiphase_hemisphere=False,
    ):
        super().__init__()
        self.init_bias = float(init_bias)
        self.cruise_floor = float(cruise_floor)
        self.noncruise_full_release = bool(noncruise_full_release)
        self.r54_noop_modulated = bool(r54_noop_modulated)
        self.deadlock_only_stat_release = bool(deadlock_only_stat_release)
        self.deadlock_r54_noop_modulated = bool(deadlock_r54_noop_modulated)
        self.hemisphere_stat_release = bool(hemisphere_stat_release)
        self.cruise_only_dual_deadlock_hemisphere = bool(cruise_only_dual_deadlock_hemisphere)
        self.inv_noop_cruise_antiphase_hemisphere = bool(inv_noop_cruise_antiphase_hemisphere)
        self.bounded_cruise_antiphase_hemisphere = bool(bounded_cruise_antiphase_hemisphere)
        self.straight_cruise_antiphase_hemisphere = bool(straight_cruise_antiphase_hemisphere)
        if sum((
            self.noncruise_full_release,
            self.r54_noop_modulated,
            self.deadlock_only_stat_release,
            self.deadlock_r54_noop_modulated,
            self.hemisphere_stat_release,
            self.cruise_only_dual_deadlock_hemisphere,
            self.inv_noop_cruise_antiphase_hemisphere,
            self.bounded_cruise_antiphase_hemisphere,
            self.straight_cruise_antiphase_hemisphere,
        )) > 1:
            raise ValueError('Mutually exclusive gate release modes')
        if not -4.0 <= self.init_bias <= 0.0:
            raise ValueError('Negative corridor-default init_bias required')
        if not 0.0 <= self.cruise_floor < 0.8:
            raise ValueError('Bounded cruise_floor in [0.0, 0.8) required')
        self.net = nn.Sequential(
            nn.Linear(280 + 3 + 9 + 1, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, self.init_bias)

    def raw_sigmoid(self, head3_features, previous_actions, goals):
        if (head3_features.shape[-1] != 280 or goals.shape[-1] != 16 or
                previous_actions.shape[-1] != 8 or
                head3_features.shape[:-1] != goals.shape[:-1] or
                previous_actions.shape[:-1] != goals.shape[:-1]):
            raise ValueError('Aligned 280-dim head3 features, 8-slot previous_actions, and 16-dim goals required')
        pf = F.one_hot(previous_actions[..., 0].long().clamp(0, 2), 3).to(dtype=head3_features.dtype)
        py = F.one_hot(previous_actions[..., 3].long().clamp(0, 8), 9).to(dtype=head3_features.dtype)
        gc = goals[..., 15:16]
        return torch.sigmoid(self.net(torch.cat([head3_features, pf, py, gc], dim=-1)))

    def compute_r54_noop_modulated_gate(self, raw_sig, forward_choice, base3_logits):
        if forward_choice is None or base3_logits is None:
            raise ValueError('forward_choice and base3_logits required for r54_noop_modulated gate')
        if forward_choice.shape != raw_sig.shape[:-1] or base3_logits.shape != (*raw_sig.shape[:-1], 9):
            raise ValueError('Aligned forward_choice and 9-class base3_logits required')
        p54_noop = F.softmax(base3_logits.detach(), dim=-1)[..., 4:5]
        floor_cruise = self.cruise_floor * p54_noop
        floor_stat = p54_noop
        floor = torch.where(
            (forward_choice == 2)[..., None],
            torch.ones_like(p54_noop),
            torch.where((forward_choice == 0)[..., None], floor_stat, floor_cruise),
        )
        return floor + (1.0 - floor) * raw_sig

    def compute_deadlock_release_bounded_cruise_gate(self, raw_sig, forward_choice, base3_logits):
        if forward_choice is None or base3_logits is None:
            raise ValueError('forward_choice and base3_logits required for deadlock_only_stat_release gate')
        if forward_choice.shape != raw_sig.shape[:-1] or base3_logits.shape != (*raw_sig.shape[:-1], 9):
            raise ValueError('Aligned forward_choice and 9-class base3_logits required')
        r54_deadlock = base3_logits.detach().argmax(dim=-1) == 4
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        cruise_g = self.cruise_floor + (1.0 - self.cruise_floor) * raw_sig
        base_g = torch.where((forward_choice == 1)[..., None], cruise_g, raw_sig)
        return torch.where(full_release[..., None], torch.ones_like(raw_sig), base_g)

    def compute_deadlock_r54_noop_modulated_gate(self, raw_sig, forward_choice, base3_logits):
        if forward_choice is None or base3_logits is None:
            raise ValueError('forward_choice and base3_logits required for deadlock_r54_noop_modulated gate')
        if forward_choice.shape != raw_sig.shape[:-1] or base3_logits.shape != (*raw_sig.shape[:-1], 9):
            raise ValueError('Aligned forward_choice and 9-class base3_logits required')
        det_base3 = base3_logits.detach()
        p54_noop = F.softmax(det_base3, dim=-1)[..., 4:5]
        r54_deadlock = det_base3.argmax(dim=-1) == 4
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        floor_cruise = self.cruise_floor * p54_noop
        floor = torch.where(
            full_release[..., None],
            torch.ones_like(p54_noop),
            torch.where((forward_choice == 0)[..., None], p54_noop, floor_cruise),
        )
        return floor + (1.0 - floor) * raw_sig

    def compute_hemisphere_stat_bounded_cruise_gate(self, raw_sig, goals, forward_choice, base3_logits):
        if forward_choice is None or base3_logits is None:
            raise ValueError('forward_choice and base3_logits required for hemisphere_stat_release gate')
        if (forward_choice.shape != raw_sig.shape[:-1] or
                base3_logits.shape != (*raw_sig.shape[:-1], 9) or
                goals.shape != (*raw_sig.shape[:-1], 16)):
            raise ValueError('Aligned 16-dim goals, forward_choice, and 9-class base3_logits required')
        r54_deadlock = base3_logits.detach().argmax(dim=-1) == 4
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        stat_floor = public_forward_hemisphere_stat_support(goals)
        cruise_floor = torch.full_like(raw_sig, self.cruise_floor)
        floor = torch.where(
            full_release[..., None],
            torch.ones_like(raw_sig),
            torch.where((forward_choice == 0)[..., None], stat_floor, cruise_floor),
        )
        return floor + (1.0 - floor) * raw_sig

    def compute_cruise_only_dual_deadlock_hemisphere_gate(
        self, raw_sig, previous_actions, goals, forward_choice, base3_logits, delta93_logits
    ):
        if forward_choice is None or base3_logits is None or delta93_logits is None:
            raise ValueError('forward_choice, base3_logits, and delta93_logits required for dual-deadlock hemisphere gate')
        if (forward_choice.shape != raw_sig.shape[:-1] or
                base3_logits.shape != (*raw_sig.shape[:-1], 9) or
                delta93_logits.shape != (*raw_sig.shape[:-1], 9) or
                previous_actions.shape != (*raw_sig.shape[:-1], 8) or
                goals.shape != (*raw_sig.shape[:-1], 16)):
            raise ValueError('Aligned previous_actions, goals, forward_choice, base3_logits, and delta93_logits required')
        det_base3 = base3_logits.detach()
        det_r101 = det_base3 + delta93_logits.detach()
        r54_deadlock = det_base3.argmax(dim=-1) == 4
        r101_deadlock = det_r101.argmax(dim=-1) == 4
        prev_full_stat = (previous_actions[..., 0] == 0) & (previous_actions[..., 3] == 4)
        persistent_r101_deadlock = (forward_choice == 0) & prev_full_stat & r101_deadlock & (~r54_deadlock)
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        hemisphere_stat = public_forward_hemisphere_stat_support(goals)
        stat_g = torch.where(persistent_r101_deadlock[..., None], torch.zeros_like(raw_sig), hemisphere_stat)
        cruise_g = self.cruise_floor + (1.0 - self.cruise_floor) * raw_sig
        base_g = torch.where((forward_choice == 0)[..., None], stat_g, cruise_g)
        return torch.where(full_release[..., None], torch.ones_like(raw_sig), base_g)

    def compute_inv_noop_cruise_antiphase_hemisphere_gate(
        self, raw_sig, previous_actions, goals, forward_choice, base3_logits, delta93_logits
    ):
        if forward_choice is None or base3_logits is None or delta93_logits is None:
            raise ValueError('forward_choice, base3_logits, and delta93_logits required for inv-noop antiphase gate')
        if (forward_choice.shape != raw_sig.shape[:-1] or
                base3_logits.shape != (*raw_sig.shape[:-1], 9) or
                delta93_logits.shape != (*raw_sig.shape[:-1], 9) or
                previous_actions.shape != (*raw_sig.shape[:-1], 8) or
                goals.shape != (*raw_sig.shape[:-1], 16)):
            raise ValueError('Aligned previous_actions, goals, forward_choice, base3_logits, and delta93_logits required')
        det_base3 = base3_logits.detach()
        det_r101 = det_base3 + delta93_logits.detach()
        p54 = det_base3.argmax(dim=-1)
        p101 = det_r101.argmax(dim=-1)
        r54_deadlock = p54 == 4
        r101_deadlock = p101 == 4
        prev_stat = previous_actions[..., 0] == 0
        prev_yaw = previous_actions[..., 3]
        stat_r101_deadlock = (forward_choice == 0) & prev_stat & r101_deadlock & (~r54_deadlock)
        antiphase_r101 = (forward_choice == 0) & prev_stat & (
            ((prev_yaw < 4) & (p54 < 4) & (p101 > 4)) |
            ((prev_yaw > 4) & (p54 > 4) & (p101 < 4))
        )
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        hemisphere_stat = public_forward_hemisphere_stat_support(goals)
        stat_g = torch.where((stat_r101_deadlock | antiphase_r101)[..., None], torch.zeros_like(raw_sig), hemisphere_stat)
        p54_noop = F.softmax(det_base3, dim=-1)[..., 4:5]
        cruise_floor = self.cruise_floor * (1.0 - p54_noop)
        cruise_g = cruise_floor + (1.0 - cruise_floor) * raw_sig
        base_g = torch.where((forward_choice == 0)[..., None], stat_g, cruise_g)
        return torch.where(full_release[..., None], torch.ones_like(raw_sig), base_g)

    def compute_bounded_cruise_antiphase_hemisphere_gate(
        self, raw_sig, previous_actions, goals, forward_choice, base3_logits, delta93_logits
    ):
        if forward_choice is None or base3_logits is None or delta93_logits is None:
            raise ValueError('forward_choice, base3_logits, and delta93_logits required for bounded-cruise antiphase gate')
        if (forward_choice.shape != raw_sig.shape[:-1] or
                base3_logits.shape != (*raw_sig.shape[:-1], 9) or
                delta93_logits.shape != (*raw_sig.shape[:-1], 9) or
                previous_actions.shape != (*raw_sig.shape[:-1], 8) or
                goals.shape != (*raw_sig.shape[:-1], 16)):
            raise ValueError('Aligned previous_actions, goals, forward_choice, base3_logits, and delta93_logits required')
        det_base3 = base3_logits.detach()
        det_r101 = det_base3 + delta93_logits.detach()
        p54 = det_base3.argmax(dim=-1)
        p101 = det_r101.argmax(dim=-1)
        r54_deadlock = p54 == 4
        r101_deadlock = p101 == 4
        prev_stat = previous_actions[..., 0] == 0
        prev_yaw = previous_actions[..., 3]
        stat_r101_deadlock = (forward_choice == 0) & prev_stat & r101_deadlock & (~r54_deadlock)
        antiphase_r101 = (forward_choice == 0) & prev_stat & (
            ((prev_yaw < 4) & (p54 < 4) & (p101 > 4)) |
            ((prev_yaw > 4) & (p54 > 4) & (p101 < 4))
        )
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        hemisphere_stat = public_forward_hemisphere_stat_support(goals)
        stat_g = torch.where((stat_r101_deadlock | antiphase_r101)[..., None], torch.zeros_like(raw_sig), hemisphere_stat)
        cruise_g = self.cruise_floor + (1.0 - self.cruise_floor) * raw_sig
        base_g = torch.where((forward_choice == 0)[..., None], stat_g, cruise_g)
        return torch.where(full_release[..., None], torch.ones_like(raw_sig), base_g)

    def compute_straight_cruise_antiphase_hemisphere_gate(
        self, raw_sig, previous_actions, goals, forward_choice, base3_logits, delta93_logits
    ):
        if forward_choice is None or base3_logits is None or delta93_logits is None:
            raise ValueError('forward_choice, base3_logits, and delta93_logits required for straight-cruise antiphase gate')
        if (forward_choice.shape != raw_sig.shape[:-1] or
                base3_logits.shape != (*raw_sig.shape[:-1], 9) or
                delta93_logits.shape != (*raw_sig.shape[:-1], 9) or
                previous_actions.shape != (*raw_sig.shape[:-1], 8) or
                goals.shape != (*raw_sig.shape[:-1], 16)):
            raise ValueError('Aligned previous_actions, goals, forward_choice, base3_logits, and delta93_logits required')
        det_base3 = base3_logits.detach()
        det_r101 = det_base3 + delta93_logits.detach()
        p54 = det_base3.argmax(dim=-1)
        p101 = det_r101.argmax(dim=-1)
        r54_deadlock = p54 == 4
        r101_deadlock = p101 == 4
        prev_fwd = previous_actions[..., 0]
        prev_stat = prev_fwd == 0
        prev_yaw = previous_actions[..., 3]
        stat_r101_deadlock = (forward_choice == 0) & prev_stat & r101_deadlock & (~r54_deadlock)
        antiphase_r101 = (forward_choice == 0) & prev_stat & (
            ((prev_yaw < 4) & (p54 < 4) & (p101 > 4)) |
            ((prev_yaw > 4) & (p54 > 4) & (p101 < 4))
        )
        full_release = (forward_choice == 2) | ((forward_choice == 0) & r54_deadlock)
        hemisphere_stat = public_forward_hemisphere_stat_support(goals)
        stat_g = torch.where((stat_r101_deadlock | antiphase_r101)[..., None], torch.zeros_like(raw_sig), hemisphere_stat)

        prev_straight_cruise = (prev_fwd == 1) & (prev_yaw == 4)
        dist_m = goals[..., 2] * 25.0
        cos_g = goals[..., 4]
        near_aligned_approach = (dist_m <= 2.0) & (cos_g >= 0.94)
        cruise_antiphase = (forward_choice == 1) & (prev_fwd == 1) & (
            ((prev_yaw < 4) & (p54 <= 4) & (p101 > 4)) |
            ((prev_yaw > 4) & (p54 >= 4) & (p101 < 4))
        )
        suppress_cruise_floor = ((p54 == 4) & (prev_straight_cruise | near_aligned_approach)) | cruise_antiphase
        eff_cruise_floor = torch.where(
            suppress_cruise_floor[..., None],
            torch.zeros_like(raw_sig),
            torch.full_like(raw_sig, self.cruise_floor),
        )
        cruise_g = eff_cruise_floor + (1.0 - eff_cruise_floor) * raw_sig
        base_g = torch.where((forward_choice == 0)[..., None], stat_g, cruise_g)
        return torch.where(full_release[..., None], torch.ones_like(raw_sig), base_g)

    def forward(self, head3_features, previous_actions, goals, *, forward_choice=None, base3_logits=None, delta93_logits=None):
        s = self.raw_sigmoid(head3_features, previous_actions, goals)
        if self.straight_cruise_antiphase_hemisphere:
            return self.compute_straight_cruise_antiphase_hemisphere_gate(
                s, previous_actions, goals, forward_choice, base3_logits, delta93_logits
            )
        if self.bounded_cruise_antiphase_hemisphere:
            return self.compute_bounded_cruise_antiphase_hemisphere_gate(
                s, previous_actions, goals, forward_choice, base3_logits, delta93_logits
            )
        if self.inv_noop_cruise_antiphase_hemisphere:
            return self.compute_inv_noop_cruise_antiphase_hemisphere_gate(
                s, previous_actions, goals, forward_choice, base3_logits, delta93_logits
            )
        if self.cruise_only_dual_deadlock_hemisphere:
            return self.compute_cruise_only_dual_deadlock_hemisphere_gate(
                s, previous_actions, goals, forward_choice, base3_logits, delta93_logits
            )
        if self.hemisphere_stat_release:
            return self.compute_hemisphere_stat_bounded_cruise_gate(s, goals, forward_choice, base3_logits)
        if self.deadlock_r54_noop_modulated:
            return self.compute_deadlock_r54_noop_modulated_gate(s, forward_choice, base3_logits)
        if self.deadlock_only_stat_release:
            return self.compute_deadlock_release_bounded_cruise_gate(s, forward_choice, base3_logits)
        if self.r54_noop_modulated:
            return self.compute_r54_noop_modulated_gate(s, forward_choice, base3_logits)
        if self.cruise_floor > 0.0:
            g = self.cruise_floor + (1.0 - self.cruise_floor) * s
        else:
            g = s
        if self.noncruise_full_release and forward_choice is not None:
            if forward_choice.shape != goals.shape[:-1]:
                raise ValueError('Aligned forward_choice shape required for noncruise_full_release')
            g = torch.where((forward_choice != 1)[..., None], torch.ones_like(g), g)
        return g


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _prefix_digest(model, prefix):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not name.startswith(prefix):
            continue
        v = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def expected_yaw_params(version):
    if version == V1_VERSION:
        return YAW_V1_PARAMS_EXPECTED
    if version == R54_CALIBRATED_HEAD3_VERSION:
        return SAR_HEAD3_PARAMS_EXPECTED
    if version in (
        CONVEX_GATE_HEAD3_VERSION,
        NONCRUISE_BOUNDED_GATE_VERSION,
        P54_NOOP_MODULATED_GATE_VERSION,
        DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    ):
        return CORRIDOR_GATE_PARAMS_EXPECTED
    if version in (CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION, COMPOSED_VERSION):
        return YAW_CORRIDOR_PARAMS_EXPECTED
    raise ValueError('Unknown v20 version')


def head0_clean_approach_supervised_loss(
    logits0, actions0, goals, sup_mask, valid, weights, old_rows, normalizers
):
    """Supervise ApproachForwardGoalResidual without near-goal (<=1.85m) stationary-turn forward=0 braking in correction suffixes."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    base_mask = sup_mask.bool() & valid.bool()
    dist_m = goals[..., 2] * 25.0
    old_mask = base_mask & old_rows[:, None].bool()
    corr_mask = base_mask & (~old_rows[:, None].bool()) & ~((dist_m <= 1.850) & (actions0 == 0))
    ce0 = F.cross_entropy(logits0.flatten(0, 1), actions0.flatten(), reduction='none').reshape(base_mask.shape)
    old_den = float(normalizers[0][0])
    corr_den = float(normalizers[1][0])
    if not (0 < old_den < float('inf') and 0 < corr_den < float('inf')):
        raise ValueError('Positive fixed forward denominators required')
    old_ce = (ce0 * weights * old_mask).sum() / old_den / 4.0
    corr_ce = (ce0 * weights * corr_mask).sum() / corr_den / 4.0
    sup = 0.5 * (old_ce + corr_ce)
    return sup, dict(old_h0_ce=old_ce, corr_h0_ce=corr_ce)


def head3_correction_only_supervised_loss(
    logits3, actions3, sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, corr_yaw_denom
):
    """Supervise Head-3 corrections ({R56, R84, R90}) without double-counting 44x yaw_weights on old_rows over R54."""
    if not 0 < float(corr_yaw_denom) < float('inf'):
        raise ValueError('Positive fixed correction yaw denominator required')
    mask = sup_mask.bool() & valid.bool()
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)
    steer_corr_mask = (~old_rows.bool()) & steering_corr_rows.bool()
    corr_ce = (ce3 * ymass * steer_corr_mask[:, None]).sum() / float(corr_yaw_denom) / 4.0
    return 0.5 * corr_ce, dict(corr_h3_ce=corr_ce)


def r54_old_expert_yaw_kl_and_l2(student_logits3, r54_logits3, sar_h3_deltas, sup_mask, valid, old_rows):
    """Anchor Head-3 on nonterminal old expert frames directly to R54 (excluding unexpert stalled prefixes) + L2 residual shrinkage."""
    old_exp = sup_mask.bool() & valid.bool() & old_rows[:, None].bool()
    denom = old_exp.sum().clamp_min(1).float()
    logp = F.log_softmax(r54_logits3.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    kl = ((div * old_exp).sum() / denom) / 4.0
    l2 = ((sar_h3_deltas.pow(2).mean(dim=-1) * old_exp.float()).sum() / denom) / 4.0
    return kl, l2


def convex_corridor_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, gate_values, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.35, gate_close_weight=0.35, gate_straight_shrink_weight=0.08,
):
    """Selective dual-teacher convex gate loss: open gate on {R56,R84,R90} & R101-fixes, close on R93-hunting & straight cruise."""
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_exp = mask & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok = old_exp & p54_ok
    both_ok = r54_ok & p101_ok
    r54_better = r54_ok & (~p101_ok)
    r101_fix = old_exp & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_mask = steer_rows[:, None] & mask

    corr_ce = (ce3 * ymass * steer_rows[:, None]).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok).sum() / r54_ok.sum().clamp_min(1).float()) / 4.0

    g = gate_values.squeeze(-1)
    need_r101 = steer_mask | r101_fix
    straight_both_ok = both_ok & (actions3 == 4)
    g_open = ((-torch.log(g.clamp_min(1e-6)) * need_r101.float()).sum() / need_r101.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - g).clamp_min(1e-6)) * r54_better.float()).sum() / r54_better.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((g.pow(2) * straight_both_ok.float()).sum() / straight_both_ok.sum().clamp_min(1).float()) / 4.0

    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_straight_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g[r54_ok].mean() if r54_ok.any() else g.new_zeros(())),
        mean_g_need_r101=(g[need_r101].mean() if need_r101.any() else g.new_zeros(())),
    )


def noncruise_bounded_cruise_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, raw_sig_values, actions0, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.40, gate_close_weight=0.35, gate_straight_shrink_weight=0.08, eff_gate_values=None,
):
    """Train cruise-only gate s in (0,1) -> g = 0.45 + 0.55*s when actions0==1 (non-cruise actions0!=1 has exact g=1.0)."""
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    cruise = mask & (actions0 == 1)
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_exp_cruise = cruise & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok_cruise = old_exp_cruise & p54_ok
    both_ok_cruise = r54_ok_cruise & p101_ok
    r54_better_cruise = r54_ok_cruise & (~p101_ok)
    r101_fix_cruise = old_exp_cruise & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_cruise = steer_rows[:, None] & cruise

    corr_ce = (ce3 * ymass * steer_cruise).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix_cruise).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok_cruise).sum() / r54_ok_cruise.sum().clamp_min(1).float()) / 4.0

    s = raw_sig_values.squeeze(-1)
    need_r101_cruise = steer_cruise | r101_fix_cruise
    straight_both_ok_cruise = both_ok_cruise & (actions3 == 4)
    g_open = ((-torch.log(s.clamp_min(1e-6)) * need_r101_cruise.float()).sum() / need_r101_cruise.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - s).clamp_min(1e-6)) * r54_better_cruise.float()).sum() / r54_better_cruise.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((s.pow(2) * straight_both_ok_cruise.float()).sum() / straight_both_ok_cruise.sum().clamp_min(1).float()) / 4.0

    g_eff = (
        eff_gate_values.squeeze(-1)
        if eff_gate_values is not None
        else (BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s)
    )
    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_straight_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g_eff[r54_ok_cruise].mean() if r54_ok_cruise.any() else g_eff.new_zeros(())),
        mean_g_need_r101=(g_eff[need_r101_cruise].mean() if need_r101_cruise.any() else g_eff.new_zeros(())),
    )


def head0_decoupled_supervised_loss(logits0, actions0, sup_mask, valid, weights, old_rows, normalizers):
    mask = sup_mask.bool() & valid.bool()
    mass = weights * mask
    ce0 = F.cross_entropy(logits0.flatten(0, 1), actions0.flatten(), reduction='none').reshape(mask.shape)
    old_den = float(normalizers[0][0])
    corr_den = float(normalizers[1][0])
    if not (0 < old_den < float('inf') and 0 < corr_den < float('inf')):
        raise ValueError('Positive fixed forward denominators required')
    old_ce = (ce0 * mass * old_rows[:, None]).sum() / old_den / 4.0
    corr_ce = (ce0 * mass * (~old_rows[:, None])).sum() / corr_den / 4.0
    sup = 0.5 * (old_ce + corr_ce)
    return sup, dict(old_h0_ce=old_ce, corr_h0_ce=corr_ce)


def head3_decoupled_supervised_loss(
    logits3, actions3, sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers
):
    mask = sup_mask.bool() & valid.bool()
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    old_ce = (ce3 * ymass * old_rows[:, None]).sum() / old_yd / 4.0
    steer_corr_mask = (~old_rows) & steering_corr_rows.bool()
    corr_ce = (ce3 * ymass * steer_corr_mask[:, None]).sum() / corr_yd / 4.0
    sup = 0.5 * (old_ce + corr_ce)
    return sup, dict(old_h3_ce=old_ce, corr_h3_ce=corr_ce)


def teacher_correct_expert_yaw_kl(
    student_logits3, teacher_logits3, actions3, sup_mask, valid, weights, yaw_weights, old_rows, old_yaw_denom
):
    if not 0 < float(old_yaw_denom) < float('inf'):
        raise ValueError('Positive fixed old yaw denominator required')
    mask = sup_mask.bool() & valid.bool() & old_rows[:, None].bool()
    correct = teacher_logits3.detach().argmax(dim=-1) == actions3
    eligible = mask & correct
    ymass = weights * eligible * yaw_weights[actions3]
    logp = F.log_softmax(teacher_logits3.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    return ((div * ymass).sum() / float(old_yaw_denom)) / 4.0


r54_correct_expert_yaw_kl = teacher_correct_expert_yaw_kl


def head0_clean_nonbraking_supervised_loss(
    logits0, actions, goals, sup_mask, valid, weights, old_rows, normalizers, *, old_no_stop_radius_m=0.900
):
    """Supervise ApproachForwardGoalResidual without <=0.90m non-strafe braking in old_rows or <=1.85m stationary-turn braking in corr_rows."""
    if goals.shape[-1] != 16 or actions.shape[-1] < 4:
        raise ValueError('Expected 16-dim public goals and >=4-slot actions')
    base_mask = sup_mask.bool() & valid.bool()
    dist_m = goals[..., 2] * 25.0
    actions0 = actions[..., 0]
    actions1 = actions[..., 1]
    old_near_nonstrafe_stop = (dist_m <= float(old_no_stop_radius_m)) & (actions0 == 0) & (actions1 == 0)
    old_mask = base_mask & old_rows[:, None].bool() & (~old_near_nonstrafe_stop)
    corr_mask = base_mask & (~old_rows[:, None].bool()) & ~((dist_m <= 1.850) & (actions0 == 0))
    ce0 = F.cross_entropy(logits0.flatten(0, 1), actions0.flatten(), reduction='none').reshape(base_mask.shape)
    old_den = float(normalizers[0][0])
    corr_den = float(normalizers[1][0])
    if not (0 < old_den < float('inf') and 0 < corr_den < float('inf')):
        raise ValueError('Positive fixed forward denominators required')
    old_ce = (ce0 * weights * old_mask).sum() / old_den / 4.0
    corr_ce = (ce0 * weights * corr_mask).sum() / corr_den / 4.0
    sup = 0.5 * (old_ce + corr_ce)
    return sup, dict(old_h0_ce=old_ce, corr_h0_ce=corr_ce)


def old_nonterminal_single_head_kl(student_logits_h, teacher_logits_h, sup_mask, valid, old_rows):
    """KL(teacher_h || student_h) / 4 over non-terminal old frames (excludes <=0.50m terminal parked NOOPs while keeping full non-terminal anchor)."""
    eligible = sup_mask.bool() & valid.bool() & old_rows[:, None].bool()
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits_h.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits_h, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def deadlock_release_bounded_cruise_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, raw_sig_values, eff_gate_values, actions0, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.40, gate_close_weight=0.35, gate_both_ok_shrink_weight=0.10,
):
    """Train CorridorResidualGate on all frames without forced g=1.0 (cruise actions0==1 and active-R54-turn stationary actions0==0)."""
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    r54_deadlock = r54_logits3.detach().argmax(dim=-1) == 4
    full_release = (actions0 == 2) | ((actions0 == 0) & r54_deadlock)
    active_gate = mask & (~full_release)
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_ag = active_gate & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok = old_ag & p54_ok
    both_ok = r54_ok & p101_ok
    r54_better = r54_ok & (~p101_ok)
    r101_fix = old_ag & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_ag = steer_rows[:, None] & active_gate

    corr_ce = (ce3 * ymass * steer_ag).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok).sum() / r54_ok.sum().clamp_min(1).float()) / 4.0

    s = raw_sig_values.squeeze(-1)
    g_eff = eff_gate_values.squeeze(-1)
    need_r101 = steer_ag | r101_fix
    g_open = ((-torch.log(s.clamp_min(1e-6)) * need_r101.float()).sum() / need_r101.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - s).clamp_min(1e-6)) * r54_better.float()).sum() / r54_better.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((s.pow(2) * both_ok.float()).sum() / both_ok.sum().clamp_min(1).float()) / 4.0

    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_both_ok_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g_eff[r54_ok].mean() if r54_ok.any() else g_eff.new_zeros(())),
        mean_g_need_r101=(g_eff[need_r101].mean() if need_r101.any() else g_eff.new_zeros(())),
    )


def deadlock_r54_noop_modulated_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, raw_sig_values, eff_gate_values, actions0, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.40, gate_close_weight=0.35, gate_straight_shrink_weight=0.10,
):
    """Train deadlock-releasing R54-noop-modulated gate: shrink ONLY straight (actions3==4) both_ok frames so turning s_theta stays open."""
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    r54_deadlock = r54_logits3.detach().argmax(dim=-1) == 4
    full_release = (actions0 == 2) | ((actions0 == 0) & r54_deadlock)
    active_gate = mask & (~full_release)
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_ag = active_gate & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok = old_ag & p54_ok
    both_ok = r54_ok & p101_ok
    straight_both_ok = both_ok & (actions3 == 4)
    r54_better = r54_ok & (~p101_ok)
    r101_fix = old_ag & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_ag = steer_rows[:, None] & active_gate

    corr_ce = (ce3 * ymass * steer_ag).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok).sum() / r54_ok.sum().clamp_min(1).float()) / 4.0

    s = raw_sig_values.squeeze(-1)
    g_eff = eff_gate_values.squeeze(-1)
    need_r101 = steer_ag | r101_fix
    g_open = ((-torch.log(s.clamp_min(1e-6)) * need_r101.float()).sum() / need_r101.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - s).clamp_min(1e-6)) * r54_better.float()).sum() / r54_better.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((s.pow(2) * straight_both_ok.float()).sum() / straight_both_ok.sum().clamp_min(1).float()) / 4.0

    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_straight_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g_eff[r54_ok].mean() if r54_ok.any() else g_eff.new_zeros(())),
        mean_g_need_r101=(g_eff[need_r101].mean() if need_r101.any() else g_eff.new_zeros(())),
    )


def hemisphere_stat_bounded_cruise_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, raw_sig_values, eff_gate_values, goals, actions0, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.40, gate_close_weight=0.35, gate_straight_shrink_weight=0.08,
):
    """Train CorridorResidualGate on cruise (actions0==1) and rear-hemisphere stationary active turns (goals[...,4] < -0.05)."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected 16-dim public goals')
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    r54_deadlock = r54_logits3.detach().argmax(dim=-1) == 4
    rear_active_stat = (actions0 == 0) & (~r54_deadlock) & (goals[..., 4] < -0.05)
    active_gate = mask & ((actions0 == 1) | rear_active_stat)
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_ag = active_gate & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok = old_ag & p54_ok
    both_ok = r54_ok & p101_ok
    straight_both_ok = both_ok & (actions3 == 4)
    r54_better = r54_ok & (~p101_ok)
    r101_fix = old_ag & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_ag = steer_rows[:, None] & active_gate

    corr_ce = (ce3 * ymass * steer_ag).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok).sum() / r54_ok.sum().clamp_min(1).float()) / 4.0

    s = raw_sig_values.squeeze(-1)
    g_eff = eff_gate_values.squeeze(-1)
    need_r101 = steer_ag | r101_fix
    g_open = ((-torch.log(s.clamp_min(1e-6)) * need_r101.float()).sum() / need_r101.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - s).clamp_min(1e-6)) * r54_better.float()).sum() / r54_better.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((s.pow(2) * straight_both_ok.float()).sum() / straight_both_ok.sum().clamp_min(1).float()) / 4.0

    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_straight_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g_eff[r54_ok].mean() if r54_ok.any() else g_eff.new_zeros(())),
        mean_g_need_r101=(g_eff[need_r101].mean() if need_r101.any() else g_eff.new_zeros(())),
    )


def old_valid_single_head_kl(student_logits_h, teacher_logits_h, valid, old_rows):
    eligible = valid.bool() & old_rows[:, None].bool()
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits_h.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits_h, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def old_nonterminal_moving_head0_kl(
    student_logits0, teacher_logits0, goals, sup_mask, valid, old_rows, *, stop_free_radius_m=1.350
):
    """Anchor Head-0 on non-terminal old frames without distilling <=1.35m premature R101 stops or terminal NOOPs."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    premature_stop = (dist_m <= float(stop_free_radius_m)) & (teacher_logits0.detach().argmax(dim=-1) == 0)
    eligible = sup_mask.bool() & valid.bool() & old_rows[:, None].bool() & (~premature_stop)
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits0.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits0, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def head0_inband_aligned_nonbraking_supervised_loss(
    logits0, actions, goals, sup_mask, valid, weights, old_rows, normalizers,
    *, inband_ce_scale=3.5, old_inner_no_stop_m=0.900, aligned_no_stop_m=2.500, aligned_cos_min=0.50,
):
    """In-band rescaled Head-0 CE: removes <=0.90m non-strafe braking and <=2.50m goal-aligned braking while preserving unaligned stationary turns."""
    if goals.shape[-1] != 16 or actions.shape[-1] < 4:
        raise ValueError('Expected 16-dim public goals and >=4-slot actions')
    if not 1.0 <= float(inband_ce_scale) <= 6.0:
        raise ValueError('Bounded in-band Head-0 CE scale in [1.0, 6.0] required')
    base_mask = sup_mask.bool() & valid.bool()
    dist_m = goals[..., 2] * 25.0
    cos_g = goals[..., 4]
    actions0 = actions[..., 0]
    actions1 = actions[..., 1]
    old_near_stop = (
        (dist_m <= float(old_inner_no_stop_m)) |
        ((dist_m <= float(aligned_no_stop_m)) & (cos_g >= float(aligned_cos_min)))
    ) & (actions0 == 0) & (actions1 == 0)
    old_mask = base_mask & old_rows[:, None].bool() & (~old_near_stop)
    corr_mask = base_mask & (~old_rows[:, None].bool()) & ~((dist_m <= float(aligned_no_stop_m)) & (actions0 == 0))
    ce0 = F.cross_entropy(logits0.flatten(0, 1), actions0.flatten(), reduction='none').reshape(base_mask.shape)
    old_den = float(normalizers[0][0])
    corr_den = float(normalizers[1][0])
    if not (0 < old_den < float('inf') and 0 < corr_den < float('inf')):
        raise ValueError('Positive fixed forward denominators required')
    scale = float(inband_ce_scale)
    old_ce = scale * ((ce0 * weights * old_mask).sum() / old_den / 4.0)
    corr_ce = scale * ((ce0 * weights * corr_mask).sum() / corr_den / 4.0)
    sup = 0.5 * (old_ce + corr_ce)
    return sup, dict(old_h0_ce=old_ce, corr_h0_ce=corr_ce)


def old_nonterminal_aligned_moving_head0_kl(
    student_logits0, teacher_logits0, goals, sup_mask, valid, old_rows,
    *, inner_stop_free_m=1.350, aligned_stop_free_m=2.500, aligned_cos_min=0.50,
):
    """Anchor Head-0 on non-terminal old frames without distilling <=1.35m or <=2.50m goal-aligned R101 stops, keeping unaligned corner-turn stops."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    cos_g = goals[..., 4]
    premature_stop = (
        (dist_m <= float(inner_stop_free_m)) |
        ((dist_m <= float(aligned_stop_free_m)) & (cos_g >= float(aligned_cos_min)))
    ) & (teacher_logits0.detach().argmax(dim=-1) == 0)
    eligible = sup_mask.bool() & valid.bool() & old_rows[:, None].bool() & (~premature_stop)
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits0.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits0, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def old_nonterminal_soft_decel_free_head0_kl(
    student_logits0, teacher_logits0, goals, sup_mask, valid, old_rows,
    *, soft_decel_free_m=1.350, soft_decel_cos_min=0.70,
    inner_stop_free_m=1.350, aligned_stop_free_m=2.500, aligned_cos_min=0.50,
):
    """Anchor Head-0 on non-terminal old frames without distilling R101 soft deceleration in (<=1.35m & cos>=0.70) or hard R101 stops, keeping unaligned turns."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    cos_g = goals[..., 4]
    decel_or_premature_stop = (
        ((dist_m <= float(soft_decel_free_m)) & (cos_g >= float(soft_decel_cos_min))) |
        (
            ((dist_m <= float(inner_stop_free_m)) |
             ((dist_m <= float(aligned_stop_free_m)) & (cos_g >= float(aligned_cos_min)))) &
            (teacher_logits0.detach().argmax(dim=-1) == 0)
        )
    )
    eligible = sup_mask.bool() & valid.bool() & old_rows[:, None].bool() & (~decel_or_premature_stop)
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits0.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits0, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def r54_noop_modulated_gate_head3_loss(
    student_logits3, r54_logits3, r101_logits3, raw_sig_values, eff_gate_values, actions0, actions3,
    sup_mask, valid, weights, yaw_weights, old_rows, steering_corr_rows, normalizers,
    *, r54_kl_weight=1.0, gate_open_weight=0.40, gate_close_weight=0.35, gate_both_ok_shrink_weight=0.12,
):
    """Train R54-noop-modulated convex gate over all non-backward frames (c0==2 has exact g=1.0)."""
    old_yd = float(normalizers[0][1])
    corr_yd = float(normalizers[1][1])
    if not (0 < old_yd < float('inf') and 0 < corr_yd < float('inf')):
        raise ValueError('Positive fixed yaw denominators required')
    mask = sup_mask.bool() & valid.bool()
    non_back = mask & (actions0 != 2)
    ymass = weights * mask * yaw_weights[actions3]
    ce3 = F.cross_entropy(student_logits3.flatten(0, 1), actions3.flatten(), reduction='none').reshape(mask.shape)

    old_nb = non_back & old_rows[:, None].bool()
    p54_ok = r54_logits3.detach().argmax(dim=-1) == actions3
    p101_ok = r101_logits3.detach().argmax(dim=-1) == actions3
    r54_ok = old_nb & p54_ok
    both_ok = r54_ok & p101_ok
    r54_better = r54_ok & (~p101_ok)
    r101_fix = old_nb & (~p54_ok) & p101_ok
    steer_rows = (~old_rows.bool()) & steering_corr_rows.bool()
    steer_nb = steer_rows[:, None] & non_back

    corr_ce = (ce3 * ymass * steer_nb).sum() / corr_yd / 4.0
    fix_ce = (ce3 * ymass * r101_fix).sum() / old_yd / 4.0
    yaw_sup = 0.5 * (corr_ce + fix_ce)

    logp54 = F.log_softmax(r54_logits3.detach(), dim=-1)
    kl54_elem = (logp54.exp() * (logp54 - F.log_softmax(student_logits3, dim=-1))).sum(dim=-1)
    r54_kl = ((kl54_elem * r54_ok).sum() / r54_ok.sum().clamp_min(1).float()) / 4.0

    s = raw_sig_values.squeeze(-1)
    g_eff = eff_gate_values.squeeze(-1)
    need_r101 = steer_nb | r101_fix
    g_open = ((-torch.log(g_eff.clamp_min(1e-6)) * need_r101.float()).sum() / need_r101.sum().clamp_min(1).float()) / 4.0
    g_close = ((-torch.log((1.0 - s).clamp_min(1e-6)) * r54_better.float()).sum() / r54_better.sum().clamp_min(1).float()) / 4.0
    g_shrink = ((s.pow(2) * both_ok.float()).sum() / both_ok.sum().clamp_min(1).float()) / 4.0

    total = (
        yaw_sup +
        float(r54_kl_weight) * r54_kl +
        float(gate_open_weight) * g_open +
        float(gate_close_weight) * g_close +
        float(gate_both_ok_shrink_weight) * g_shrink
    )
    return total, dict(
        yaw_sup=yaw_sup,
        corr_h3_ce=corr_ce,
        fix_h3_ce=fix_ce,
        r54_correct_kl=r54_kl,
        g_open=g_open,
        g_close=g_close,
        g_straight_shrink=g_shrink,
        mean_g_r54_ok=(g_eff[r54_ok].mean() if r54_ok.any() else g_eff.new_zeros(())),
        mean_g_need_r101=(g_eff[need_r101].mean() if need_r101.any() else g_eff.new_zeros(())),
    )


def single_head_backward_kl(student_logits_h, teacher_logits_h, actions, head_index, sup_mask, valid, old_rows):
    eligible = sup_mask.bool() & valid.bool() & old_rows[:, None].bool() & (actions[..., 0] == 2)
    use = eligible & (teacher_logits_h.detach().argmax(dim=-1) == actions[..., head_index])
    logp = F.log_softmax(teacher_logits_h.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits_h, dim=-1))).sum(dim=-1)
    return ((div * use).sum() / use.sum().clamp_min(1).float()) / 4.0


def opposite_large_yaw_reversal_loss(student_logits3, previous_yaw, goals, valid):
    if goals.shape[-1] != 16:
        raise ValueError('Expected 16-dim public goals')
    same_goal = valid.bool() & (goals[..., 15] <= 0.5)
    denom = same_goal.sum().clamp_min(1).float()
    probs = F.softmax(student_logits3, dim=-1)
    py = previous_yaw.long()
    left_prev = ((py == 0) | (py == 1)).float()
    right_prev = ((py == 7) | (py == 8)).float()
    opp_mass = left_prev * (probs[..., 7] + 2.0 * probs[..., 8]) + right_prev * (probs[..., 1] + 2.0 * probs[..., 0])
    return ((opp_mass * same_goal).sum() / denom) / 4.0


def initialize_v20_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha, version=TRUST_CORRIDOR_VERSION):
    from .policy import NavigationPolicy

    if version not in (V1_VERSION, CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION):
        raise ValueError('Unsupported trainable v20 goal-forward-yaw residual version')
    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = version
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v20':
        raise ValueError('Expected navigation-direct-goal-v20 schema')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    new_keys = {k for k in candidate.state_dict() if k.startswith(TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != new_keys:
        raise ValueError('Unexpected v16 -> v20 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited v16 tensor changed or aliased: ' + name)

    for mod in (candidate.forward_goal_residual.net[-1], candidate.yaw_goal_residual.net[-1]):
        if torch.count_nonzero(mod.weight) != 0 or torch.count_nonzero(mod.bias) != 0:
            raise ValueError('v20 residual output layers must be exact zero at initialization')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != new_keys:
        raise ValueError('Only forward_goal_residual and yaw_goal_residual may be trainable in v20')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.yaw_goal_residual.parameters())
    exp_yaw = expected_yaw_params(version)
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != exp_yaw:
        raise ValueError('Unexpected v20 residual parameter counts')
    if candidate.yaw_goal_residual.yaw_cap != yaw_cap_for_version(version):
        raise ValueError('Unexpected v20 yaw_cap configuration')

    boundary_m = float(candidate.parking.boundary())
    digest = frozen_digest(candidate)
    info = dict(
        version=version,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        parent_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=(version in (CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION)),
        yaw_cap_logits=candidate.yaw_goal_residual.yaw_cap,
        initialized=sorted(new_keys),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=boundary_m,
        initial_output='exact zero on both forward and yaw residuals (bit-for-bit R101 parity)',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v5_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha, seed=627321):
    """Initialize v20-v5: clean [0.465m, 1.850m] ApproachForwardGoalResidual (Head 0) + zero-init R54-anchored StateActionResidual.heads[3] (Head 3)."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v5 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = R54_CALIBRATED_HEAD3_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v20' or candidate.yaw_goal_residual is not None:
        raise ValueError('Expected navigation-direct-goal-v20 v5 schema without extra stacked yaw MLP')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    fwd_keys = {k for k in candidate.state_dict() if k.startswith('forward_goal_residual.')}
    if receipt.unexpected_keys or set(receipt.missing_keys) != fwd_keys:
        raise ValueError('Unexpected v16 -> v20-v5 parameter migration keys')

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        nn.init.kaiming_uniform_(candidate.state_action_residual.heads[3][0].weight, a=5 ** 0.5)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(candidate.state_action_residual.heads[3][0].weight)
        bound = 1.0 / (fan_in ** 0.5)
        nn.init.uniform_(candidate.state_action_residual.heads[3][0].bias, -bound, bound)
        nn.init.zeros_(candidate.state_action_residual.heads[3][-1].weight)
        nn.init.zeros_(candidate.state_action_residual.heads[3][-1].bias)

    for name, value in v16_sd.items():
        if name.startswith('state_action_residual.heads.3.'):
            continue
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    for mod in (candidate.forward_goal_residual.net[-1], candidate.state_action_residual.heads[3][-1]):
        if torch.count_nonzero(mod.weight) != 0 or torch.count_nonzero(mod.bias) != 0:
            raise ValueError('v20-v5 forward and head-3 residual output layers must be exact zero at initialization')

    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V5_TRAINABLE_PREFIXES)}
    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and state_action_residual.heads.3 may be trainable in v20-v5')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.state_action_residual.heads[3].parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != SAR_HEAD3_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v5 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=R54_CALIBRATED_HEAD3_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        frozen_v16_heads012_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        no_double_counted_old_yaw_ce=True,
        clean_near_goal_forward_corr_mask=True,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2 and exact R54 parity on head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v6_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v6: clean [0.465m, 1.850m] ApproachForwardGoalResidual (Head 0) + CorridorResidualGate (Head 3) over 100%-frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v6 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = CONVEX_GATE_HEAD3_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None):
        raise ValueError('Expected navigation-direct-goal-v20 v6 schema with CorridorResidualGate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v6 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v6 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([CORRIDOR_GATE_INIT_BIAS]))):
        raise ValueError('v20-v6 corridor yaw gate output layer must have zero weight and CORRIDOR_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v6')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v6 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=CONVEX_GATE_HEAD3_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=CORRIDOR_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2 and convex R54/R101 interpolation on head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v7_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v7: 128u clean [0.465m,1.850m] Head-0 + non-cruise full-release & bounded [0.45,1.0) cruise gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v7 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = NONCRUISE_BOUNDED_GATE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v7 schema with non-cruise full release & bounded cruise floor')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v7 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v7 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v7 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v7')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v7 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=NONCRUISE_BOUNDED_GATE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        noncruise_full_release=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2 and on non-cruise head 3; bounded [0.45,1.0) convex interpolation on cruise head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v8_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v8: 256u clean non-terminal Head-0 + R54-noop-modulated CorridorResidualGate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v8 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = P54_NOOP_MODULATED_GATE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v8 schema with R54-noop-modulated gate & bounded cruise floor')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v8 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v8 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v8 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v8')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v8 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=P54_NOOP_MODULATED_GATE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        r54_noop_modulated_gate=True,
        old_nonterminal_moving_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2 and backward head 3; R54-noop-modulated convex interpolation on stationary/cruise head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v9_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v9: 128u clean non-braking nonterminal Head-0 + deadlock-release & bounded [0.45,1.0) cruise gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v9 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v9 schema with deadlock-release & bounded cruise floor')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v9 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v9 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v9 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v9')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v9 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        deadlock_only_stat_release=True,
        nonterminal_old_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; learned gate on active-turn stationary and [0.45,1.0) cruise head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v10_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v10: 256u clean non-braking + stop-free-KL Head-0 & deadlock-releasing R54-noop-modulated gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v10 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = DEADLOCK_NOOP_MODULATED_CLEAN_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v10 schema with deadlock-releasing R54-noop-modulated gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v10 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v10 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v10 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v10')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v10 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        deadlock_r54_noop_modulated=True,
        old_nonterminal_moving_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; R54-noop-modulated convex gate on active-turn stationary and cruise head 3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v11_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v11: 256u clean nonbraking + stop-free-KL Head-0 & hemisphere-stat + bounded [0.45,1.0) cruise gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v11 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v11 schema with hemisphere-stat & bounded cruise gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v11 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v11 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v11 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v11')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v11 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        hemisphere_stat_release=True,
        old_nonterminal_moving_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; forward-hemisphere stationary release & [0.45,1.0) bounded cruise gate',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v12_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v12: in-band aligned nonbraking Head-0 & R119-pure-cruise dual-deadlock hemisphere gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v12 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v12 schema with dual-deadlock hemisphere & bounded cruise gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v12 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v12 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v12 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v12')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v12 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        cruise_only_dual_deadlock_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_aligned_moving_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; exact R54 parity on persistent-R101-deadlock stationary head 3; R119-pure-cruise [0.45,1.0) gate',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v13_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v13: soft-decel-free in-band aligned Head-0 & R119-pure-cruise dual-deadlock hemisphere gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v13 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v13 schema with dual-deadlock hemisphere & bounded cruise gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v13 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v13 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v13 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v13')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v13 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        cruise_only_dual_deadlock_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; exact R54 parity on persistent-R101-deadlock stationary head 3; R119-pure-cruise [0.45,1.0) gate',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v14_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v14: soft-decel-free Head-0 & inv-noop straight-cruise + stationary antiphase/deadlock hemisphere gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v14 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.inv_noop_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v14 schema with inv-noop cruise & stationary antiphase gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v14 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v14 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v14 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v14')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v14 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        inv_noop_cruise_antiphase_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; exact R54 parity on stationary R101-deadlock & antiphase reversals; 0.45*(1-p54_noop) cruise gate',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v15_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v15: soft-decel-free Head-0 & R125 bounded [0.45,1.0) cruise + stationary antiphase/deadlock hemisphere gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v15 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not candidate.corridor_yaw_gate.bounded_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.inv_noop_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v15 schema with bounded [0.45,1.0) cruise & stationary antiphase gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v15 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v15 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v15 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v15')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v15 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        bounded_cruise_antiphase_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R101 parity on heads 0..2, backward head 3, and R54-deadlock stationary head 3; exact R54 parity on stationary R101-deadlock & antiphase reversals; R125 pure-cruise [0.45,1.0) gate',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v16_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v16: stationary-turn-protected soft-decel-free Head-0 & R128 bounded-cruise antiphase gate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v16 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not getattr(candidate, 'stat_turn_aligned_head0_gate', False) or
            not candidate.corridor_yaw_gate.bounded_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.inv_noop_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v16 schema with stat-turn Head-0 protection & bounded-cruise antiphase gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v16 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v16 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v16 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v16')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v16 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        bounded_cruise_antiphase_hemisphere=True,
        stat_turn_aligned_head0_gate=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R54 Head-0 parity on unaligned same-side active stationary turns; exact R101 parity elsewhere on Head-0 and on heads 1..2; R128 bounded-cruise antiphase gate on Head-3',
        runtime_action_override=False,
    )
    return candidate, info


def initialize_v20_v17_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_model, root_v12_sha):
    """Initialize v20-v17: stationary-turn-protected Head-0 & straight-cruise/near-aligned/antiphase-protected CorridorResidualGate Head-3 over frozen v16/v12."""
    from .policy import NavigationPolicy

    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v20-v17 upgrade requires a verified v16 parent policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with verified root v12 model')

    v16_sd = v16_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v16_sd[name].cpu()):
            raise ValueError('v16 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if (candidate.schema != 'navigation-direct-goal-v20' or
            candidate.yaw_goal_residual is not None or
            candidate.corridor_yaw_gate is None or
            not getattr(candidate, 'stat_turn_aligned_head0_gate', False) or
            not candidate.corridor_yaw_gate.straight_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.bounded_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.inv_noop_cruise_antiphase_hemisphere or
            candidate.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere or
            candidate.corridor_yaw_gate.hemisphere_stat_release or
            candidate.corridor_yaw_gate.deadlock_r54_noop_modulated or
            candidate.corridor_yaw_gate.deadlock_only_stat_release or
            candidate.corridor_yaw_gate.noncruise_full_release or
            candidate.corridor_yaw_gate.r54_noop_modulated or
            candidate.corridor_yaw_gate.cruise_floor != BOUNDED_CRUISE_GATE_FLOOR):
        raise ValueError('Expected navigation-direct-goal-v20 v17 schema with stat-turn Head-0 protection & straight-cruise antiphase gate')

    receipt = candidate.load_state_dict(v16_sd, strict=False)
    expected_trainable = {k for k in candidate.state_dict() if k.startswith(V6_TRAINABLE_PREFIXES)}
    if receipt.unexpected_keys or set(receipt.missing_keys) != expected_trainable:
        raise ValueError('Unexpected v16 -> v20-v17 parameter migration keys')

    for name, value in v16_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited frozen v16 tensor changed or aliased: ' + name)

    if (torch.count_nonzero(candidate.forward_goal_residual.net[-1].weight) != 0 or
            torch.count_nonzero(candidate.forward_goal_residual.net[-1].bias) != 0):
        raise ValueError('v20-v17 forward residual output layer must be exact zero at initialization')
    if (torch.count_nonzero(candidate.corridor_yaw_gate.net[-1].weight) != 0 or
            not torch.allclose(candidate.corridor_yaw_gate.net[-1].bias.cpu(), torch.tensor([BOUNDED_CRUISE_GATE_INIT_BIAS]))):
        raise ValueError('v20-v17 corridor yaw gate output layer must have zero weight and BOUNDED_CRUISE_GATE_INIT_BIAS')

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != expected_trainable:
        raise ValueError('Only forward_goal_residual and corridor_yaw_gate may be trainable in v20-v17')

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.corridor_yaw_gate.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != CORRIDOR_GATE_PARAMS_EXPECTED:
        raise ValueError('Unexpected v20-v17 parameter counts')

    digest = frozen_digest(candidate)
    info = dict(
        version=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        all_v16_parameters_identical=True,
        root_v12_parameters_identical=True,
        frozen_sha256=digest,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        convex_corridor_gate_head3=True,
        straight_cruise_antiphase_hemisphere=True,
        stat_turn_aligned_head0_gate=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        clean_near_goal_forward_corr_mask=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        initialized=sorted(expected_trainable),
        trainable=trainable,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        initial_output='exact R54 Head-0 parity on unaligned same-side active stationary turns; straight-cruise/near-aligned/antiphase floor-released Head-3 gate',
        runtime_action_override=False,
    )
    return candidate, info


def compose_orthogonal_v20(
    fwd_v17_model, fwd_v17_saved, fwd_v17_sha,
    yaw_v20_model, yaw_v20_saved, yaw_v20_sha,
    *, parent_v16_model, parent_v16_sha, root_v12_sha,
):
    """0-update orthogonal composition of verified R107 Head-0 v17 and verified R115 Head-3 v20 over shared frozen R101 v16."""
    from .policy import NavigationPolicy

    for s in (fwd_v17_sha, yaw_v20_sha, parent_v16_sha, root_v12_sha):
        if not _is_sha256(s):
            raise ValueError('Exact 64-hex SHA256 identities required for orthogonal composition')
    if fwd_v17_sha == yaw_v20_sha:
        raise ValueError('Distinct verified forward v17 and yaw v20 checkpoints required')
    if (parent_v16_model.schema != 'navigation-direct-goal-v16' or
            parent_v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Verified frozen v16 parent model required')
    if (fwd_v17_model.schema != 'navigation-direct-goal-v17' or
            fwd_v17_saved.get('schema') != 'navigation-direct-goal-v17' or
            fwd_v17_model.architecture.get('navigation_forward_goal_residual') != V17_LOCALIZED_VERSION or
            fwd_v17_saved.get('parent_v16_sha256') != parent_v16_sha or
            fwd_v17_saved.get('parent_sha256') != root_v12_sha):
        raise ValueError('Forward donor must be a verified localized v17 checkpoint over the shared v16/v12 ancestry')
    if (yaw_v20_model.schema != 'navigation-direct-goal-v20' or
            yaw_v20_saved.get('schema') != 'navigation-direct-goal-v20' or
            yaw_v20_model.architecture.get('navigation_goal_forward_yaw_residual') != TRUST_CORRIDOR_VERSION or
            yaw_v20_saved.get('parent_v16_sha256') != parent_v16_sha or
            yaw_v20_saved.get('parent_sha256') != root_v12_sha):
        raise ValueError('Yaw donor must be a verified v20-v3 checkpoint over the shared v16/v12 ancestry')

    v16_sd = parent_v16_model.state_dict()
    fwd_sd = fwd_v17_model.state_dict()
    yaw_sd = yaw_v20_model.state_dict()
    for name, val16 in v16_sd.items():
        if not (torch.equal(val16.cpu(), fwd_sd[name].cpu()) and torch.equal(val16.cpu(), yaw_sd[name].cpu())):
            raise ValueError('Shared frozen v16 backbone mismatch between donors: ' + name)

    arch = copy.deepcopy(parent_v16_model.architecture)
    arch['navigation_goal_forward_yaw_residual'] = COMPOSED_VERSION
    candidate = NavigationPolicy(arch, input_channels=parent_v16_model.input_channels, seed=yaw_v20_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v20':
        raise ValueError('Expected navigation-direct-goal-v20 schema for composed policy')
    if not isinstance(candidate.forward_goal_residual, ForwardGoalResidual) or not candidate.forward_goal_residual.localized:
        raise ValueError('Composed v20-v4 must instantiate localized v17 ForwardGoalResidual ([0.465m, 0.850m])')

    merged = {}
    for name in candidate.state_dict():
        if name.startswith('forward_goal_residual.'):
            merged[name] = fwd_sd[name].detach().cpu().clone()
        elif name.startswith('yaw_goal_residual.'):
            merged[name] = yaw_sd[name].detach().cpu().clone()
        else:
            merged[name] = v16_sd[name].detach().cpu().clone()
    candidate.load_state_dict(merged, strict=True)
    candidate.requires_grad_(False)
    candidate.eval()

    for name, value in candidate.state_dict().items():
        src = fwd_sd[name] if name.startswith('forward_goal_residual.') else yaw_sd[name] if name.startswith('yaw_goal_residual.') else v16_sd[name]
        if not torch.equal(value.cpu(), src.cpu()) or (value.numel() and value.data_ptr() == src.data_ptr()):
            raise ValueError('Composed tensor mismatch or aliased donor tensor: ' + name)

    fwd_params = sum(p.numel() for p in candidate.forward_goal_residual.parameters())
    yaw_params = sum(p.numel() for p in candidate.yaw_goal_residual.parameters())
    if fwd_params != FWD_PARAMS_EXPECTED or yaw_params != YAW_CORRIDOR_PARAMS_EXPECTED:
        raise ValueError('Unexpected composed parameter counts')

    fwd_digest = _prefix_digest(candidate, 'forward_goal_residual.')
    yaw_digest = _prefix_digest(candidate, 'yaw_goal_residual.')
    if fwd_digest != _prefix_digest(fwd_v17_model, 'forward_goal_residual.'):
        raise ValueError('Forward residual digest mismatch with R107 v17 donor')
    if yaw_digest != _prefix_digest(yaw_v20_model, 'yaw_goal_residual.'):
        raise ValueError('Yaw residual digest mismatch with R115 v20-v3 donor')

    digest = frozen_digest(candidate)
    sub = dict(
        version=COMPOSED_VERSION,
        parent_v16_sha256=parent_v16_sha,
        root_v12_sha256=root_v12_sha,
        forward_source_v17_sha256=fwd_v17_sha,
        yaw_source_v20_sha256=yaw_v20_sha,
        frozen_sha256=digest,
        forward_residual_sha256=fwd_digest,
        yaw_residual_sha256=yaw_digest,
        forward_parameters=fwd_params,
        yaw_parameters=yaw_params,
        total_new_parameters=fwd_params + yaw_params,
        parking_boundary_metres=float(candidate.parking.boundary()),
        optimizer_updates=0,
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        r54_correct_expert_only_yaw_kl=True,
        r101_ymass_correct_expert_yaw_kl=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        yaw_cap_logits=TRUST_YAW_CAP_LOGITS,
        forward_envelope_spec='sigmoid((dist_m - 0.465) / 0.015) * sigmoid((0.850 - dist_m) / 0.060)',
        yaw_envelope_spec='sigmoid((dist_m - 0.530) / 0.015)',
        runtime_blending=False,
        rule_override=False,
    )
    return candidate, sub


def validate_goal_forward_yaw_receipt(model, receipt, sub):
    arch_ver = model.architecture.get('navigation_goal_forward_yaw_residual')
    if (model.schema != 'navigation-direct-goal-v20' or
            arch_ver not in SUPPORTED_VERSIONS or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified v20 goal-forward-yaw residual schema')
    if (receipt.get('supervised_recipe') != arch_ver or
            receipt.get('mode') != 'nonterminal-expert' or
            any(receipt.get(k) is not None for k in (
                'continuation', 'state_reference', 'proposal_guard',
                'retention_barrier', 'residual_head_composition',
                'forward_head_continuation', 'forward_head_midpoint',
                'forward_goal_residual_training', 'steering_recalibration_training',
                'non_cruise_steering_export',
            ))):
        raise ValueError('Unverified v20 goal-forward-yaw recipe fields')
    if not isinstance(sub, dict) or sub.get('version') != arch_ver:
        raise ValueError('Unverified v20 goal-forward-yaw sub-receipt')
    if not (_is_sha256(sub.get('parent_v16_sha256')) and _is_sha256(sub.get('root_v12_sha256'))):
        raise ValueError('Unverified v20 parent checkpoint identities')
    exp_yaw = expected_yaw_params(arch_ver)
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('forward_parameters') != FWD_PARAMS_EXPECTED or
            sub.get('yaw_parameters') != exp_yaw or
            sub.get('total_new_parameters') != FWD_PARAMS_EXPECTED + exp_yaw or
            sub.get('nonterminal_arrival_masking') is not True or
            sub.get('decoupled_dual_optimizers') is not True or
            (arch_ver not in (
                R54_CALIBRATED_HEAD3_VERSION, CONVEX_GATE_HEAD3_VERSION,
                NONCRUISE_BOUNDED_GATE_VERSION, P54_NOOP_MODULATED_GATE_VERSION,
                DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION, DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
                HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION, INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
                SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION, INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
                BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION, STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
                STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
            ) and sub.get('r54_correct_expert_only_yaw_kl') is not True) or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified v20 frozen digest or parameter accounting')
    if arch_ver in (
        CORRIDOR_VERSION, TRUST_CORRIDOR_VERSION, COMPOSED_VERSION,
        R54_CALIBRATED_HEAD3_VERSION, CONVEX_GATE_HEAD3_VERSION,
        NONCRUISE_BOUNDED_GATE_VERSION, P54_NOOP_MODULATED_GATE_VERSION,
        DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION, DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION, INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION, INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION, STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    ) and (
        sub.get('corridor_safe_yaw') is not True or
        sub.get('near_goal_yaw_cutoff_envelope') is not True
    ):
        raise ValueError('Unverified v20 corridor-safe yaw contract')
    if arch_ver in (TRUST_CORRIDOR_VERSION, COMPOSED_VERSION) and (
        sub.get('r101_ymass_correct_expert_yaw_kl') is not True or
        sub.get('yaw_cap_logits') != TRUST_YAW_CAP_LOGITS
    ):
        raise ValueError('Unverified v20 R101 ymass trust yaw contract')
    if arch_ver == R54_CALIBRATED_HEAD3_VERSION and (
        sub.get('no_double_counted_old_yaw_ce') is not True or
        sub.get('r54_old_expert_yaw_kl') is not True or
        sub.get('clean_near_goal_forward_corr_mask') is not True
    ):
        raise ValueError('Unverified v20-v5 R54-expert-KL Head-3 and clean approach-forward contract')
    if arch_ver in (
        CONVEX_GATE_HEAD3_VERSION, NONCRUISE_BOUNDED_GATE_VERSION,
        P54_NOOP_MODULATED_GATE_VERSION, DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        DEADLOCK_NOOP_MODULATED_CLEAN_VERSION, HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION, SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION, BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION, STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    ) and (
        sub.get('convex_corridor_gate_head3') is not True or
        sub.get('r54_correct_only_yaw_kl') is not True or
        sub.get('clean_near_goal_forward_corr_mask') is not True or
        sub.get('all_v16_parameters_frozen') is not True or
        type(sub.get('forward_updates')) is not int or
        not 1 <= sub.get('forward_updates') <= sub.get('stage_updates', 0)
    ):
        raise ValueError('Unverified v20 convex corridor-gate Head-3 and clean approach-forward contract')
    if arch_ver == NONCRUISE_BOUNDED_GATE_VERSION and (
        sub.get('noncruise_full_release') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v7 non-cruise full release & bounded cruise floor contract')
    if arch_ver == P54_NOOP_MODULATED_GATE_VERSION and (
        sub.get('r54_noop_modulated_gate') is not True or
        sub.get('old_nonterminal_moving_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v8 R54-noop-modulated gate & clean non-terminal Head-0 contract')
    if arch_ver == DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION and (
        sub.get('deadlock_only_stat_release') is not True or
        sub.get('nonterminal_old_head0_kl') is not True or
        sub.get('nonbraking_near_goal_old_h0_mask') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v9 deadlock-release bounded cruise gate & clean nonbraking Head-0 contract')
    if arch_ver == DEADLOCK_NOOP_MODULATED_CLEAN_VERSION and (
        sub.get('deadlock_r54_noop_modulated') is not True or
        sub.get('old_nonterminal_moving_head0_kl') is not True or
        sub.get('nonbraking_near_goal_old_h0_mask') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v10 deadlock-releasing R54-noop-modulated gate & clean moving-KL Head-0 contract')
    if arch_ver == HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION and (
        sub.get('hemisphere_stat_release') is not True or
        sub.get('old_nonterminal_moving_head0_kl') is not True or
        sub.get('nonbraking_near_goal_old_h0_mask') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v11 hemisphere-stat bounded-cruise gate & clean moving-KL Head-0 contract')
    if arch_ver == INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION and (
        sub.get('cruise_only_dual_deadlock_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_aligned_moving_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v12 in-band aligned Head-0 & cruise-only dual-deadlock hemisphere gate contract')
    if arch_ver == SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION and (
        sub.get('cruise_only_dual_deadlock_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_soft_decel_free_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v13 soft-decel-free in-band Head-0 & cruise-only dual-deadlock hemisphere gate contract')
    if arch_ver == INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION and (
        sub.get('inv_noop_cruise_antiphase_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_soft_decel_free_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v14 inv-noop straight-cruise & stationary antiphase hemisphere gate contract')
    if arch_ver == BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION and (
        sub.get('bounded_cruise_antiphase_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_soft_decel_free_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v15 bounded [0.45,1.0) cruise & stationary antiphase hemisphere gate contract')
    if arch_ver == STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION and (
        sub.get('stat_turn_aligned_head0_gate') is not True or
        sub.get('bounded_cruise_antiphase_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_soft_decel_free_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v16 stationary-turn-protected Head-0 & bounded-cruise antiphase gate contract')
    if arch_ver == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION and (
        sub.get('stat_turn_aligned_head0_gate') is not True or
        sub.get('straight_cruise_antiphase_hemisphere') is not True or
        sub.get('inband_aligned_nonbraking_head0') is not True or
        sub.get('old_nonterminal_soft_decel_free_head0_kl') is not True or
        sub.get('cruise_gate_floor') != BOUNDED_CRUISE_GATE_FLOOR
    ):
        raise ValueError('Unverified v20-v17 stationary-turn Head-0 & straight-cruise antiphase gate contract')
    if arch_ver == COMPOSED_VERSION:
        if (receipt.get('updates') != 0 or
                receipt.get('optimizer_updates') != 0 or
                sub.get('optimizer_updates') != 0 or
                not (_is_sha256(sub.get('forward_source_v17_sha256')) and _is_sha256(sub.get('yaw_source_v20_sha256'))) or
                sub.get('forward_source_v17_sha256') == sub.get('yaw_source_v20_sha256') or
                sub.get('forward_residual_sha256') != _prefix_digest(model, 'forward_goal_residual.') or
                sub.get('yaw_residual_sha256') != _prefix_digest(model, 'yaw_goal_residual.')):
            raise ValueError('Unverified v20-v4 orthogonal composition receipt')
    else:
        updates = receipt.get('updates')
        if type(updates) is not int or not 1 <= updates <= 384 or sub.get('stage_updates') != updates:
            raise ValueError('Unverified v20 update accounting')
