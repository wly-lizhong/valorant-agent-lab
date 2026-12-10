"""Zero-init public localized near-goal residual on forward logits over a frozen v16 policy.

Consumes only frozen fusion features z [256] and public direct-goal-features-v1 [16]
(derived from pixel localization + public GoalSpec). No privileged truth, no route/waypoint,
and no hard runtime rule overrides. Localizes the forward residual smoothly to the public
near-goal arrival band via a differentiable two-sided sigmoid envelope and aligns training
supervision with travel.action_supervision(mode='nonterminal-expert') so <=0.50m terminal
full-NOOP frames do not leak premature-stop braking gradients into 0.51m-0.80m.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F

from .goal_encoding import relative_feedback_features
from .parking import PARKING_LOGIT
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

V1_VERSION = 'public-multiscale-goal-forward-residual-v1'
LOCALIZED_VERSION = 'public-localized-near-goal-forward-residual-v2'
VERSION = LOCALIZED_VERSION
SUPPORTED_VERSIONS = (V1_VERSION, LOCALIZED_VERSION)
GOAL_BASIS_SIZE = 24


def public_near_goal_features(goals):
    """Smooth multi-scale public goal geometry (no hard thresholds or privileged truth)."""
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    rel = relative_feedback_features(goals)
    fwd_m = goals[..., 0] * 25.0
    dist_m = goals[..., 2] * 25.0
    near_scales = (
        torch.tanh((dist_m - 0.45) / 0.10),
        torch.tanh((dist_m - 0.52) / 0.10),
        torch.tanh((dist_m - 0.65) / 0.15),
        torch.tanh((dist_m - 1.00) / 0.30),
        torch.tanh((fwd_m - 0.45) / 0.12),
        torch.tanh((fwd_m - 0.55) / 0.12),
        torch.tanh((fwd_m - 0.70) / 0.20),
        torch.tanh(fwd_m / 0.25) * goals[..., 4],
    )
    out = torch.cat([rel, torch.stack(near_scales, dim=-1)], dim=-1)
    if out.shape[-1] != GOAL_BASIS_SIZE:
        raise ValueError('Unexpected public goal basis dimension')
    return out


def public_near_goal_envelope(goals):
    """Smooth differentiable public near-goal bandpass envelope over visible distance (metres).

    Retains >92% strength across the 0.505m-0.700m near-goal pocket while decaying smoothly
    to <4.5e-5 by 1.45m and <5e-9 by 2.0m so mid/far-field trajectories match frozen R101.
    """
    if goals.shape[-1] != 16:
        raise ValueError('Expected public direct-goal-features-v1 (16 dims)')
    dist_m = goals[..., 2] * 25.0
    inner = torch.sigmoid((dist_m - 0.465) / 0.015)
    outer = torch.sigmoid((0.850 - dist_m) / 0.060)
    return (inner * outer)[..., None]


class ForwardGoalResidual(nn.Module):
    def __init__(self, *, localized=True):
        super().__init__()
        self.localized = bool(localized)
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
        if self.localized:
            delta = delta * public_near_goal_envelope(goals)
        return delta


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def unparked_supervision_mask(parking_module, actions, expert, valid, goals):
    """Legacy v1 mask: exclude terminal NOOP frames inside frozen learned parking boundary."""
    from .observation import NOOP
    from .travel import action_supervision

    base_mask = action_supervision(actions, expert, valid, goals, mode='all-expert')
    with torch.no_grad():
        park = (parking_module(goals[..., 2] * 25.0) >= PARKING_LOGIT) & valid.bool()
    terminal_noop = (actions == torch.tensor(NOOP, device=actions.device)).all(-1)
    return base_mask & ~(park & terminal_noop), park


def nonterminal_arrival_supervision_mask(parking_module, actions, expert, valid, goals):
    """v2 mask: exclude all <=0.50m arrival-zone terminal full-NOOP frames (nonterminal-expert).

    Removes both <=0.4586m dead-zone NOOPs and the 126 (0.4586m, 0.5000m] 8x-weighted
    terminal braking frames while keeping 100% of stationary turning frames (yaw != 4)
    and all active movement frames.
    """
    from .travel import action_supervision

    sup_mask = action_supervision(actions, expert, valid, goals, mode='nonterminal-expert')
    with torch.no_grad():
        park = (parking_module(goals[..., 2] * 25.0) >= PARKING_LOGIT) & valid.bool()
    return sup_mask, park


def r101_all_valid_old_head0_kl(student_logits0, teacher_logits0, valid, old_rows):
    """KL(teacher_h0 || student_h0) / 4 across all valid frames of retained old trajectories."""
    eligible = valid.bool() & old_rows[:, None].bool()
    denom = eligible.sum().clamp_min(1).float()
    logp = F.log_softmax(teacher_logits0.detach(), dim=-1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits0, dim=-1))).sum(dim=-1)
    return ((div * eligible).sum() / denom) / 4.0


def initialize_v17_from_v16(v16_model, v16_saved, v16_sha, *, root_v12_sha, version=VERSION):
    from .policy import NavigationPolicy

    if version not in SUPPORTED_VERSIONS:
        raise ValueError('Unsupported forward-goal residual version')
    if not (_is_sha256(v16_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v16 and root v12 SHA256 required')
    if (v16_model.schema != 'navigation-direct-goal-v16' or
            v16_saved.get('schema') != 'navigation-direct-goal-v16' or
            v16_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('v17 upgrade requires a verified v16 parent policy')
    if v16_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v16 parent_sha256 mismatch with root v12 SHA')

    arch = copy.deepcopy(v16_model.architecture)
    arch['navigation_forward_goal_residual'] = version
    candidate = NavigationPolicy(arch, input_channels=v16_model.input_channels, seed=v16_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v17':
        raise ValueError('Expected navigation-direct-goal-v17 schema')

    receipt = candidate.load_state_dict(v16_model.state_dict(), strict=False)
    new_keys = {k for k in candidate.state_dict() if k.startswith('forward_goal_residual.')}
    if receipt.unexpected_keys or set(receipt.missing_keys) != new_keys:
        raise ValueError('Unexpected v16 -> v17 parameter migration keys')
    for name, value in v16_model.state_dict().items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited v16 tensor changed or aliased: ' + name)

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if set(trainable) != new_keys:
        raise ValueError('Only forward_goal_residual parameters may be trainable in v17')

    digest = frozen_digest(candidate)
    info = dict(
        version=version,
        parent_v16_sha256=v16_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        parent_v16_parameters_identical=True,
        frozen_sha256=digest,
        initialized=sorted(new_keys),
        new_parameters=sum(p.numel() for p in candidate.forward_goal_residual.parameters()),
        trainable=trainable,
        initial_residual='exact zero',
        localized_near_goal_envelope=(version == LOCALIZED_VERSION),
        parking_boundary_metres=float(candidate.parking.boundary()),
        runtime_action_override=False,
    )
    return candidate, info


def validate_goal_forward_receipt(model, receipt, sub):
    arch_ver = model.architecture.get('navigation_forward_goal_residual')
    if (model.schema != 'navigation-direct-goal-v17' or
            arch_ver not in SUPPORTED_VERSIONS or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified v17 forward-goal residual schema')
    if (receipt.get('supervised_recipe') != arch_ver or
            any(receipt.get(k) is not None for k in (
                'continuation', 'state_reference', 'proposal_guard',
                'retention_barrier', 'residual_head_composition',
                'forward_head_continuation', 'forward_head_midpoint',
            ))):
        raise ValueError('Unverified v17 forward-goal residual recipe fields')
    if not isinstance(sub, dict) or sub.get('version') != arch_ver:
        raise ValueError('Unverified v17 forward-goal residual sub-receipt')
    if not (_is_sha256(sub.get('parent_v16_sha256')) and _is_sha256(sub.get('root_v12_sha256'))):
        raise ValueError('Unverified v17 parent checkpoint identities')
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('new_parameters') != 9091 or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified v17 frozen digest or parameter accounting')
    if arch_ver == V1_VERSION:
        if receipt.get('mode') != 'all-expert' or sub.get('unparked_terminal_masking') is not True:
            raise ValueError('Unverified v17-v1 supervision masking contract')
    else:
        if (receipt.get('mode') != 'nonterminal-expert' or
                sub.get('nonterminal_arrival_masking') is not True or
                sub.get('localized_near_goal_envelope') is not True):
            raise ValueError('Unverified v17-v2 localized nonterminal contract')
    updates = receipt.get('updates')
    if type(updates) is not int or not 1 <= updates <= 384 or sub.get('stage_updates') != updates:
        raise ValueError('Unverified v17 update accounting')
