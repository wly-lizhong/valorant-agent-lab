"""Warm proximal R54-KL calibration of steering/mode residual heads (v18) over frozen v17 R107.

Freezes 100% of the verified R107 v17 forward stack (R54 v12 base + R101 state_action_residual.heads.0
+ R107 localized forward_goal_residual). Supports both legacy zero-reset v18-v1 and warm-started
v18-v2 (initializing state_action_residual.heads.1..3 directly from R107 so update-0 matches R107
bit-for-bit across all four heads, then applying gentle proximal R54-KL corridor smoothing with the
official class-balanced yaw_weights).
"""
import copy
import torch
from torch.nn import functional as F

from .forward_goal_residual import LOCALIZED_VERSION as GOAL_FWD_LOCALIZED
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

V1_VERSION = 'r54-anchored-uniform-steering-recalibration-v1'
WARM_VERSION = 'r107-warm-r54-kl-steering-calibration-v2'
VERSION = WARM_VERSION
SUPPORTED_VERSIONS = (V1_VERSION, WARM_VERSION)
STEERING_PREFIXES = (
    'state_action_residual.heads.1.',
    'state_action_residual.heads.2.',
    'state_action_residual.heads.3.',
)


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def r54_all_valid_old_steering_kl(student_logits, teacher_logits, valid, old_rows):
    """Sum_{h in 1..3} KL(teacher_logits[h] || student_logits[h]) / 4 across all valid old frames."""
    if len(student_logits) != 4 or len(teacher_logits) != 4:
        raise ValueError('Four navigation action heads required')
    eligible = valid.bool() & old_rows[:, None].bool()
    denom = eligible.sum().clamp_min(1).float()
    total = student_logits[1].sum() * 0.0
    for h in (1, 2, 3):
        logp = F.log_softmax(teacher_logits[h].detach(), dim=-1)
        div = (logp.exp() * (logp - F.log_softmax(student_logits[h], dim=-1))).sum(dim=-1)
        total = total + (div * eligible).sum() / denom
    return total / 4.0


def initialize_v18_from_v17(v17_model, v17_saved, v17_sha, *, root_v12_model, root_v12_sha, version=VERSION):
    from .policy import NavigationPolicy

    if version not in SUPPORTED_VERSIONS:
        raise ValueError('Unsupported v18 steering calibration version')
    if not (_is_sha256(v17_sha) and _is_sha256(root_v12_sha)):
        raise ValueError('Exact 64-hex v17 and root v12 SHA256 required')
    if (v17_model.schema != 'navigation-direct-goal-v17' or
            v17_saved.get('schema') != 'navigation-direct-goal-v17' or
            v17_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION or
            v17_model.architecture.get('navigation_forward_goal_residual') != GOAL_FWD_LOCALIZED):
        raise ValueError('v18 steering calibration requires a verified localized v17 parent')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v17_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v17 parent_sha256 mismatch with verified root v12 model')

    v17_sd = v17_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v17_sd[name].cpu()):
            raise ValueError('v17 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v17_model.architecture)
    arch['navigation_steering_recalibration'] = version
    candidate = NavigationPolicy(arch, input_channels=v17_model.input_channels, seed=v17_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v18':
        raise ValueError('Expected navigation-direct-goal-v18 schema')

    warm = (version == WARM_VERSION)
    cand_sd = candidate.state_dict()
    merged = {}
    steering_keys = []
    for name, fresh_val in cand_sd.items():
        if name.startswith(STEERING_PREFIXES):
            steering_keys.append(name)
            merged[name] = v17_sd[name].detach().cpu().clone() if warm else fresh_val.detach().cpu().clone()
        else:
            merged[name] = v17_sd[name].detach().cpu().clone()
    candidate.load_state_dict(merged, strict=True)

    if not warm:
        for h in (1, 2, 3):
            out_layer = candidate.state_action_residual.heads[h][-1]
            if torch.count_nonzero(out_layer.weight) != 0 or torch.count_nonzero(out_layer.bias) != 0:
                raise ValueError('Reset steering residual output layer must be exact zero')

    for name, value in v17_sd.items():
        if not warm and name.startswith(STEERING_PREFIXES):
            continue
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Inherited v17 tensor changed or aliased: ' + name)

    trainable = [n for n, p in candidate.named_parameters() if p.requires_grad]
    if len(trainable) != 12 or set(trainable) != set(steering_keys):
        raise ValueError('Only state_action_residual.heads.1..3 may be trainable in v18')

    trainable_params = sum(p.numel() for p in candidate.parameters() if p.requires_grad)
    if trainable_params != 53391:
        raise ValueError('Unexpected v18 steering residual parameter count')

    digest = frozen_digest(candidate)
    info = dict(
        version=version,
        parent_v17_sha256=v17_sha,
        root_v12_sha256=root_v12_sha,
        schema=candidate.schema,
        frozen_sha256=digest,
        warm_from_parent_v17=warm,
        steering_tensors=sorted(steering_keys),
        trainable=trainable,
        trainable_parameters=trainable_params,
        frozen_forward_residual_parameters=16643 + 9091,
        initial_steering_output='exact R107 v17 parity' if warm else 'exact R54 v12 parity (zero residual output layers)',
        initial_forward_output='exact R107 v17 parity (frozen bit-for-bit)',
        runtime_action_override=False,
    )
    return candidate, info


def validate_steering_recalibration_receipt(model, receipt, sub):
    arch_ver = model.architecture.get('navigation_steering_recalibration')
    if (model.schema != 'navigation-direct-goal-v18' or
            arch_ver not in SUPPORTED_VERSIONS or
            model.architecture.get('navigation_forward_goal_residual') != GOAL_FWD_LOCALIZED or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified v18 steering recalibration schema')
    if (receipt.get('supervised_recipe') != arch_ver or
            receipt.get('mode') != 'nonterminal-expert' or
            any(receipt.get(k) is not None for k in (
                'continuation', 'state_reference', 'proposal_guard',
                'retention_barrier', 'residual_head_composition',
                'forward_head_continuation', 'forward_head_midpoint',
                'forward_goal_residual_training', 'non_cruise_steering_export',
            ))):
        raise ValueError('Unverified v18 steering recalibration recipe fields')
    if not isinstance(sub, dict) or sub.get('version') != arch_ver:
        raise ValueError('Unverified v18 steering recalibration sub-receipt')
    if not (_is_sha256(sub.get('parent_v17_sha256')) and _is_sha256(sub.get('root_v12_sha256'))):
        raise ValueError('Unverified v18 parent checkpoint identities')
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('trainable_parameters') != 53391 or
            sub.get('frozen_forward_residual_parameters') != 25734 or
            sub.get('nonterminal_arrival_masking') is not True or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified v18 frozen digest or parameter accounting')
    if arch_ver == V1_VERSION:
        if sub.get('uniform_yaw_weights') is not True:
            raise ValueError('Unverified v18-v1 uniform yaw contract')
    else:
        if (sub.get('warm_from_parent_v17') is not True or
                sub.get('official_yaw_weights') is not True or
                not _is_sha256(sub.get('weight_recipe_sha256'))):
            raise ValueError('Unverified v18-v2 warm proximal R54-KL contract')
    updates = receipt.get('updates')
    if type(updates) is not int or not 1 <= updates <= 384 or sub.get('stage_updates') != updates:
        raise ValueError('Unverified v18 update accounting')
