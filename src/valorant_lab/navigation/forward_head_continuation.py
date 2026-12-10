"""Bounded continuation of only state_action_residual.heads.0 from a verified v16 policy.

All base parameters and steering/mode residual heads (heads.1..3) stay frozen
bit-for-bit at the source v16 checkpoint. Produces a single standard v16 policy.
"""
import copy
import hashlib
import torch
from torch.nn import functional as F

from .reference_retention import base_digest
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

VERSION = 'r93-anchored-forward-residual-v1'
MIDPOINT_VERSION = 'forward-head-sibling-midpoint-v1'
FORWARD_PREFIX = 'state_action_residual.heads.0.'


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def non_forward_digest(model):
    """Digest of all tensors except state_action_residual.heads.0.* (includes heads.1..3 + base)."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith(FORWARD_PREFIX):
            continue
        v = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def initialize_forward_only_candidate(source_model, source_saved, source_sha, *, parent_sha):
    if not (_is_sha256(source_sha) and _is_sha256(parent_sha)):
        raise ValueError('Exact 64-hex source and parent SHA256 required')
    if (source_model.schema != 'navigation-direct-goal-v16' or
            source_saved.get('schema') != 'navigation-direct-goal-v16' or
            source_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Forward-head continuation requires a verified v16 source policy')
    if source_saved.get('parent_sha256') != parent_sha:
        raise ValueError('Source v16 checkpoint parent SHA mismatch')

    candidate = copy.deepcopy(source_model)
    candidate.requires_grad_(False)
    trainable = []
    for name, param in candidate.named_parameters():
        if name.startswith(FORWARD_PREFIX):
            param.requires_grad_(True)
            trainable.append(name)
    if len(trainable) != 4:
        raise ValueError('Expected exactly four Linear tensors in state_action_residual.heads.0')

    nf_digest = non_forward_digest(candidate)
    if nf_digest != non_forward_digest(source_model):
        raise ValueError('Non-forward digest mismatch at initialization')

    tr = source_saved['travel_training']
    prev_updates = tr.get('cumulative_updates', tr.get('updates', source_saved.get('updates')))
    if type(prev_updates) is not int or not 1 <= prev_updates <= 4096:
        raise ValueError('Verified positive source cumulative updates required')

    info = dict(
        version=VERSION,
        source_v16_sha256=source_sha,
        parent_sha256=parent_sha,
        frozen_sha256=frozen_digest(candidate),
        base_sha256=base_digest(candidate),
        non_forward_sha256=nf_digest,
        trainable=trainable,
        trainable_parameters=sum(p.numel() for p in candidate.parameters() if p.requires_grad),
        frozen_residual_parameters=sum(
            p.numel() for n, p in candidate.named_parameters()
            if n.startswith('state_action_residual.') and not n.startswith(FORWARD_PREFIX)
        ),
        source_cumulative_updates=prev_updates,
        runtime_blending=False,
        rule_override=False,
    )
    return candidate, info


def r93_correct_old_head0_kl(student_logits0, teacher_logits0, actions0, mask, weights, old_rows, denominator):
    """KL(teacher_h0 || student_h0) on old valid expert frames where teacher_h0 matches expert."""
    if not 0 < float(denominator) < float('inf'):
        raise ValueError('Positive fixed denominator required')
    logp = F.log_softmax(teacher_logits0.detach(), -1)
    div = (logp.exp() * (logp - F.log_softmax(student_logits0, -1))).sum(-1)
    correct = teacher_logits0.detach().argmax(-1) == actions0
    eligible = mask.bool() & old_rows[:, None].bool() & correct
    return ((div * weights * eligible).sum() / float(denominator)) / 4.0


def r93_reference_head0_kl(student_model, teacher_model, fusion_batch):
    """KL(teacher_h0(z) || student_h0(z)) / 4 on non-expert reference fusion features."""
    with torch.no_grad():
        t_logits0 = teacher_model.heads[0](fusion_batch) + teacher_model.state_action_residual(0, fusion_batch)
    s_logits0 = student_model.heads[0](fusion_batch) + student_model.state_action_residual(0, fusion_batch)
    return F.kl_div(F.log_softmax(s_logits0, -1), F.softmax(t_logits0.detach(), -1), reduction='batchmean') / 4.0


def validate_forward_continuation_receipt(model, receipt, sub):
    if (model.schema != 'navigation-direct-goal-v16' or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified forward-head continuation schema')
    if (receipt.get('supervised_recipe') != VERSION or
            any(receipt.get(k) is not None for k in ('continuation', 'state_reference', 'proposal_guard', 'retention_barrier', 'residual_head_composition'))):
        raise ValueError('Unverified forward-head continuation recipe fields')
    if not isinstance(sub, dict) or sub.get('version') != VERSION:
        raise ValueError('Unverified forward-head continuation sub-receipt')
    if not (_is_sha256(sub.get('source_v16_sha256')) and _is_sha256(sub.get('parent_sha256')) and _is_sha256(sub.get('reference_manifest_sha256'))):
        raise ValueError('Unverified forward-head continuation identities')
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('base_sha256') != base_digest(model) or
            sub.get('non_forward_sha256') != non_forward_digest(model)):
        raise ValueError('Unverified forward-head continuation frozen/steering digest')
    if (sub.get('trainable_parameters') != 16643 or
            sub.get('frozen_residual_parameters') != 53391 or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified forward-head continuation parameter accounting')
    updates = receipt.get('updates')
    if (type(updates) is not int or not 1 <= updates <= 384 or
            sub.get('stage_updates') != updates or
            type(sub.get('source_cumulative_updates')) is not int or sub['source_cumulative_updates'] <= 0 or
            sub.get('actual_reference_presentations') != 32 * updates):
        raise ValueError('Unverified forward-head continuation update accounting')


def validate_forward_midpoint_receipt(model, receipt, sub):
    if (model.schema != 'navigation-direct-goal-v16' or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified forward-head midpoint schema')
    if (receipt.get('supervised_recipe') != MIDPOINT_VERSION or
            receipt.get('optimizer_updates') != 0 or
            any(receipt.get(k) is not None for k in ('continuation', 'state_reference', 'proposal_guard', 'retention_barrier', 'residual_head_composition', 'forward_head_continuation'))):
        raise ValueError('Unverified forward-head midpoint recipe fields')
    if (not isinstance(sub, dict) or
            sub.get('version') != MIDPOINT_VERSION or
            sub.get('alpha') != 0.5 or
            sub.get('optimizer_updates') != 0 or
            sub.get('interpolated_parameters') != 16643 or
            sub.get('identical_frozen_residual_parameters') != 53391 or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified forward-head midpoint provenance')
    sha_a = sub.get('model_a_sha256')
    sha_b = sub.get('model_b_sha256')
    p_sha = sub.get('parent_sha256')
    if not (_is_sha256(sha_a) and _is_sha256(sha_b) and _is_sha256(p_sha)) or sha_a == sha_b:
        raise ValueError('Unverified forward-head midpoint checkpoint identities')
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('base_sha256') != base_digest(model) or
            sub.get('non_forward_sha256') != non_forward_digest(model)):
        raise ValueError('Unverified forward-head midpoint frozen/steering digest')


def interpolate_forward_siblings(model_a, saved_a, sha_a, model_b, saved_b, sha_b, *, parent_sha, source_sha):
    """Exact alpha=0.5 midpoint of two sibling v16 models that differ ONLY on state_action_residual.heads.0."""
    if not (_is_sha256(sha_a) and _is_sha256(sha_b) and _is_sha256(parent_sha) and _is_sha256(source_sha)):
        raise ValueError('Exact 64-hex SHA256 identities required')
    if sha_a == sha_b:
        raise ValueError('Distinct sibling v16 checkpoints required')
    for m, sv in ((model_a, saved_a), (model_b, saved_b)):
        if (m.schema != 'navigation-direct-goal-v16' or
                sv.get('schema') != 'navigation-direct-goal-v16' or
                m.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
            raise ValueError('Both siblings must be verified navigation-direct-goal-v16 models')
        if sv.get('parent_sha256') != parent_sha:
            raise ValueError('Sibling checkpoints do not share the exact parent SHA')
    if (model_a.architecture != model_b.architecture or
            model_a.input_channels != model_b.input_channels or
            saved_a.get('seed') != saved_b.get('seed')):
        raise ValueError('Incompatible v16 architecture, channels, or initialization seed')

    nf_a = non_forward_digest(model_a)
    fr_a = frozen_digest(model_a)
    bs_a = base_digest(model_a)
    if (non_forward_digest(model_b) != nf_a or
            frozen_digest(model_b) != fr_a or
            base_digest(model_b) != bs_a):
        raise ValueError('Siblings differ outside state_action_residual.heads.0')

    sd_a = model_a.state_dict()
    sd_b = model_b.state_dict()
    if set(sd_a) != set(sd_b):
        raise ValueError('Parameter inventory mismatch')

    mixed_sd = {}
    any_diff = False
    for name, val_a in sd_a.items():
        val_b = sd_b[name]
        if val_a.shape != val_b.shape or val_a.dtype != val_b.dtype:
            raise ValueError('Tensor shape/dtype mismatch: ' + name)
        if not torch.isfinite(val_a).all() or not torch.isfinite(val_b).all():
            raise ValueError('Nonfinite source tensor: ' + name)
        ca, cb = val_a.detach().cpu(), val_b.detach().cpu()
        if name.startswith(FORWARD_PREFIX):
            if not torch.equal(ca, cb):
                any_diff = True
            mixed_sd[name] = torch.lerp(ca, cb, 0.5)
        else:
            if not torch.equal(ca, cb):
                raise ValueError('Non-forward tensor differs on ' + name)
            mixed_sd[name] = ca.clone()
    if not any_diff:
        raise ValueError('Forward residual heads are identical; midpoint degenerate')

    midpoint = copy.deepcopy(model_a).cpu()
    midpoint.load_state_dict(mixed_sd, strict=True)
    midpoint.requires_grad_(False).eval()
    if (non_forward_digest(midpoint) != nf_a or
            frozen_digest(midpoint) != fr_a or
            base_digest(midpoint) != bs_a):
        raise ValueError('Midpoint mutated frozen base or steering heads')

    tr_a = saved_a['travel_training']
    tr_b = saved_b['travel_training']
    if tr_a.get('backward_initialization') != tr_b.get('backward_initialization') or tr_a.get('backward_residual') != tr_b.get('backward_residual'):
        raise ValueError('Inherited backward adaptation metadata differs')

    sub = dict(
        version=MIDPOINT_VERSION,
        alpha=0.5,
        selection='single preregistered midpoint on forward residual head only; no sweep',
        model_a_sha256=sha_a,
        model_b_sha256=sha_b,
        parent_sha256=parent_sha,
        source_sha256=source_sha,
        frozen_sha256=fr_a,
        base_sha256=bs_a,
        non_forward_sha256=nf_a,
        optimizer_updates=0,
        interpolated_parameters=16643,
        identical_frozen_residual_parameters=53391,
        runtime_blending=False,
        rule_override=False,
    )
    travel_receipt = dict(
        mode=tr_a['mode'],
        version=tr_a['version'],
        supervised_recipe=MIDPOINT_VERSION,
        optimizer_updates=0,
        frozen_parameters_unchanged=True,
        frozen_sha256=fr_a,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL_VERSION,
        backward_initialization=copy.deepcopy(tr_a['backward_initialization']),
        backward_residual=tr_a['backward_residual'],
        parent_sha256=parent_sha,
        source_sha256=source_sha,
        forward_head_midpoint=sub,
    )
    validate_forward_midpoint_receipt(midpoint, travel_receipt, sub)
    return midpoint, travel_receipt, sub
