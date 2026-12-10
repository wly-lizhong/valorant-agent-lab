"""Zero-update headwise composition of verified sibling v16 residual policies.

Produces a single standard NavigationPolicy (navigation-direct-goal-v16) with
no runtime ensemble, no extra parameters, and no rule overrides.
"""
import copy
import torch

from .reference_retention import base_digest
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

VERSION = 'headwise-v16-residual-composition-v1'
EXPECTED_HEAD_SOURCES = {
    '0': 'forward_checkpoint',
    '1': 'steering_checkpoint',
    '2': 'steering_checkpoint',
    '3': 'steering_checkpoint',
}


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_composition_receipt(model, receipt, composition):
    if (model.schema != 'navigation-direct-goal-v16' or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified headwise residual composition schema')
    if (receipt.get('supervised_recipe') != VERSION or
            receipt.get('optimizer_updates') != 0 or
            any(receipt.get(k) is not None for k in ('continuation', 'state_reference', 'proposal_guard', 'retention_barrier'))):
        raise ValueError('Unverified headwise residual composition accounting')
    if (not isinstance(composition, dict) or
            composition.get('version') != VERSION or
            composition.get('optimizer_updates') != 0 or
            composition.get('head_sources') != EXPECTED_HEAD_SOURCES or
            composition.get('runtime_blending') is not False or
            composition.get('rule_override') is not False):
        raise ValueError('Unverified headwise residual composition provenance')
    s_sha = composition.get('steering_checkpoint_sha256')
    f_sha = composition.get('forward_checkpoint_sha256')
    p_sha = composition.get('parent_sha256')
    if not (_is_sha256(s_sha) and _is_sha256(f_sha) and _is_sha256(p_sha)) or s_sha == f_sha:
        raise ValueError('Unverified headwise residual source checkpoint identities')
    if (composition.get('frozen_sha256') != frozen_digest(model) or
            composition.get('base_sha256') != base_digest(model)):
        raise ValueError('Unverified headwise residual base/frozen digest')
    for key in ('steering_cumulative_updates', 'forward_cumulative_updates'):
        val = composition.get(key)
        if type(val) is not int or not 1 <= val <= 4096:
            raise ValueError('Unverified headwise residual source update count')


def compose_headwise_residual(
    steering_model,
    steering_saved,
    steering_sha,
    forward_model,
    forward_saved,
    forward_sha,
    *,
    parent_sha,
    source_sha,
):
    """Compose head 0 (forward) from forward_model and heads 1..3 from steering_model."""
    if not (_is_sha256(steering_sha) and _is_sha256(forward_sha) and _is_sha256(parent_sha) and _is_sha256(source_sha)):
        raise ValueError('Exact 64-hex SHA256 identities required')
    if steering_sha == forward_sha:
        raise ValueError('Distinct verified steering and forward checkpoints required')
    for m, sv in ((steering_model, steering_saved), (forward_model, forward_saved)):
        if (m.schema != 'navigation-direct-goal-v16' or
                sv.get('schema') != 'navigation-direct-goal-v16' or
                m.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
            raise ValueError('Both sources must be verified navigation-direct-goal-v16 models')
        if sv.get('parent_sha256') != parent_sha:
            raise ValueError('Source checkpoints do not share the exact frozen parent SHA')
    if (steering_model.architecture != forward_model.architecture or
            steering_model.input_channels != forward_model.input_channels or
            steering_saved.get('seed') != forward_saved.get('seed')):
        raise ValueError('Incompatible v16 architecture, channels, or initialization seed')
    digest = frozen_digest(steering_model)
    base = base_digest(steering_model)
    if frozen_digest(forward_model) != digest or base_digest(forward_model) != base:
        raise ValueError('Frozen inherited parameters differ between source models')

    sd_s = steering_model.state_dict()
    sd_f = forward_model.state_dict()
    if set(sd_s) != set(sd_f):
        raise ValueError('Source parameter inventory mismatch')

    composed_sd = {}
    for name, val_s in sd_s.items():
        val_f = sd_f[name]
        if val_s.shape != val_f.shape or val_s.dtype != val_f.dtype:
            raise ValueError('Source tensor shape/dtype mismatch: ' + name)
        if not torch.isfinite(val_s).all() or not torch.isfinite(val_f).all():
            raise ValueError('Nonfinite source tensor: ' + name)
        if name.startswith('state_action_residual.'):
            if name.startswith('state_action_residual.heads.0.'):
                composed_sd[name] = val_f.detach().cpu().clone()
            elif any(name.startswith(f'state_action_residual.heads.{h}.') for h in (1, 2, 3)):
                composed_sd[name] = val_s.detach().cpu().clone()
            else:
                raise ValueError('Unexpected residual parameter key: ' + name)
        else:
            if not torch.equal(val_s.cpu(), val_f.cpu()):
                raise ValueError('Frozen tensor mismatch on ' + name)
            composed_sd[name] = val_s.detach().cpu().clone()

    composed = copy.deepcopy(steering_model).cpu()
    composed.load_state_dict(composed_sd, strict=True)
    composed.requires_grad_(False).eval()
    if frozen_digest(composed) != digest or base_digest(composed) != base:
        raise ValueError('Composition mutated frozen base digest')

    tr_s = steering_saved['travel_training']
    tr_f = forward_saved['travel_training']
    s_updates = tr_s.get('cumulative_updates', tr_s.get('updates', steering_saved.get('updates')))
    f_updates = tr_f.get('cumulative_updates', tr_f.get('updates', forward_saved.get('updates')))
    if tr_s.get('backward_initialization') != tr_f.get('backward_initialization') or tr_s.get('backward_residual') != tr_f.get('backward_residual'):
        raise ValueError('Inherited backward adaptation metadata differs between sources')

    composition = dict(
        version=VERSION,
        steering_checkpoint_sha256=steering_sha,
        forward_checkpoint_sha256=forward_sha,
        parent_sha256=parent_sha,
        source_sha256=source_sha,
        frozen_sha256=digest,
        base_sha256=base,
        optimizer_updates=0,
        head_sources=dict(EXPECTED_HEAD_SOURCES),
        steering_cumulative_updates=s_updates,
        forward_cumulative_updates=f_updates,
        runtime_blending=False,
        rule_override=False,
    )
    travel_receipt = dict(
        mode=tr_s['mode'],
        version=tr_s['version'],
        supervised_recipe=VERSION,
        optimizer_updates=0,
        frozen_parameters_unchanged=True,
        frozen_sha256=digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL_VERSION,
        backward_initialization=copy.deepcopy(tr_s['backward_initialization']),
        backward_residual=tr_s['backward_residual'],
        parent_sha256=parent_sha,
        source_sha256=source_sha,
        residual_head_composition=composition,
    )
    validate_composition_receipt(composed, travel_receipt, composition)
    return composed, travel_receipt, composition
