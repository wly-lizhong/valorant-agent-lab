"""Zero-update v19 autoregressive non-cruise steering residual upgrade over verified v17.

Enables an exact inactive path on state_action_residual.heads.1..3 whenever the model's
own autoregressive forward prediction chosen[0] == 1 (forward cruise), matching R54's
BackwardResidual paradigm (exact inactive path outside its autoregressive category).
During stationary/post-backward turns (chosen[0] == 0, e.g. R56) and backward recovery
(chosen[0] == 2, e.g. R42), R107's full recovery steering remains active; during normal
forward cruising (chosen[0] == 1), steering/mode heads match R54/e40 bit-for-bit.
"""
import copy
import torch

from .forward_goal_residual import LOCALIZED_VERSION as GOAL_FWD_LOCALIZED
from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
from .travel import frozen_digest

VERSION = 'non-cruise-autoregressive-steering-residual-v1'


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def export_v19_from_v17(v17_model, v17_saved, v17_sha, *, root_v12_model, root_v12_sha, source_sha):
    from .policy import NavigationPolicy

    if not (_is_sha256(v17_sha) and _is_sha256(root_v12_sha) and _is_sha256(source_sha)):
        raise ValueError('Exact 64-hex v17, root v12, and source SHA256 required')
    if (v17_model.schema != 'navigation-direct-goal-v17' or
            v17_saved.get('schema') != 'navigation-direct-goal-v17' or
            v17_model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION or
            v17_model.architecture.get('navigation_forward_goal_residual') != GOAL_FWD_LOCALIZED):
        raise ValueError('v19 export requires a verified localized v17 source policy')
    if root_v12_model.schema != 'navigation-direct-goal-v12' or v17_saved.get('parent_sha256') != root_v12_sha:
        raise ValueError('v17 parent_sha256 mismatch with verified root v12 model')

    v17_sd = v17_model.state_dict()
    for name, val12 in root_v12_model.state_dict().items():
        if not torch.equal(val12.cpu(), v17_sd[name].cpu()):
            raise ValueError('v17 base tensor differs from root v12: ' + name)

    arch = copy.deepcopy(v17_model.architecture)
    arch['navigation_non_cruise_steering'] = VERSION
    candidate = NavigationPolicy(arch, input_channels=v17_model.input_channels, seed=v17_saved['seed'])
    if candidate.schema != 'navigation-direct-goal-v19' or candidate.non_cruise_steering is not True:
        raise ValueError('Expected navigation-direct-goal-v19 with non_cruise_steering enabled')

    cloned_sd = {k: v.detach().cpu().clone() for k, v in v17_sd.items()}
    candidate.load_state_dict(cloned_sd, strict=True)
    candidate.requires_grad_(False).eval()

    for name, value in v17_sd.items():
        other = candidate.state_dict()[name]
        if not torch.equal(value.cpu(), other.cpu()) or (value.numel() and value.data_ptr() == other.data_ptr()):
            raise ValueError('Exported v19 tensor changed or aliased: ' + name)

    if any(p.requires_grad for p in candidate.parameters()):
        raise ValueError('Zero-update v19 policy must have zero trainable parameters')

    digest = frozen_digest(candidate)
    tr_v17 = v17_saved['travel_training']
    sub = dict(
        version=VERSION,
        parent_v17_sha256=v17_sha,
        root_v12_sha256=root_v12_sha,
        source_sha256=source_sha,
        frozen_sha256=digest,
        optimizer_updates=0,
        all_v17_parameters_identical=True,
        total_parameters=sum(p.numel() for p in candidate.parameters()),
        autoregressive_condition='state_action_residual.heads.1..3 active iff chosen[0] != 1 (stationary/backward)',
        cruise_steering_path='exact R54/e40 base heads.1..3 when chosen[0] == 1',
        runtime_blending=False,
        rule_override=False,
    )
    travel_receipt = dict(
        mode=tr_v17['mode'],
        version=tr_v17['version'],
        supervised_recipe=VERSION,
        optimizer_updates=0,
        frozen_parameters_unchanged=True,
        frozen_sha256=digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL_VERSION,
        backward_initialization=copy.deepcopy(tr_v17['backward_initialization']),
        backward_residual=tr_v17['backward_residual'],
        parent_sha256=root_v12_sha,
        source_sha256=source_sha,
        non_cruise_steering_export=sub,
    )
    validate_non_cruise_steering_receipt(candidate, travel_receipt, sub)
    return candidate, travel_receipt, sub


def validate_non_cruise_steering_receipt(model, receipt, sub):
    if (model.schema != 'navigation-direct-goal-v19' or
            getattr(model, 'non_cruise_steering', False) is not True or
            model.architecture.get('navigation_non_cruise_steering') != VERSION or
            model.architecture.get('navigation_forward_goal_residual') != GOAL_FWD_LOCALIZED or
            model.architecture.get('navigation_state_action_residual') != STATE_RESIDUAL_VERSION):
        raise ValueError('Unverified v19 non-cruise steering schema')
    if (receipt.get('supervised_recipe') != VERSION or
            receipt.get('optimizer_updates') != 0 or
            any(receipt.get(k) is not None for k in (
                'continuation', 'state_reference', 'proposal_guard',
                'retention_barrier', 'residual_head_composition',
                'forward_head_continuation', 'forward_head_midpoint',
                'forward_goal_residual_training', 'steering_recalibration_training',
            ))):
        raise ValueError('Unverified v19 non-cruise steering recipe fields')
    if not isinstance(sub, dict) or sub.get('version') != VERSION:
        raise ValueError('Unverified v19 non-cruise steering sub-receipt')
    if not (_is_sha256(sub.get('parent_v17_sha256')) and _is_sha256(sub.get('root_v12_sha256')) and _is_sha256(sub.get('source_sha256'))):
        raise ValueError('Unverified v19 parent checkpoint identities')
    if (sub.get('frozen_sha256') != frozen_digest(model) or
            sub.get('optimizer_updates') != 0 or
            sub.get('all_v17_parameters_identical') is not True or
            sub.get('runtime_blending') is not False or
            sub.get('rule_override') is not False):
        raise ValueError('Unverified v19 frozen digest or zero-update accounting')
