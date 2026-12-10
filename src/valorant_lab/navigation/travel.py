"""Versioned action supervision with frozen learned parking; no action rules."""
import hashlib
import copy
import math
import torch
from ..sequence.contract import NOOP

VERSION='frozen-memory-v1'
FORWARD_VERSION='forward-head-only-v1'
OUTPUT_VERSION='output-heads-only-v1'
BACKWARD_INITIALIZATION='unseen-backward-midpoint-v1'
TRAINABLE=('goal_embedding.','fusion.','heads.','condition.')


def initialize_candidate(parent, seed, *, continue_v7=False):
    """Explicitly continue verified v7 weights, without resetting learned heads.

    The caller loads the parent through the checkpoint receipt validator first.
    Legacy v6 migration retains its original behavior and remains the default.
    Optimizer state is intentionally not copied; this is a new bounded recipe.
    """
    if not continue_v7:
        return parent.with_travel_conditioning(seed)
    if (parent.schema != 'navigation-direct-goal-v7' or
            parent.architecture.get('navigation_travel_conditioning') != VERSION):
        raise ValueError('Explicit continuation requires the verified full-scope v7 parent')
    model = copy.deepcopy(parent)
    configure_trainable(model)
    before, after = parent.state_dict(), model.state_dict()
    if set(before) != set(after) or any(not torch.equal(v, after[k]) for k, v in before.items()):
        raise ValueError('Continuation changed parent tensors')
    if any(v.numel() and v.data_ptr() == after[k].data_ptr() for k, v in before.items()):
        raise ValueError('Continuation must not alias read-only parent tensors')
    return model, dict(schema=model.schema, mode='continue-verified-v7',
        parent_parameters_identical=True, initialized=[], optimizer_state='fresh',
        frozen_sha256=frozen_digest(model),
        trainable=[n for n, p in model.named_parameters() if p.requires_grad],
        runtime_action_override='unchanged learned parking only')


def initialize_output_candidate(parent):
    """Exact v7 parameters, with all shared representation/conditions frozen.

    No logits are reset or offset. This new training scope permits a separately
    registered output-layer rate without updating memory or shared features.
    """
    if (parent.schema!='navigation-direct-goal-v7' or
            parent.architecture.get('navigation_travel_conditioning')!=VERSION):
        raise ValueError('Output adaptation requires the verified v7 parent')
    model=copy.deepcopy(parent)
    model.architecture['navigation_travel_conditioning']=OUTPUT_VERSION
    model.schema='navigation-direct-goal-v9';configure_trainable(model)
    before,after=parent.state_dict(),model.state_dict()
    if set(before)!=set(after) or any(not torch.equal(v,after[k]) for k,v in before.items()):
        raise ValueError('Output adaptation changed initialization')
    if any(v.numel() and v.data_ptr()==after[k].data_ptr() for k,v in before.items()):
        raise ValueError('Candidate aliases the parent')
    return model,dict(schema=model.schema,mode=OUTPUT_VERSION,parent_parameters_identical=True,
        initialized=[],optimizer_state='fresh',frozen_sha256=frozen_digest(model),
        trainable=[n for n,p in model.named_parameters() if p.requires_grad],
        runtime_action_override='unchanged learned parking only')


def initialize_unseen_backward_candidate(parent, *, old_backward_frames, new_backward_frames):
    """Reinitialize only an explicitly audited, previously unseen output class."""
    if (type(old_backward_frames) is not int or old_backward_frames!=0 or
            type(new_backward_frames) is not int or new_backward_frames<=0):
        raise ValueError('Unseen backward initialization requires zero old and positive new expert labels')
    model,receipt=initialize_output_candidate(parent)
    head=model.heads[0]
    if head.out_features!=3:raise ValueError('Expected none/forward/backward action order')
    with torch.no_grad():
        head.weight[2].copy_(head.weight[:2].mean(0))
        head.bias[2].copy_(head.bias[:2].mean()-math.log(2.))
    before,after=parent.state_dict(),model.state_dict()
    changed_rows={'heads.0.weight','heads.0.bias'}
    if any(not torch.equal(value,after[name]) for name,value in before.items() if name not in changed_rows):
        raise ValueError('Unseen-class initialization changed unrelated parameters')
    if any(not torch.equal(before[name][:2],after[name][:2]) for name in changed_rows):
        raise ValueError('Retained action rows changed')
    model.architecture['navigation_backward_initialization']=BACKWARD_INITIALIZATION
    model.schema='navigation-direct-goal-v10'
    initialization=dict(version=BACKWARD_INITIALIZATION,old_backward_frames=old_backward_frames,
        new_backward_frames=new_backward_frames,weight_rule='mean-retained-rows',bias_margin=math.log(2.),
        changed_rows=['heads.0.weight[2]','heads.0.bias[2]'])
    receipt.update(schema=model.schema,parent_parameters_identical=False,
        initialized=initialization['changed_rows'],backward_initialization=initialization,
        retained_rows_identical=True,reference_model='original parent; no initialization applied')
    return model,receipt


def restore_retained_forward_rows(parent, adapted):
    """Zero-update diagnostic: restore only stop/forward rows from verified v7.

    The trained backward row and remaining output heads stay from v10. This
    is one fixed parameter selection, never a per-frame action override.
    """
    expected=copy.deepcopy(parent.architecture)
    expected['navigation_travel_conditioning']=OUTPUT_VERSION
    expected['navigation_backward_initialization']=BACKWARD_INITIALIZATION
    if (parent.schema!='navigation-direct-goal-v7' or
            parent.architecture.get('navigation_travel_conditioning')!=VERSION or
            adapted.schema!='navigation-direct-goal-v10' or
            adapted.architecture!=expected or parent.input_channels!=adapted.input_channels):
        raise ValueError('Exact v7 parent and matching v10 adaptation required')
    original,trained=parent.state_dict(),adapted.state_dict()
    if set(original)!=set(trained):raise ValueError('Parameter inventory mismatch')
    for name,value in original.items():
        other=trained[name]
        if value.shape!=other.shape or value.dtype!=other.dtype:
            raise ValueError('Parameter shape/dtype mismatch')
        if not torch.isfinite(value).all() or not torch.isfinite(other).all():
            raise ValueError('Nonfinite diagnostic source')
        if not name.startswith('heads.') and not torch.equal(value,other):
            raise ValueError('Shared parameters differ; cannot isolate output rows')
    model=copy.deepcopy(adapted)
    with torch.no_grad():
        model.heads[0].weight[:2].copy_(parent.heads[0].weight[:2])
        model.heads[0].bias[:2].copy_(parent.heads[0].bias[:2])
    after=model.state_dict()
    for name,value in trained.items():
        if name in ('heads.0.weight','heads.0.bias'):
            if not torch.equal(after[name][:2],original[name][:2]) or not torch.equal(after[name][2:],value[2:]):
                raise ValueError('Incorrect row restoration')
        elif not torch.equal(after[name],value):raise ValueError('Unselected parameter changed')
        if after[name].numel() and after[name].data_ptr() in (value.data_ptr(),original[name].data_ptr()):
            raise ValueError('Diagnostic model aliases retained source')
    return model,dict(version='retained-forward-rows-diagnostic-v1',optimizer_updates=0,
        restored=['heads.0.weight[:2]','heads.0.bias[:2]'],
        unchanged_from_adapted='all other tensors and rows',
        runtime_action_override=False,not_a_promotion=True)


def interpolate_candidate(parent, adapted, alpha):
    """A single fixed parameter-space diagnostic, not runtime policy mixing.

    Frozen tensors must already agree exactly. This cannot introduce a rule
    actor, select models per task, or average their recurrent states.
    """
    if not 0 <= alpha <= 1:
        raise ValueError('Interpolation fraction outside unit interval')
    if (parent.schema != 'navigation-direct-goal-v7' or adapted.schema != parent.schema or
            parent.architecture != adapted.architecture or
            parent.input_channels != adapted.input_channels or
            parent.architecture.get('navigation_travel_conditioning') != VERSION):
        raise ValueError('Exact compatible full-scope v7 models required')
    if frozen_digest(parent) != frozen_digest(adapted):
        raise ValueError('Interpolation cannot change frozen components')
    model, _ = initialize_candidate(parent, 0, continue_v7=True)
    a, z = parent.state_dict(), adapted.state_dict()
    if set(a) != set(z): raise ValueError('Different parameter inventory')
    mixed = {}
    for name, value in a.items():
        other = z[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError('Different parameter shape or dtype')
        if name.startswith(TRAINABLE):
            if not torch.isfinite(value).all() or not torch.isfinite(other).all():
                raise ValueError('Nonfinite source parameters')
            mixed[name] = value.clone() if alpha == 0 else other.clone() if alpha == 1 else torch.lerp(value, other, alpha)
        else:
            if not torch.equal(value, other):raise ValueError('Frozen tensor mismatch')
            mixed[name] = value.clone()
    model.load_state_dict(mixed, strict=True)
    return model


def trainable_prefixes(model):
    goal_fwd_yaw=model.architecture.get('navigation_goal_forward_yaw_residual')
    if goal_fwd_yaw is not None:
        from .goal_forward_yaw_residual import SUPPORTED_VERSIONS as V20_VERSIONS, trainable_prefixes_for_v20
        if goal_fwd_yaw not in V20_VERSIONS or model.schema!='navigation-direct-goal-v20':
            raise ValueError('Unknown v20 goal-forward-yaw residual protocol')
        return trainable_prefixes_for_v20(goal_fwd_yaw)
    non_cruise=model.architecture.get('navigation_non_cruise_steering')
    if non_cruise is not None:
        from .non_cruise_steering import VERSION as NON_CRUISE_VERSION
        if non_cruise!=NON_CRUISE_VERSION or model.schema!='navigation-direct-goal-v19':
            raise ValueError('Unknown non-cruise steering protocol')
        return ()
    steer_recal=model.architecture.get('navigation_steering_recalibration')
    if steer_recal is not None:
        from .steering_recalibration import SUPPORTED_VERSIONS as STEER_RECAL_VERSIONS, STEERING_PREFIXES
        if steer_recal not in STEER_RECAL_VERSIONS or model.schema!='navigation-direct-goal-v18':
            raise ValueError('Unknown steering recalibration')
        return STEERING_PREFIXES
    fwd_goal=model.architecture.get('navigation_forward_goal_residual')
    if fwd_goal is not None:
        from .forward_goal_residual import SUPPORTED_VERSIONS as GOAL_FWD_VERSIONS
        if fwd_goal not in GOAL_FWD_VERSIONS or model.schema!='navigation-direct-goal-v17':
            raise ValueError('Unknown forward-goal residual')
        return ('forward_goal_residual.',)
    state_residual=model.architecture.get('navigation_state_action_residual')
    if state_residual is not None:
        from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
        if state_residual!=STATE_RESIDUAL_VERSION or model.schema!='navigation-direct-goal-v16':
            raise ValueError('Unknown frozen-state action residual')
        return ('state_action_residual.',)
    recalibration=model.architecture.get('navigation_backward_recalibration')
    if recalibration is not None:
        from .backward_recalibration import VERSION as RECALIBRATION_VERSION
        if recalibration!=RECALIBRATION_VERSION or model.schema!='navigation-direct-goal-v15':
            raise ValueError('Unknown backward recalibration')
        return ('backward_residual.',)
    adaptation=model.architecture.get('navigation_condition_adaptation')
    if adaptation is not None:
        from .condition_adaptation import VERSION as CONDITION_VERSION
        if adaptation!=CONDITION_VERSION or model.schema!='navigation-direct-goal-v14':
            raise ValueError('Unknown condition adaptation')
        return ('fusion.','heads.')
    continuation=model.architecture.get('navigation_head_continuation')
    if continuation is not None:
        from .retained_heads import VERSION as HEAD_VERSION
        if continuation!=HEAD_VERSION or model.schema!='navigation-direct-goal-v13':
            raise ValueError('Unknown retained head continuation')
        return ('heads.',)
    residual=model.architecture.get('navigation_backward_residual')
    if residual is not None:
        from .backward_residual import VERSION as RESIDUAL_VERSION
        if residual!=RESIDUAL_VERSION:raise ValueError('Unknown backward residual')
        return ('backward_residual.',)
    constraint=model.architecture.get('navigation_backward_constraint')
    if constraint is not None:
        from .backward_constraint import VERSION as ROW_VERSION
        if constraint!=ROW_VERSION:raise ValueError('Unknown backward row constraint')
        return ('heads.0.',)
    version=model.architecture.get('navigation_travel_conditioning')
    if version==VERSION:return TRAINABLE
    if version==FORWARD_VERSION:return ('heads.0.',)
    if version==OUTPUT_VERSION:return ('heads.',)
    raise ValueError('Explicit travel parameter scope required')


def configure_trainable(model):
    model.requires_grad_(False)
    prefixes=trainable_prefixes(model)
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith(prefixes))


def frozen_digest(model):
    """All non-adapted tensors, including parking, normalization and buffers."""
    h=hashlib.sha256()
    prefixes=trainable_prefixes(model)
    for name,value in sorted(model.state_dict().items()):
        if model.architecture.get('navigation_backward_constraint'):
            if name in ('heads.0.weight','heads.0.bias'):value=value[:2]
        elif name.startswith(prefixes):continue
        v=value.detach().cpu().contiguous()
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def action_supervision(actions,expert,valid,goals,*,mode):
    if mode not in ('all-expert','nonterminal-expert'):raise ValueError('Unknown travel objective')
    if actions.shape[:-1]!=expert.shape or valid.shape!=expert.shape or actions.shape[-1]!=8:
        raise ValueError('Aligned action and expert masks required')
    mask=expert.bool()&valid.bool()
    terminal=(actions==torch.tensor(NOOP,device=actions.device)).all(-1)
    # This protocol is only for audited terminal NOOP labels. Do not silently
    # discard legitimate waiting elsewhere if future datasets contain it.
    if (mask&terminal&(goals[...,2]*25>.50001)).any():
        raise ValueError('Nonterminal NOOP requires a different label contract')
    return mask if mode=='all-expert' else mask&~terminal


def validate_receipt(model,receipt):
    goal_fwd_yaw=receipt.get('goal_forward_yaw_training')
    if goal_fwd_yaw is not None:
        from .goal_forward_yaw_residual import SUPPORTED_VERSIONS as V20_VERSIONS, validate_goal_forward_yaw_receipt
        validate_goal_forward_yaw_receipt(model,receipt,goal_fwd_yaw)
    elif receipt.get('supervised_recipe') in ('public-approach-forward-and-smooth-yaw-residual-v1','public-approach-forward-and-corridor-smooth-yaw-v2','public-approach-forward-and-r101-trust-smooth-yaw-v3','orthogonal-r107-forward-r115-smooth-yaw-v4','public-clean-approach-forward-and-r54-expert-kl-head3-v5','public-clean-approach-forward-and-convex-corridor-gate-head3-v6','public-clean-approach-forward-and-noncruise-full-bounded-cruise-gate-v7','public-clean-nonterminal-forward-and-r54-noop-modulated-gate-v8','public-clean-nonterminal-forward-and-deadlock-release-bounded-cruise-gate-v9','public-clean-nonbraking-moving-kl-fwd-and-deadlock-r54-noop-gate-v10','public-clean-moving-kl-fwd-and-hemisphere-stat-bounded-cruise-gate-v11','public-inband-aligned-fwd-and-cruise-only-dual-deadlock-hemisphere-gate-v12','public-soft-decel-free-inband-fwd-and-cruise-dual-deadlock-hemisphere-gate-v13','public-soft-decel-free-fwd-and-inv-noop-cruise-antiphase-gate-v14','public-soft-decel-free-fwd-and-bounded-cruise-antiphase-gate-v15','public-stat-turn-protected-fwd-and-bounded-cruise-antiphase-gate-v16','public-stat-turn-head0-and-straight-cruise-antiphase-gate-v17'):
        raise ValueError('Missing v20 goal-forward-yaw training receipt')
    non_cruise=receipt.get('non_cruise_steering_export')
    if non_cruise is not None:
        from .non_cruise_steering import validate_non_cruise_steering_receipt
        validate_non_cruise_steering_receipt(model,receipt,non_cruise)
    elif receipt.get('supervised_recipe')=='non-cruise-autoregressive-steering-residual-v1':
        raise ValueError('Missing non-cruise steering export receipt')
    steer_recal=receipt.get('steering_recalibration_training')
    if steer_recal is not None:
        from .steering_recalibration import validate_steering_recalibration_receipt
        validate_steering_recalibration_receipt(model,receipt,steer_recal)
    elif receipt.get('supervised_recipe') in ('r54-anchored-uniform-steering-recalibration-v1','r107-warm-r54-kl-steering-calibration-v2'):
        raise ValueError('Missing steering recalibration training receipt')
    goal_fwd=receipt.get('forward_goal_residual_training')
    if goal_fwd is not None:
        from .forward_goal_residual import validate_goal_forward_receipt
        validate_goal_forward_receipt(model,receipt,goal_fwd)
    elif receipt.get('supervised_recipe') in ('public-multiscale-goal-forward-residual-v1','public-localized-near-goal-forward-residual-v2'):
        raise ValueError('Missing forward-goal residual training receipt')
    composition=receipt.get('residual_head_composition')
    if composition is not None:
        from .residual_head_composition import validate_composition_receipt
        validate_composition_receipt(model,receipt,composition)
    elif receipt.get('supervised_recipe')=='headwise-v16-residual-composition-v1':
        raise ValueError('Missing headwise residual composition receipt')
    fwd_cont=receipt.get('forward_head_continuation')
    if fwd_cont is not None:
        from .forward_head_continuation import validate_forward_continuation_receipt
        validate_forward_continuation_receipt(model,receipt,fwd_cont)
    elif receipt.get('supervised_recipe')=='r93-anchored-forward-residual-v1':
        raise ValueError('Missing forward-head continuation receipt')
    fwd_mid=receipt.get('forward_head_midpoint')
    if fwd_mid is not None:
        from .forward_head_continuation import validate_forward_midpoint_receipt
        validate_forward_midpoint_receipt(model,receipt,fwd_mid)
    elif receipt.get('supervised_recipe')=='forward-head-sibling-midpoint-v1':
        raise ValueError('Missing forward-head midpoint receipt')
    if receipt.get('continuation') is not None:
        from .residual_continuation import validate_stage_accounting
        validate_stage_accounting(receipt)
    state_reference=receipt.get('state_reference')
    proposal_guard=receipt.get('proposal_guard')
    if proposal_guard is not None:
        from .proposal_guard import validate_guard_receipt
        validate_guard_receipt(proposal_guard,receipt.get('updates'))
        if state_reference is None or receipt.get('supervised_recipe')!='matched-correction-state-reference-v2':
            raise ValueError('Proposal guard requires its explicit reference recipe')
    elif receipt.get('supervised_recipe')=='matched-correction-state-reference-v2':
        raise ValueError('Missing optimizer proposal guard receipt')
    if state_reference is not None:
        from .reference_retention import base_digest
        expected_recipe='matched-correction-state-reference-v1' if proposal_guard is None else 'matched-correction-state-reference-v2'
        presentations_steps=receipt.get('updates',-1) if proposal_guard is None else proposal_guard['proposals']
        if (model.schema!='navigation-direct-goal-v16' or
                receipt.get('supervised_recipe')!=expected_recipe or
                state_reference.get('version')!='owned-state-and-backward-consistency-v1' or
                state_reference.get('base_sha256')!=base_digest(model) or
                state_reference.get('expert_labels_added')!=0 or
                state_reference.get('owned_state_kl_coefficient')!=.5 or
                state_reference.get('old_correct_backward_kl_coefficient')!=.5 or
                state_reference.get('reference_states_per_update')!=32 or
                state_reference.get('actual_reference_presentations')!=32*presentations_steps or
                not 0<state_reference.get('actual_reference_presentations',0)<=state_reference.get('max_reference_presentations',0) or
                len(state_reference.get('manifest_sha256',''))!=64):
            raise ValueError('Unverified actual-state reference consistency recipe')
    elif receipt.get('supervised_recipe')=='matched-correction-state-reference-v1':
        raise ValueError('Missing actual-state reference consistency receipt')
    barrier=receipt.get('retention_barrier')
    if barrier is not None:
        from .retention import MARGIN_BARRIER_VERSION
        if (receipt.get('supervised_recipe')!='matched-correction-retention-v3' or
                barrier!=dict(version=MARGIN_BARRIER_VERSION,coefficient=1.,margin_cap=1.,
                    reduction='max over old eligible batch/time, mean over four heads') or
                receipt.get('anchor_mask')!='reference-correct-expert-heads-v1' or
                not (model.architecture.get('navigation_condition_adaptation') or
                     model.architecture.get('navigation_state_action_residual'))):
            raise ValueError('Unverified margin-preservation recipe')
    elif receipt.get('supervised_recipe')=='matched-correction-retention-v3':
        raise ValueError('Missing margin-preservation receipt')
    state_residual=model.architecture.get('navigation_state_action_residual')
    if state_residual is not None:
        from .state_action_residual import VERSION as STATE_RESIDUAL_VERSION
        if (state_residual!=STATE_RESIDUAL_VERSION or
                receipt.get('state_action_residual')!=STATE_RESIDUAL_VERSION or
                receipt.get('all_parent_tensors_unchanged') is not True):
            raise ValueError('Unverified frozen-state action residual')
    elif receipt.get('state_action_residual') is not None:
        raise ValueError('State residual receipt does not match architecture')
    if (receipt.get('version')!=model.architecture.get('navigation_travel_conditioning')
            or receipt.get('version') not in (VERSION,FORWARD_VERSION,OUTPUT_VERSION)
            or receipt.get('mode') not in ('all-expert','nonterminal-expert')
            or receipt.get('frozen_parameters_unchanged') is not True
            or receipt.get('frozen_sha256')!=frozen_digest(model)
            or receipt.get('parking_parent_verified') is not True):
        raise ValueError('Unverified travel checkpoint')
    initialization=model.architecture.get('navigation_backward_initialization')
    if initialization is not None:
        details=receipt.get('backward_initialization',{})
        if (initialization!=BACKWARD_INITIALIZATION or details.get('version')!=initialization or
                details.get('old_backward_frames')!=0 or type(details.get('old_backward_frames')) is not int or
                type(details.get('new_backward_frames')) is not int or details['new_backward_frames']<=0 or
                details.get('weight_rule')!='mean-retained-rows' or details.get('bias_margin')!=math.log(2.) or
                details.get('changed_rows')!=['heads.0.weight[2]','heads.0.bias[2]']):
            raise ValueError('Unverified backward initialization receipt')
    elif receipt.get('backward_initialization') is not None:
        raise ValueError('Backward initialization receipt does not match architecture')
    constraint=model.architecture.get('navigation_backward_constraint')
    if constraint is not None:
        from .backward_constraint import VERSION as ROW_VERSION
        if (constraint!=ROW_VERSION or receipt.get('backward_constraint')!=ROW_VERSION or
                receipt.get('retained_rows_restored_each_step') is not True):
            raise ValueError('Unverified isolated backward training')
    elif receipt.get('backward_constraint') is not None:
        raise ValueError('Backward constraint receipt does not match architecture')
    residual=model.architecture.get('navigation_backward_residual')
    if residual is not None:
        from .backward_residual import VERSION as RESIDUAL_VERSION
        continuation=model.architecture.get('navigation_head_continuation')
        if continuation is not None:
            from .retained_heads import VERSION as HEAD_VERSION
            adaptation=model.architecture.get('navigation_condition_adaptation')
            if adaptation is not None:
                from .condition_adaptation import VERSION as CONDITION_VERSION
                if (adaptation!=CONDITION_VERSION or receipt.get('condition_adaptation')!=CONDITION_VERSION or
                        receipt.get('unadapted_parameters_unchanged') is not True or
                        receipt.get('non_head_parameters_unchanged') is not None):
                    raise ValueError('Unverified condition adaptation')
            elif receipt.get('condition_adaptation') is not None or receipt.get('non_head_parameters_unchanged') is not True:
                raise ValueError('Unverified retained head continuation')
            recalibration=model.architecture.get('navigation_backward_recalibration')
            if recalibration is not None:
                from .backward_recalibration import VERSION as RECALIBRATION_VERSION
                if (recalibration!=RECALIBRATION_VERSION or receipt.get('backward_recalibration')!=RECALIBRATION_VERSION or
                        receipt.get('all_non_residual_parameters_unchanged') is not True or
                        receipt.get('backward_residual_retained') is not None):
                    raise ValueError('Unverified backward recalibration')
            elif receipt.get('backward_recalibration') is not None or receipt.get('backward_residual_retained') is not True:
                raise ValueError('Unverified retained head continuation')
            if (continuation!=HEAD_VERSION or receipt.get('head_continuation')!=HEAD_VERSION or
                    receipt.get('all_parent_tensors_unchanged') is not None):
                raise ValueError('Unverified retained head continuation')
        elif receipt.get('head_continuation') is not None or receipt.get('all_parent_tensors_unchanged') is not True:
            raise ValueError('Unverified backward residual training')
        if residual!=RESIDUAL_VERSION or receipt.get('backward_residual')!=RESIDUAL_VERSION:
            raise ValueError('Unverified backward residual training')
    elif receipt.get('backward_residual') is not None:
        raise ValueError('Backward residual receipt does not match architecture')
