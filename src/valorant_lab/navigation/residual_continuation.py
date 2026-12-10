"""Strict continuation of a frozen-base v16 recipe, including Adam state."""
import copy
import torch
from .travel import frozen_digest

VERSION='matched-v16-optimizer-continuation-v1'
EXPANSION_VERSION='reference-expanded-v16-optimizer-continuation-v1'
RECIPE_KEYS=(
    'seed','anchor','temperature','sequence_steps','full_actual_prefix',
    'learning_rate','weight_decay','event_weight','old_ce_mixture','correction_ce_mixture',
    'normalizers','weighted_masses','batch_plan_sha256','trainable_scope','precision',
    'clip_grad_norm','parent_sha256','manifest_sha256','cache_identity_sha256',
    'weight_recipe_sha256','anchor_mask','state_reference')


def validate_stage_accounting(receipt):
    continuation=receipt.get('continuation')
    if continuation is None:return
    if (continuation.get('version') not in (VERSION,EXPANSION_VERSION) or continuation.get('optimizer_restored') is not True
            or continuation.get('model_tensors_identical') is not True or continuation.get('base_parameters_unchanged') is not True
            or continuation.get('parent_anchor_unchanged') is not True or continuation.get('recipe_keys')!=list(RECIPE_KEYS)
            or len(continuation.get('source_checkpoint_sha256',''))!=64):
        raise ValueError('Unverified continuation receipt')
    if continuation['version']==EXPANSION_VERSION:
        from .reference_expansion import validate_certificate
        validate_certificate(continuation.get('reference_expansion',{}))
    elif 'reference_expansion' in continuation:
        raise ValueError('Reference changes require an explicit continuation version')
    counts=[receipt.get(k) for k in ('updates','stage_updates','cumulative_updates','raw_expert_presentations','stage_expert_presentations','cumulative_expert_presentations')]
    counts.extend(continuation.get(k) for k in ('previous_updates','previous_expert_presentations'))
    if any(type(v) is not int or v<=0 for v in counts):raise ValueError('Positive stage/cumulative counters required')
    u,su,cu,n,sn,cn,pu,pn=counts
    if u!=su or n!=sn or cu!=pu+u or cn!=pn+n:
        raise ValueError('Stage and cumulative continuation counts disagree')


def apply_continuation(model, optimizer, checkpoint, config, checkpoint_sha, *, reference_expansion=None):
    """Validate everything before copying; parent anchor and labels stay fixed."""
    if model.schema!='navigation-direct-goal-v16' or checkpoint.get('schema')!=model.schema:
        raise ValueError('Only explicit v16 continuation is supported')
    if len(checkpoint_sha)!=64 or any(c not in '0123456789abcdef' for c in checkpoint_sha):
        raise ValueError('Exact source checkpoint SHA required')
    old=checkpoint['config']
    if reference_expansion is not None:
        from .reference_expansion import validate_transition
        validate_transition(old['state_reference'],config['state_reference'],reference_expansion)
        if reference_expansion['parent_sha256']!=config['parent_sha256']:
            raise ValueError('Reference expansion parent identity changed')
    for key in RECIPE_KEYS:
        if key=='state_reference' and reference_expansion is not None:continue
        if key not in old or key not in config or old[key]!=config[key]:
            raise ValueError('Continuation recipe changed: '+key)
    if checkpoint['architecture']!=model.architecture or checkpoint['parent_sha256']!=config['parent_sha256'] or checkpoint['data_sha256']!=config['manifest_sha256']:
        raise ValueError('Continuation model/data identity changed')
    if any(old.get(k)!=config.get(k) for k in ('retention_barrier','proposal_guard')):
        raise ValueError('Continuation retention semantics changed')
    names=[name for name,p in model.named_parameters() if p.requires_grad]
    if not names or any(not n.startswith('state_action_residual.') for n in names):
        raise ValueError('Only residual parameters may train')
    if names!=old['transfer']['trainable'] or names!=config['transfer']['trainable']:
        raise ValueError('Optimizer parameter order changed')
    source=checkpoint['model'];current=model.state_dict()
    if set(source)!=set(current) or any(source[n].shape!=v.shape or source[n].dtype!=v.dtype or not torch.isfinite(source[n]).all() for n,v in current.items()):
        raise ValueError('Incomplete or nonfinite checkpoint state')
    if any(not torch.equal(source[n].cpu(),v.detach().cpu()) for n,v in current.items() if not n.startswith('state_action_residual.')):
        raise ValueError('Read-only inherited parameters changed')
    frozen=frozen_digest(model)
    if checkpoint['travel_training']['frozen_sha256']!=frozen:
        raise ValueError('Inherited parameter digest differs')
    previous=checkpoint['updates']
    validate_stage_accounting(checkpoint['travel_training'])
    previous_presentations=checkpoint['travel_training'].get('cumulative_expert_presentations',checkpoint['travel_training']['raw_expert_presentations'])
    if checkpoint['travel_training'].get('cumulative_updates',checkpoint['travel_training'].get('updates',previous))!=previous:
        raise ValueError('Checkpoint and receipt cumulative age disagree')
    if type(previous) is not int or not 1<=previous<=4096:
        raise ValueError('Bounded previous update identity required')
    if type(previous_presentations) is not int or previous_presentations<=0:
        raise ValueError('Previous expert presentation accounting required')
    state=checkpoint['optimizer'];fresh=optimizer.state_dict()
    if len(state['param_groups'])!=1 or len(fresh['param_groups'])!=1:
        raise ValueError('Single audited AdamW group required')
    group=state['param_groups'][0];target=fresh['param_groups'][0]
    if set(group)!=set(target) or any(group[k]!=target[k] for k in group if k!='params') or len(group['params'])!=len(names):
        raise ValueError('Optimizer settings or parameter mapping changed')
    if set(state['state'])!=set(group['params']):
        raise ValueError('Incomplete Adam state')
    for name,pid in zip(names,group['params']):
        values=state['state'][pid]
        if set(values)!={'step','exp_avg','exp_avg_sq'} or float(values['step'])!=previous:
            raise ValueError('Optimizer age differs from checkpoint updates')
        if any(values[k].shape!=source[name].shape or not torch.isfinite(values[k]).all() for k in ('exp_avg','exp_avg_sq')):
            raise ValueError('Invalid optimizer moments')
    model.load_state_dict(source,strict=True);optimizer.load_state_dict(copy.deepcopy(state))
    if frozen_digest(model)!=frozen or any(not torch.equal(v.detach().cpu(),source[n].cpu()) for n,v in model.state_dict().items()):
        raise ValueError('Continuation did not restore exact parameters')
    receipt=dict(version=VERSION,source_checkpoint_sha256=checkpoint_sha,previous_updates=previous,
        previous_expert_presentations=previous_presentations,
        optimizer_restored=True,model_tensors_identical=True,base_parameters_unchanged=True,
        recipe_keys=list(RECIPE_KEYS),parent_anchor_unchanged=True,
        plan_semantics='one additional bounded pass over exactly the recorded sequence and reference plans')
    if reference_expansion is not None:
        receipt.update(version=EXPANSION_VERSION,reference_expansion=reference_expansion,
            plan_semantics='matched expert pass; only verified additive non-expert reference coverage differs')
    return receipt
