"""Versioned adaptation of existing goal/history fusion and action heads."""
import copy
import torch

VERSION='retained-condition-fusion-v1'


def initialize_candidate(parent,seed):
    from .policy import NavigationPolicy
    from .retained_heads import VERSION as HEAD_VERSION
    from .travel import frozen_digest
    if parent.schema!='navigation-direct-goal-v12':
        raise ValueError('Condition adaptation requires verified v12 parent')
    architecture=copy.deepcopy(parent.architecture)
    architecture.update(navigation_head_continuation=HEAD_VERSION,navigation_condition_adaptation=VERSION)
    model=NavigationPolicy(architecture,input_channels=parent.input_channels,seed=seed)
    model.load_state_dict(parent.state_dict(),strict=True)
    for name,value in parent.state_dict().items():
        other=model.state_dict()[name]
        if not torch.equal(value,other) or value.numel() and value.data_ptr()==other.data_ptr():
            raise ValueError('Independent exact parent initialization required')
    return model,dict(version=VERSION,parent_schema=parent.schema,schema=model.schema,
        frozen_sha256=frozen_digest(model),parent_parameters_identical=True,new_parameters=0,
        initialized=[],trainable=[n for n,p in model.named_parameters() if p.requires_grad],
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        backward_residual='retained weights, receives adapted fusion features',
        memory='frozen, full actual RGB prefix',current_action_embeddings='retained and frozen')
