"""Explicit head-only continuation from a verified backward-residual model."""
import copy
import torch

VERSION='retained-backward-output-heads-v1'


def initialize_candidate(parent,seed):
    from .policy import NavigationPolicy
    from .travel import frozen_digest
    if parent.schema!='navigation-direct-goal-v12':
        raise ValueError('Head continuation requires verified v12 parent')
    architecture=copy.deepcopy(parent.architecture)
    architecture['navigation_head_continuation']=VERSION
    model=NavigationPolicy(architecture,input_channels=parent.input_channels,seed=seed)
    model.load_state_dict(parent.state_dict(),strict=True)
    if any(not torch.equal(v,model.state_dict()[k]) for k,v in parent.state_dict().items()):
        raise ValueError('Continuation must preserve all initial tensors')
    return model,dict(version=VERSION,parent_schema=parent.schema,schema=model.schema,
        frozen_sha256=frozen_digest(model),parent_parameters_identical=True,new_parameters=0,
        initialized=[],trainable=[n for n,p in model.named_parameters() if p.requires_grad],
        backward_residual='retained and frozen',current_action_embeddings='retained and frozen')
