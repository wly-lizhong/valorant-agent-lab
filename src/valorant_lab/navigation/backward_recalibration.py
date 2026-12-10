"""Recalibrate the existing backward residual after verified fusion adaptation."""
import copy
import torch

VERSION='retained-fusion-backward-recalibration-v1'


def initialize_candidate(parent,seed):
    from .policy import NavigationPolicy
    from .travel import frozen_digest
    if parent.schema!='navigation-direct-goal-v14':
        raise ValueError('Backward recalibration requires verified v14 parent')
    architecture=copy.deepcopy(parent.architecture)
    architecture['navigation_backward_recalibration']=VERSION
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
        fusion_and_heads='frozen',runtime_action_override=False)
