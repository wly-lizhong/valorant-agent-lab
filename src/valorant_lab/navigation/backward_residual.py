"""Small state-dependent current-action residual with an exact inactive path."""
import copy
import torch
from torch import nn

VERSION='current-backward-mode-yaw-residual-v1'


class BackwardResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads=nn.ModuleDict({'2':nn.Linear(272,3),'3':nn.Linear(280,9)})
        for head in self.heads.values():
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def forward(self,index,features,current_forward):
        if index not in (2,3) or current_forward.shape!=features.shape[:-1]:
            raise ValueError('Current autoregressive category and aligned features required')
        delta=self.heads[str(index)](features)
        return torch.where((current_forward==2)[...,None],delta,torch.zeros_like(delta))


def initialize_candidate(parent,seed):
    from .policy import NavigationPolicy
    from .travel import frozen_digest
    if parent.schema!='navigation-direct-goal-v11':
        raise ValueError('Residual requires verified isolated-backward parent')
    architecture=copy.deepcopy(parent.architecture)
    architecture.pop('navigation_backward_constraint')
    architecture['navigation_backward_residual']=VERSION
    model=NavigationPolicy(architecture,input_channels=parent.input_channels,seed=seed)
    received=model.load_state_dict(parent.state_dict(),strict=False)
    expected={n for n in model.state_dict() if n.startswith('backward_residual.')}
    if received.unexpected_keys or set(received.missing_keys)!=expected:
        raise ValueError('Unexpected residual migration keys')
    for name,value in parent.state_dict().items():
        if not torch.equal(value,model.state_dict()[name]):raise ValueError('Parent parameter changed')
    return model,dict(version=VERSION,parent_schema=parent.schema,schema=model.schema,
        frozen_sha256=frozen_digest(model),parent_parameters_identical=True,
        initialized=sorted(expected),trainable=[n for n,p in model.named_parameters() if p.requires_grad],
        new_parameters=sum(p.numel() for p in model.backward_residual.parameters()),
        initial_residual='exact zero',condition='current predicted forward category is backward',
        expert_condition_used_only_during_bc=True)
