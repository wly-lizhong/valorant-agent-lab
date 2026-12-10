"""Small nonlinear action residual over unchanged observable policy features."""
import copy

import torch
from torch import nn

VERSION = 'frozen-state-action-residual-v1'


class StateActionResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(256 + 8 * i, 64), nn.SiLU(), nn.Linear(64, size))
            for i, size in enumerate((3, 3, 3, 9)))
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, index, features, *, forward_choice=None):
        if not 0 <= index < 4 or features.shape[-1] != 256 + 8 * index:
            raise ValueError('Aligned frozen features and autoregressive condition required')
        return self.heads[index](features)


def initialize_candidate(parent, seed):
    from .policy import NavigationPolicy
    from .travel import frozen_digest
    if parent.schema != 'navigation-direct-goal-v12':
        raise ValueError('State residual requires a verified unmodified v12 parent')
    architecture = copy.deepcopy(parent.architecture)
    architecture['navigation_state_action_residual'] = VERSION
    model = NavigationPolicy(architecture, input_channels=parent.input_channels, seed=seed)
    received = model.load_state_dict(parent.state_dict(), strict=False)
    new = {n for n in model.state_dict() if n.startswith('state_action_residual.')}
    if received.unexpected_keys or set(received.missing_keys) != new:
        raise ValueError('Unexpected state-residual migration keys')
    for name, value in parent.state_dict().items():
        other = model.state_dict()[name]
        if not torch.equal(value, other) or value.numel() and value.data_ptr() == other.data_ptr():
            raise ValueError('Parent tensor changed or aliased')
    return model, dict(version=VERSION, parent_schema=parent.schema, schema=model.schema,
        parent_parameters_identical=True, frozen_sha256=frozen_digest(model),
        initialized=sorted(new), new_parameters=sum(p.numel() for p in model.state_action_residual.parameters()),
        trainable=[n for n, p in model.named_parameters() if p.requires_grad],
        initial_residual='exact zero', memory='frozen, full actual RGB prefix',
        inputs='existing frozen fusion and current autoregressive condition only',
        runtime_action_override=False)
