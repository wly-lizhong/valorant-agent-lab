"""Explicit zero-update ablation; not a loadable promoted policy version."""
import torch
from torch import nn

VERSION = 'nonbackward-state-residual-diagnostic-v1'


class NonBackwardResidual(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, index, features, *, forward_choice=None):
        value = self.original(index, features, forward_choice=forward_choice)
        if index in (2, 3):
            if forward_choice is None or forward_choice.shape != value.shape[:-1]:
                raise ValueError('Actual current autoregressive choice is required')
            value = torch.where((forward_choice != 2)[..., None], value, torch.zeros_like(value))
        return value


def apply_probe(model, version):
    if version != VERSION or model.schema != 'navigation-direct-goal-v16' or getattr(model, 'diagnostic_only', False):
        raise ValueError('Explicit v16-only residual ablation required')
    model.state_action_residual = NonBackwardResidual(model.state_action_residual)
    model.diagnostic_only = True
    model.controller_label = VERSION
    return model
