"""Learned compact-support action residuals on frozen, public-history features.

Centers/scales/radii are fixed from approved TRAIN observations. Only the
output coefficients learn. No waypoint, runtime teacher or engine truth enters
this module. Zero support yields exactly the inherited logits, not a rule action.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

VERSION = 'frozen-state-local-residual-v1'


def support_radius(within_cluster, next_center, rule):
    """A distant, unrelated center must not enlarge a singleton's support."""
    if any(not math.isfinite(v) or v < 0 for v in (within_cluster, next_center)):
        raise ValueError('Finite nonnegative support distances required')
    if rule not in ('nearest-center-v1', 'cluster-cover-v2'):
        raise ValueError('Unknown support construction rule')
    return max(.08, 2*within_cluster, .75*next_center if rule=='nearest-center-v1' else 0.)


class LocalHead(nn.Module):
    def __init__(self, width, count, outputs):
        super().__init__()
        if type(count) is not int or not 1 <= count <= 64:
            raise ValueError('One to 64 TRAIN centers per head required')
        self.register_buffer('centers', torch.zeros(count, width))
        self.register_buffer('scale', torch.ones(width))
        self.register_buffer('radii', torch.ones(count))
        self.coefficients = nn.Linear(count, outputs, bias=False)
        nn.init.zeros_(self.coefficients.weight)

    def basis(self, features):
        if features.ndim != 2 or features.shape[-1] != self.scale.numel():
            raise ValueError('Aligned public fusion/head conditions required')
        distance = ((features[:, None] / self.scale - self.centers) ** 2).mean(-1).sqrt()
        r = distance / self.radii
        return (1 - r).clamp_min(0).pow(4) * (4 * r + 1)

    def forward(self, features):
        return self.coefficients(self.basis(features))


class LocalStateActionResidual(nn.Module):
    def __init__(self, counts):
        super().__init__()
        if len(counts) != 4:
            raise ValueError('Four explicit local head sizes required')
        self.heads = nn.ModuleList(LocalHead(256 + 8*i, count, size)
                                  for i, (count, size) in enumerate(zip(counts, (3, 3, 3, 9))))

    def forward(self, index, features, *, forward_choice=None):
        if not 0 <= index < 4:
            raise ValueError('Unknown navigation head')
        return self.heads[index](features)


def support_digest(module):
    h = hashlib.sha256()
    for name, value in sorted(module.named_buffers()):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite local support')
        if name.endswith(('scale', 'radii')) and not (value > 0).all():
            raise ValueError('Nonpositive local support scale/radius')
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize_candidate(parent, seed, path, expected_sha, *, parent_sha, manifest_sha):
    from .policy import NavigationPolicy
    from .reference_retention import base_digest
    from .travel import frozen_digest
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError('Local support identity mismatch')
    support = json.loads(path.read_text())
    if (parent.schema != 'navigation-direct-goal-v12' or support['version'] != VERSION
            or support['parent_sha256'] != parent_sha or support['manifest_sha256'] != manifest_sha
            or support['base_sha256'] != base_digest(parent) or support['split'] != 'train'
            or support['runtime_expert_access'] is not False):
        raise ValueError('Local support must match this frozen parent and TRAIN dataset')
    architecture = copy.deepcopy(parent.architecture)
    architecture['navigation_state_action_residual'] = VERSION
    architecture['navigation_local_support'] = dict(counts=[len(h['centers']) for h in support['heads']],
        support_sha256=expected_sha, buffer_sha256=support['buffer_sha256'])
    model = NavigationPolicy(architecture, input_channels=parent.input_channels, seed=seed)
    loaded = model.load_state_dict(parent.state_dict(), strict=False)
    new = {n for n in model.state_dict() if n.startswith('state_action_residual.')}
    if loaded.unexpected_keys or set(loaded.missing_keys) != new:
        raise ValueError('Unexpected local residual migration keys')
    with torch.no_grad():
        for head, values in zip(model.state_action_residual.heads, support['heads']):
            for name in ('centers', 'scale', 'radii'):
                value = torch.tensor(values[name], dtype=torch.float32)
                target = getattr(head, name)
                if value.shape != target.shape:
                    raise ValueError('Local support dimensions differ')
                target.copy_(value)
    if support_digest(model.state_action_residual) != support['buffer_sha256']:
        raise ValueError('Local support buffer identity mismatch')
    for name, value in parent.state_dict().items():
        other = model.state_dict()[name]
        if not torch.equal(value, other) or value.numel() and value.data_ptr() == other.data_ptr():
            raise ValueError('Inherited tensor changed or aliases parent')
    return model, dict(version=VERSION, parent_schema=parent.schema, schema=model.schema,
        parent_parameters_identical=True, frozen_sha256=frozen_digest(model), initialized=sorted(new),
        new_parameters=sum(p.numel() for p in model.state_action_residual.parameters()),
        local_support=architecture['navigation_local_support'], initial_residual='exact zero',
        inputs='existing full-history frozen fusion and causal autoregressive conditions',
        runtime_action_override=False)
