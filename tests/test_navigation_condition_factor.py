import copy

import pytest
import torch
from torch import nn

from valorant_lab.navigation.condition_factor import diagnostic_factors


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Linear(3, 2)
        self.heads = nn.Linear(2, 2)
        self.frozen = nn.Linear(3, 3)


def pair():
    parent = Toy()
    adapted = copy.deepcopy(parent)
    with torch.no_grad():
        adapted.fusion.weight.add_(1)
        adapted.heads.bias.add_(2)
    return parent, adapted


def test_fixed_factor_matrix_and_source_isolation():
    parent, adapted = pair()
    before = {n: x.clone() for n, x in parent.state_dict().items()}
    result = diagnostic_factors(parent, adapted)
    assert set(result) == {'parent', 'adapted', 'fusion_only', 'heads_only'}
    for name, prefix in [('fusion_only', 'fusion.'), ('heads_only', 'heads.')]:
        for key, x in result[name].state_dict().items():
            expected = adapted.state_dict()[key] if key.startswith(prefix) else before[key]
            assert torch.equal(x, expected)
            assert x.data_ptr() != parent.state_dict()[key].data_ptr()
            assert x.data_ptr() != adapted.state_dict()[key].data_ptr()
        assert not any(p.requires_grad for p in result[name].parameters())
    assert all(torch.equal(before[n], x) for n, x in parent.state_dict().items())


@pytest.mark.parametrize('bad', ['frozen', 'nonfinite', 'shape'])
def test_uncontrolled_change_rejected(bad):
    parent, adapted = pair()
    with torch.no_grad():
        if bad == 'frozen':
            adapted.frozen.bias.add_(1)
        elif bad == 'nonfinite':
            adapted.fusion.bias[0] = float('nan')
        else:
            adapted.heads = nn.Linear(2, 3)
    with pytest.raises(ValueError):
        diagnostic_factors(parent, adapted)
