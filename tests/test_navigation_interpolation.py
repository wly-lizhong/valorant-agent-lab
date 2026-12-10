import torch
import pytest
from test_navigation_current_frame import fixture
from valorant_lab.navigation.travel import initialize_candidate, interpolate_candidate, frozen_digest


def test_parameter_interpolation_is_fixed_and_preserves_frozen_tensors_and_sources(monkeypatch):
    original, _ = fixture(monkeypatch)
    parent, _ = original.with_parking(21)
    parent, _ = parent.with_travel_conditioning(22)
    adapted, _ = initialize_candidate(parent, 23, continue_v7=True)
    before = {n: v.clone() for n, v in parent.state_dict().items()}
    with torch.no_grad():adapted.heads[0].bias.add_(.125)
    for alpha in (0., .5, 1.):
        model = interpolate_candidate(parent, adapted, alpha)
        assert frozen_digest(model) == frozen_digest(parent)
        assert torch.equal(model.heads[0].bias, torch.lerp(parent.heads[0].bias, adapted.heads[0].bias, alpha))
    assert all(torch.equal(v, parent.state_dict()[n]) for n, v in before.items())
    with torch.no_grad():adapted.parking.bias.add_(1.)
    with pytest.raises(ValueError, match='frozen'):interpolate_candidate(parent, adapted, .5)


def test_interpolation_rejects_scope_mismatch_and_invalid_fraction(monkeypatch):
    original, _ = fixture(monkeypatch)
    parent, _ = original.with_parking(21)
    full, _ = parent.with_travel_conditioning(22)
    other, _ = parent.with_travel_conditioning(22, scope='forward-head-only-v1')
    with pytest.raises(ValueError):interpolate_candidate(full, other, .5)
    with pytest.raises(ValueError):interpolate_candidate(full, full, 1.1)
