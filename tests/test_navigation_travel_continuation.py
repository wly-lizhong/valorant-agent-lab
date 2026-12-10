import pytest
import torch
from test_navigation_current_frame import fixture
from valorant_lab.navigation.travel import initialize_candidate, frozen_digest, TRAINABLE


def test_v7_continuation_keeps_fitted_tensors_predictions_and_does_not_alias_parent(monkeypatch):
    original, args = fixture(monkeypatch)
    parent, _ = original.with_parking(21)
    parent, _ = parent.with_travel_conditioning(22)
    with torch.no_grad():
        parent.heads[0].bias.add_(torch.tensor([.2, -.1, .3]))
    child, receipt = initialize_candidate(parent, 23, continue_v7=True)
    parent.eval(); child.eval()
    a, b = parent(*args, encoded=True), child(*args, encoded=True)
    assert torch.equal(a.actions, b.actions)
    assert all(torch.equal(x, y) for x, y in zip(a.logits, b.logits))
    assert all(torch.equal(x, y) for x, y in zip(a.state, b.state))
    assert receipt['initialized'] == [] and receipt['optimizer_state'] == 'fresh'
    assert frozen_digest(parent) == frozen_digest(child)
    assert {n for n, p in child.named_parameters() if p.requires_grad} == {
        n for n, p in child.named_parameters() if n.startswith(TRAINABLE)}
    before = parent.heads[0].bias.detach().clone()
    with torch.no_grad(): child.heads[0].bias.add_(1)
    assert torch.equal(parent.heads[0].bias, before)
    with pytest.raises(ValueError): initialize_candidate(parent, 24)


def test_continuation_does_not_silently_accept_other_scopes_or_unmigrated_models(monkeypatch):
    original, _ = fixture(monkeypatch)
    parent, _ = original.with_parking(21)
    with pytest.raises(ValueError): initialize_candidate(parent, 22, continue_v7=True)
    child, _ = initialize_candidate(parent, 22)
    assert child.schema == 'navigation-direct-goal-v7'
    forward, _ = parent.with_travel_conditioning(22, scope='forward-head-only-v1')
    with pytest.raises(ValueError): initialize_candidate(forward, 23, continue_v7=True)
