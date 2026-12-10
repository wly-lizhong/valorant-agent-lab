import copy

import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.state_action_residual import StateActionResidual, initialize_candidate, VERSION
from valorant_lab.navigation.travel import frozen_digest, OUTPUT_VERSION


def fixture(monkeypatch):
    base, initial, args = sources(monkeypatch)
    parent, _ = backward_candidate(base, 23)
    model, receipt = initialize_candidate(parent, 23)
    return parent, model, initial, receipt, args


def test_zero_init_and_only_new_parameters_update(monkeypatch):
    parent, model, _, receipt, args = fixture(monkeypatch)
    parent.eval(); model.eval()
    a, b = parent(*args, encoded=True), model(*args, encoded=True)
    assert receipt['new_parameters'] == 70034 and model.schema == 'navigation-direct-goal-v16'
    assert all(torch.equal(v, w) for v, w in zip(a.logits, b.logits))
    assert torch.equal(a.actions, b.actions)
    assert all(torch.equal(v, w) for v, w in zip(a.state, b.state))
    old = {n: p.clone() for n, p in parent.state_dict().items()}
    assert all(n.startswith('state_action_residual.') for n, p in model.named_parameters() if p.requires_grad)
    digest = frozen_digest(model)
    labels = torch.tensor([0, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    out = model(*args, encoded=True, labels=labels, travel_training=True)
    loss = sum(torch.nn.functional.cross_entropy(v.reshape(-1, v.shape[-1]), labels[:, :, i].reshape(-1))
               for i, v in enumerate(out.logits))
    loss.backward(); opt.step()
    assert frozen_digest(model) == digest
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in old.items())
    assert any(torch.count_nonzero(head[-1].weight) for head in model.state_action_residual.heads)
    with pytest.raises(ValueError):
        initialize_candidate(model, 23)


def test_partitioned_real_history_preserves_state_and_predictions(monkeypatch):
    _, model, _, _, args = fixture(monkeypatch)
    model.eval()
    with torch.no_grad():
        for head in model.state_action_residual.heads:
            head[-1].weight.uniform_(-.1, .1)
        full = model(*args, encoded=True)
        state, rows = None, []
        for i in range(args[0].shape[1]):
            step = model(*(a[:, i:i+1] for a in args), state=state, encoded=True)
            state = step.state; rows.append(step.actions)
    assert torch.equal(torch.cat(rows, 1), full.actions)
    for a, b in zip(state, full.state):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_receipt_roundtrip_and_parent_tamper_rejected(monkeypatch, tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS, HUD
    from valorant_lab.navigation.policy import sha256
    _, model, initial, _, _ = fixture(monkeypatch)
    saved = dict(schema=model.schema, architecture=model.architecture,
        model=copy.deepcopy(model.state_dict()), seed=23, input_channels=model.input_channels,
        observation=OBS, hud=HUD, travel_training=dict(version=OUTPUT_VERSION,
            mode='all-expert', frozen_sha256=frozen_digest(model), frozen_parameters_unchanged=True,
            parking_parent_verified=True, backward_initialization=initial['backward_initialization'],
            backward_residual=BACKWARD, all_parent_tensors_unchanged=True, state_action_residual=VERSION))
    path = tmp_path / 'tiny-state-residual.pt'
    torch.save(saved, path)
    assert load_direct_policy(path, sha256(path), 'cpu').schema == model.schema
    for change in ('receipt', 'parent'):
        bad = copy.deepcopy(saved)
        if change == 'receipt':
            bad['travel_training'].pop('state_action_residual')
        else:
            bad['model']['fusion.0.bias'][0] += 1
        torch.save(bad, path)
        with pytest.raises(ValueError, match='Unverified'):
            load_direct_policy(path, sha256(path), 'cpu')


def test_residual_outputs_depend_on_observed_features():
    torch.manual_seed(23)
    module = StateActionResidual()
    features = torch.zeros(2, 280); features[:, 0] = torch.tensor([-2., 2.])
    labels = torch.tensor([0, 8]); opt = torch.optim.AdamW(module.parameters(), lr=.03)
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(module(3, features), labels).backward(); opt.step()
    assert module(3, features).argmax(-1).tolist() == [0, 8]
