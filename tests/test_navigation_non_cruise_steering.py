import copy
import pytest
import torch

from test_navigation_steering_recalibration import _make_v12_and_v17
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.non_cruise_steering import VERSION as NON_CRUISE_VERSION, export_v19_from_v17
from valorant_lab.navigation.observation import HUD, VERSION as OBS
from valorant_lab.navigation.policy import sha256


def test_v19_exact_cruise_r54_parity_and_stationary_v17_parity(monkeypatch, tmp_path):
    v12, s12, v17, saved17, s17, _, args = _make_v12_and_v17(monkeypatch, tmp_path)
    v19, receipt, sub = export_v19_from_v17(
        v17, saved17, s17, root_v12_model=v12, root_v12_sha=s12, source_sha='d' * 64
    )
    assert v19.schema == 'navigation-direct-goal-v19'
    assert sub['optimizer_updates'] == 0 and receipt['optimizer_updates'] == 0
    assert all(torch.equal(v.cpu(), v19.state_dict()[k].cpu()) for k, v in v17.state_dict().items())

    # 1. Under forward cruise (chosen[0] == 1): forward logits match v17, steering/mode logits match v12 (R54)!
    cruise_labels = torch.tensor([1, 0, 0, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v17.train(); v19.train()
    o12_c = v12(*args, encoded=True, labels=cruise_labels, travel_training=True)
    o17_c = v17(*args, encoded=True, labels=cruise_labels, travel_training=True)
    o19_c = v19(*args, encoded=True, labels=cruise_labels, travel_training=True)
    assert torch.equal(o19_c.logits[0], o17_c.logits[0])
    assert all(torch.equal(o19_c.logits[h], o12_c.logits[h]) for h in (1, 2, 3))
    assert not torch.equal(o19_c.logits[3], o17_c.logits[3])

    # 2. Under stationary turn (chosen[0] == 0): ALL 4 heads match v17 bit-for-bit!
    turn_labels = torch.tensor([0, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    o17_t = v17(*args, encoded=True, labels=turn_labels, travel_training=True)
    o19_t = v19(*args, encoded=True, labels=turn_labels, travel_training=True)
    assert all(torch.equal(a, b) for a, b in zip(o19_t.logits, o17_t.logits))

    # 3. Under backward recovery (chosen[0] == 2): ALL 4 heads match v17 bit-for-bit!
    back_labels = torch.tensor([2, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    o17_b = v17(*args, encoded=True, labels=back_labels, travel_training=True)
    o19_b = v19(*args, encoded=True, labels=back_labels, travel_training=True)
    assert all(torch.equal(a, b) for a, b in zip(o19_b.logits, o17_b.logits))

    # 4. Checkpoint roundtrip and tamper rejection
    cp = tmp_path / 'v19.pt'
    ckpt = dict(
        schema=v19.schema,
        architecture=v19.architecture,
        model={k: v.cpu() for k, v in v19.state_dict().items()},
        seed=23,
        updates=0,
        parent_sha256=s12,
        parent_v17_sha256=s17,
        input_channels=v19.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=receipt,
    )
    torch.save(ckpt, cp)
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert loaded.schema == 'navigation-direct-goal-v19' and loaded.non_cruise_steering is True
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in v17.state_dict().items())

    # Tampering ANY weight (even heads.3) must be rejected because 100% of v19 tensors are in frozen_digest!
    bad = copy.deepcopy(ckpt)
    bad['model']['state_action_residual.heads.3.2.bias'][0] += 0.25
    torch.save(bad, cp)
    with pytest.raises(ValueError, match='frozen digest'):
        load_direct_policy(cp, sha256(cp), 'cpu')
