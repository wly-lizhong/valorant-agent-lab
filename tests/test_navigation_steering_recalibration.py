import copy
import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.forward_goal_residual import LOCALIZED_VERSION, initialize_v17_from_v16
from valorant_lab.navigation.observation import HUD, VERSION as OBS
from valorant_lab.navigation.policy import sha256
from valorant_lab.navigation.state_action_residual import initialize_candidate, VERSION as STATE_RESIDUAL
from valorant_lab.navigation.steering_recalibration import (
    STEERING_PREFIXES,
    V1_VERSION,
    WARM_VERSION,
    initialize_v18_from_v17,
    r54_all_valid_old_steering_kl,
    validate_steering_recalibration_receipt,
)
from valorant_lab.navigation.travel import OUTPUT_VERSION, frozen_digest


def _make_v12_and_v17(monkeypatch, tmp_path):
    base, initial, args = sources(monkeypatch)
    v12, _ = backward_candidate(base, 23)
    with torch.no_grad():
        v12.parking.bias.fill_(3.1)
        v12.parking.raw_slope.fill_(1.8)
    p12 = tmp_path / 'root-v12.pt'
    torch.save(dict(model={k: v.cpu() for k, v in v12.state_dict().items()}), p12)
    s12 = sha256(p12)

    v16, _ = initialize_candidate(v12, 23)
    with torch.no_grad():
        for h in range(4):
            v16.state_action_residual.heads[h][-1].weight.fill_(0.05 * (h + 1))
            v16.state_action_residual.heads[h][-1].bias.fill_(-0.02 * (h + 1))
            v16.state_action_residual.heads[h][-1].bias[0] += 0.35 * (h + 1)

    saved16 = dict(
        schema=v16.schema,
        architecture=v16.architecture,
        model={k: v.cpu() for k, v in v16.state_dict().items()},
        seed=23,
        updates=256,
        parent_sha256=s12,
        input_channels=v16.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=dict(
            version=OUTPUT_VERSION,
            mode='all-expert',
            updates=256,
            cumulative_updates=256,
            frozen_sha256=frozen_digest(v16),
            frozen_parameters_unchanged=True,
            parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],
            backward_residual=BACKWARD,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL,
        ),
    )
    p16 = tmp_path / 'parent-v16.pt'
    torch.save(saved16, p16)
    s16 = sha256(p16)

    v17, _ = initialize_v17_from_v16(v16, saved16, s16, root_v12_sha=s12, version=LOCALIZED_VERSION)
    with torch.no_grad():
        v17.forward_goal_residual.net[-1].weight.fill_(0.07)
        v17.forward_goal_residual.net[-1].bias.fill_(0.11)
    d17 = frozen_digest(v17)
    sub17 = dict(
        version=LOCALIZED_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=d17,
        new_parameters=9091,
        parking_boundary_metres=float(v17.parking.boundary()),
        nonterminal_arrival_masking=True,
        localized_near_goal_envelope=True,
        stage_updates=128,
        raw_expert_presentations=1000,
        nonterminal_expert_presentations=800,
        terminal_presentations_excluded=200,
        old_valid_kl_weight=1.0,
        runtime_blending=False,
        rule_override=False,
    )
    saved17 = dict(
        schema=v17.schema,
        architecture=v17.architecture,
        model={k: v.cpu() for k, v in v17.state_dict().items()},
        seed=23,
        updates=128,
        parent_sha256=s12,
        parent_v16_sha256=s16,
        input_channels=v17.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=dict(
            mode='nonterminal-expert',
            version=OUTPUT_VERSION,
            supervised_recipe=LOCALIZED_VERSION,
            updates=128,
            raw_expert_presentations=1000,
            frozen_parameters_unchanged=True,
            frozen_sha256=d17,
            parking_parent_verified=True,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL,
            backward_initialization=initial['backward_initialization'],
            backward_residual=BACKWARD,
            parent_sha256=s12,
            source_sha256='b' * 64,
            forward_goal_residual_training=sub17,
        ),
    )
    p17 = tmp_path / 'parent-v17.pt'
    torch.save(saved17, p17)
    return v12, s12, v17, saved17, sha256(p17), initial, args


def test_v18_warm_from_v17_exact_parity_forward_freeze_and_loader_roundtrip(monkeypatch, tmp_path):
    v12, s12, v17, saved17, s17, initial, args = _make_v12_and_v17(monkeypatch, tmp_path)
    v18, info = initialize_v18_from_v17(v17, saved17, s17, root_v12_model=v12, root_v12_sha=s12, version=WARM_VERSION)
    assert v18.schema == 'navigation-direct-goal-v18' and info['warm_from_parent_v17'] is True
    assert info['trainable_parameters'] == 53391 and info['frozen_forward_residual_parameters'] == 25734

    labels = torch.tensor([1, 0, 0, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v17.train(); v18.train()
    o12 = v12(*args, encoded=True, labels=labels, travel_training=True)
    o17 = v17(*args, encoded=True, labels=labels, travel_training=True)
    o18 = v18(*args, encoded=True, labels=labels, travel_training=True)
    # Warm start matches v17 bit-for-bit on ALL 4 heads at update=0!
    assert all(torch.equal(o18.logits[h], o17.logits[h]) for h in range(4))

    prox_kl_init = r54_all_valid_old_steering_kl(
        o18.logits, o17.logits,
        torch.ones(args[0].shape[:2], dtype=torch.bool),
        torch.ones(args[0].shape[0], dtype=torch.bool),
    )
    assert float(prox_kl_init.detach()) == pytest.approx(0.0, abs=1e-6)
    r54_kl = r54_all_valid_old_steering_kl(
        o18.logits, o12.logits,
        torch.ones(args[0].shape[:2], dtype=torch.bool),
        torch.ones(args[0].shape[0], dtype=torch.bool),
    )
    assert float(r54_kl.detach()) > 0.0

    before_digest = frozen_digest(v18)
    before_frozen = {k: v.clone() for k, v in v18.state_dict().items() if not k.startswith(STEERING_PREFIXES)}
    before_steer_b3 = v18.state_action_residual.heads[3][-1].bias.clone()
    opt = torch.optim.AdamW([p for p in v18.parameters() if p.requires_grad], lr=1e-3)
    (1.5 * r54_kl + 0.25 * prox_kl_init).backward()
    opt.step()

    assert frozen_digest(v18) == before_digest
    for k, expected in before_frozen.items():
        assert torch.equal(v18.state_dict()[k], expected)
    assert not torch.equal(v18.state_action_residual.heads[3][-1].bias, before_steer_b3)

    o18_after = v18(*args, encoded=True, labels=labels, travel_training=True)
    assert torch.equal(o18_after.logits[0], o17.logits[0])

    sub = dict(
        version=WARM_VERSION,
        parent_v17_sha256=s17,
        root_v12_sha256=s12,
        weight_recipe_sha256='e' * 64,
        frozen_sha256=before_digest,
        trainable_parameters=53391,
        frozen_forward_residual_parameters=25734,
        warm_from_parent_v17=True,
        official_yaw_weights=True,
        nonterminal_arrival_masking=True,
        stage_updates=128,
        raw_expert_presentations=1000,
        nonterminal_expert_presentations=800,
        terminal_presentations_excluded=200,
        r54_kl_weight=1.5,
        proximal_kl_weight=0.25,
        learning_rate=2e-4,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=WARM_VERSION,
        updates=128,
        raw_expert_presentations=1000,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=initial['backward_initialization'],
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='c' * 64,
        steering_recalibration_training=sub,
    )
    validate_steering_recalibration_receipt(v18, receipt, sub)
    cp = tmp_path / 'v18-warm.pt'
    ckpt = dict(
        schema=v18.schema,
        architecture=v18.architecture,
        model={k: v.cpu() for k, v in v18.state_dict().items()},
        seed=23,
        updates=128,
        parent_sha256=s12,
        parent_v17_sha256=s17,
        input_channels=v18.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=receipt,
    )
    torch.save(ckpt, cp)
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in v18.state_dict().items())

    # Legacy v1 zero-reset remains supported
    v18_v1, info_v1 = initialize_v18_from_v17(v17, saved17, s17, root_v12_model=v12, root_v12_sha=s12, version=V1_VERSION)
    assert info_v1['warm_from_parent_v17'] is False
    assert torch.count_nonzero(v18_v1.state_action_residual.heads[3][-1].bias) == 0

    bad = copy.deepcopy(ckpt)
    bad['model']['forward_goal_residual.net.2.bias'][0] += 0.25
    torch.save(bad, cp)
    with pytest.raises(ValueError, match='frozen digest'):
        load_direct_policy(cp, sha256(cp), 'cpu')
