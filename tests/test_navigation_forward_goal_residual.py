import copy
import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.forward_goal_residual import (
    LOCALIZED_VERSION,
    V1_VERSION,
    VERSION as GOAL_FWD_VERSION,
    initialize_v17_from_v16,
    nonterminal_arrival_supervision_mask,
    public_near_goal_envelope,
    r101_all_valid_old_head0_kl,
    unparked_supervision_mask,
    validate_goal_forward_receipt,
)
from valorant_lab.navigation.observation import HUD, NOOP, VERSION as OBS
from valorant_lab.navigation.policy import sha256
from valorant_lab.navigation.state_action_residual import initialize_candidate, VERSION as STATE_RESIDUAL
from valorant_lab.navigation.travel import OUTPUT_VERSION, frozen_digest


def _make_v16(monkeypatch, tmp_path):
    base, initial, args = sources(monkeypatch)
    v12, _ = backward_candidate(base, 23)
    p12 = tmp_path / 'root-v12.pt'
    torch.save(dict(model={k: v.cpu() for k, v in v12.state_dict().items()}), p12)
    s12 = sha256(p12)

    v16, _ = initialize_candidate(v12, 23)
    with torch.no_grad():
        # Realistic parking boundary around ~0.462m: (3.1 - 2.1972) / softplus(1.8) ~= 0.462m
        v16.parking.bias.fill_(3.1)
        v16.parking.raw_slope.fill_(1.8)
        for h in range(4):
            v16.state_action_residual.heads[h][-1].weight.fill_(0.05 * (h + 1))
            v16.state_action_residual.heads[h][-1].bias.fill_(-0.02 * (h + 1))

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
    return v16, saved16, sha256(p16), s12, initial, args


def test_public_near_goal_envelope_bandpass_and_far_field_suppression():
    goals = torch.zeros(5, 16)
    goals[:, 2] = torch.tensor([0.507, 0.525, 0.699, 1.45, 5.894]) / 25.0
    env = public_near_goal_envelope(goals)
    assert env.shape == (5, 1)
    assert float(env[0, 0]) > 0.93
    assert float(env[1, 0]) > 0.97
    assert float(env[2, 0]) > 0.92
    assert float(env[3, 0]) < 1e-4
    assert float(env[4, 0]) < 1e-12


def test_v17_v2_zero_init_nonterminal_mask_far_parity_and_loader_roundtrip(monkeypatch, tmp_path):
    v16, saved16, s16, s12, initial, args = _make_v16(monkeypatch, tmp_path)
    v17, info = initialize_v17_from_v16(v16, saved16, s16, root_v12_sha=s12)
    assert GOAL_FWD_VERSION == LOCALIZED_VERSION
    assert v17.schema == 'navigation-direct-goal-v17'
    assert info['new_parameters'] == 9091 and info['localized_near_goal_envelope'] is True

    v16.eval(); v17.eval()
    o16 = v16(*args, encoded=True)
    o17 = v17(*args, encoded=True)
    assert all(torch.equal(a, b) for a, b in zip(o16.logits, o17.logits))
    assert torch.equal(o16.actions, o17.actions)

    # Check nonterminal_arrival_supervision_mask excludes BOTH <=0.4586m and (0.4586m, 0.50m] full-NOOPs
    # while keeping 0.52m active move and 5.0m stationary turn (yaw != 4)
    bnd = v17.parking.boundary()
    assert 0.40 < bnd < 0.48
    goals_4 = torch.zeros(1, 4, 16)
    goals_4[0, 0, 2] = 0.35 / 25.0   # <=0.4586m terminal NOOP -> excluded
    goals_4[0, 1, 2] = 0.485 / 25.0  # (0.4586m, 0.5000m] terminal NOOP -> ALSO excluded in v2!
    goals_4[0, 2, 2] = 0.525 / 25.0  # near-goal active move -> kept
    goals_4[0, 3, 2] = 5.00 / 25.0   # far stationary turn (forward=0, yaw!=4) -> kept
    acts_4 = torch.tensor([[
        list(NOOP),
        list(NOOP),
        [1, 0, 1, 4, 4, 0, 0, 0],
        [0, 0, 0, 2, 4, 0, 0, 0],
    ]])
    exp_4 = torch.ones(1, 4, dtype=torch.bool)
    val_4 = torch.ones(1, 4, dtype=torch.bool)
    nmask, _ = nonterminal_arrival_supervision_mask(v17.parking, acts_4, exp_4, val_4, goals_4)
    assert nmask.tolist() == [[False, False, True, True]]
    umask, _ = unparked_supervision_mask(v17.parking, acts_4, exp_4, val_4, goals_4)
    assert umask.tolist() == [[False, True, True, True]]

    # Gradient update at near-goal distance (0.525m) modifies ONLY forward_goal_residual.*
    # AND leaves far-field (5.89m) residual output strictly negligible (<1e-10)
    near_args = list(args)
    near_goals = args[2].clone()
    near_goals[..., 2] = 0.525 / 25.0
    near_args[2] = near_goals

    before_digest = frozen_digest(v17)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    labels = torch.tensor([1, 0, 1, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v17.train(); v16.train()
    opt = torch.optim.AdamW([p for p in v17.parameters() if p.requires_grad], lr=1e-2)
    out = v17(*near_args, encoded=True, labels=labels, travel_training=True)
    with torch.no_grad():
        ref = v16(*near_args, encoded=True, labels=labels, travel_training=True)
    kl0 = r101_all_valid_old_head0_kl(out.logits[0], ref.logits[0], torch.ones(args[0].shape[:2], dtype=torch.bool), torch.ones(args[0].shape[0], dtype=torch.bool))
    assert float(kl0.detach()) == pytest.approx(0.0, abs=1e-6)
    ce = torch.nn.functional.cross_entropy(out.logits[0].reshape(-1, 3), labels[..., 0].reshape(-1))
    (ce + kl0).backward()
    opt.step()

    assert frozen_digest(v17) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v17.state_dict()[k], expected)
    assert not torch.equal(v17.forward_goal_residual.net[-1].bias, torch.zeros(3))

    # Verify trained v17 matches v16 at far-field (5.894m) while changing near-goal (0.525m)
    v16.eval(); v17.eval()
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 5.894 / 25.0
    far_args[2] = far_goals
    with torch.no_grad():
        o16_far = v16(*far_args, encoded=True)
        o17_far = v17(*far_args, encoded=True)
        o16_near = v16(*near_args, encoded=True)
        o17_near = v17(*near_args, encoded=True)
    assert torch.allclose(o16_far.logits[0], o17_far.logits[0], atol=1e-10)
    assert not torch.allclose(o16_near.logits[0], o17_near.logits[0], atol=1e-5)

    sub = dict(
        version=LOCALIZED_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        new_parameters=9091,
        parking_boundary_metres=float(bnd),
        nonterminal_arrival_masking=True,
        localized_near_goal_envelope=True,
        stage_updates=64,
        raw_expert_presentations=1000,
        nonterminal_expert_presentations=820,
        terminal_presentations_excluded=180,
        old_valid_kl_weight=1.0,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=LOCALIZED_VERSION,
        updates=64,
        raw_expert_presentations=1000,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=initial['backward_initialization'],
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='a' * 64,
        forward_goal_residual_training=sub,
    )
    validate_goal_forward_receipt(v17, receipt, sub)
    cp = tmp_path / 'v17-v2.pt'
    ckpt = dict(
        schema=v17.schema,
        architecture=v17.architecture,
        model={k: v.cpu() for k, v in v17.state_dict().items()},
        seed=23,
        updates=64,
        parent_sha256=s12,
        parent_v16_sha256=s16,
        input_channels=v17.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=receipt,
    )
    torch.save(ckpt, cp)
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in v17.state_dict().items())

    # Legacy v1 version remains loadable when explicitly configured
    v17_v1, _ = initialize_v17_from_v16(v16, saved16, s16, root_v12_sha=s12, version=V1_VERSION)
    assert v17_v1.forward_goal_residual.localized is False

    # Tampering any v16 residual weight must be rejected by load_direct_policy
    bad = copy.deepcopy(ckpt)
    bad['model']['state_action_residual.heads.0.2.bias'][0] += 0.25
    torch.save(bad, cp)
    with pytest.raises(ValueError, match='frozen digest'):
        load_direct_policy(cp, sha256(cp), 'cpu')
