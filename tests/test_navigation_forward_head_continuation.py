import copy
import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.forward_head_continuation import (
    FORWARD_PREFIX,
    MIDPOINT_VERSION,
    VERSION as FWD_VERSION,
    initialize_forward_only_candidate,
    interpolate_forward_siblings,
    non_forward_digest,
    r93_correct_old_head0_kl,
    r93_reference_head0_kl,
    validate_forward_continuation_receipt,
)
from valorant_lab.navigation.observation import HUD, VERSION as OBS
from valorant_lab.navigation.policy import sha256
from valorant_lab.navigation.state_action_residual import initialize_candidate, VERSION as STATE_RESIDUAL
from valorant_lab.navigation.travel import OUTPUT_VERSION, frozen_digest


def _source_v16_fixture(monkeypatch, tmp_path):
    base, initial, args = sources(monkeypatch)
    parent, _ = backward_candidate(base, 23)
    p_path = tmp_path / 'parent-v12.pt'
    torch.save(dict(model={k: v.cpu() for k, v in parent.state_dict().items()}), p_path)
    p_sha = sha256(p_path)

    m, _ = initialize_candidate(parent, 23)
    with torch.no_grad():
        for h in range(4):
            m.state_action_residual.heads[h][0].weight.add_(0.05 * (h + 1))
            m.state_action_residual.heads[h][-1].weight.fill_(0.1 * (h + 1))
            m.state_action_residual.heads[h][-1].bias.fill_(-0.05 * (h + 1))
    saved = dict(
        schema=m.schema,
        architecture=m.architecture,
        model={k: v.cpu() for k, v in m.state_dict().items()},
        seed=23,
        updates=256,
        parent_sha256=p_sha,
        input_channels=m.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=dict(
            version=OUTPUT_VERSION,
            mode='all-expert',
            updates=256,
            cumulative_updates=256,
            frozen_sha256=frozen_digest(m),
            frozen_parameters_unchanged=True,
            parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],
            backward_residual=BACKWARD,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL,
        ),
    )
    s_path = tmp_path / 'source-v16.pt'
    torch.save(saved, s_path)
    return m, saved, sha256(s_path), p_sha, initial, args


def test_only_head0_updates_and_loader_verifies_receipt(monkeypatch, tmp_path):
    src_m, saved, s_sha, p_sha, initial, args = _source_v16_fixture(monkeypatch, tmp_path)
    cand, info = initialize_forward_only_candidate(src_m, saved, s_sha, parent_sha=p_sha)
    assert info['trainable_parameters'] == 16643 and info['frozen_residual_parameters'] == 53391

    # Step 0 parity
    src_m.eval(); cand.eval()
    o_src = src_m(*args, encoded=True)
    o_cand = cand(*args, encoded=True)
    assert all(torch.equal(v, w) for v, w in zip(o_src.logits, o_cand.logits))

    # One gradient step modifies ONLY state_action_residual.heads.0.*
    before_nf = non_forward_digest(cand)
    before_all = {k: v.clone() for k, v in cand.state_dict().items()}
    labels = torch.tensor([1, 0, 1, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    cand.train(); src_m.train()
    opt = torch.optim.AdamW([p for p in cand.parameters() if p.requires_grad], lr=1e-2)
    out = cand(*args, encoded=True, labels=labels, travel_training=True)
    with torch.no_grad():
        ref = src_m(*args, encoded=True, labels=labels, travel_training=True)
    mask = torch.ones(args[0].shape[:2], dtype=torch.bool)
    weights = torch.ones(args[0].shape[:2])
    old_rows = torch.ones(args[0].shape[0], dtype=torch.bool)
    kl_old = r93_correct_old_head0_kl(out.logits[0], ref.logits[0], labels[..., 0], mask, weights, old_rows, 4.0)
    assert float(kl_old.detach()) == pytest.approx(0.0, abs=1e-6)
    z_fake = torch.randn(8, 256)
    kl_ref = r93_reference_head0_kl(cand, src_m, z_fake)
    assert float(kl_ref.detach()) == pytest.approx(0.0, abs=1e-6)
    ce = torch.nn.functional.cross_entropy(out.logits[0].reshape(-1, 3), labels[..., 0].reshape(-1))
    (ce + 0.5 * kl_old + 0.5 * kl_ref).backward()
    opt.step()

    assert non_forward_digest(cand) == before_nf
    assert any(not torch.equal(cand.state_dict()[k], before_all[k]) for k in cand.state_dict() if k.startswith(FORWARD_PREFIX))
    assert not torch.equal(cand.state_dict()['state_action_residual.heads.0.2.bias'], before_all['state_action_residual.heads.0.2.bias'])
    for k, v in cand.state_dict().items():
        if not k.startswith(FORWARD_PREFIX):
            assert torch.equal(v, before_all[k])

    sub = dict(
        version=FWD_VERSION,
        source_v16_sha256=s_sha,
        parent_sha256=p_sha,
        reference_manifest_sha256='d' * 64,
        frozen_sha256=frozen_digest(cand),
        base_sha256=info['base_sha256'],
        non_forward_sha256=before_nf,
        trainable_parameters=16643,
        frozen_residual_parameters=53391,
        source_cumulative_updates=256,
        stage_updates=12,
        raw_expert_presentations=240,
        actual_reference_presentations=32 * 12,
        old_head0_kl_weight=0.5,
        ref_head0_kl_weight=0.5,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='all-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=FWD_VERSION,
        updates=12,
        raw_expert_presentations=240,
        frozen_parameters_unchanged=True,
        frozen_sha256=frozen_digest(cand),
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=initial['backward_initialization'],
        backward_residual=BACKWARD,
        parent_sha256=p_sha,
        source_sha256='e' * 64,
        forward_head_continuation=sub,
    )
    validate_forward_continuation_receipt(cand, receipt, sub)
    cp = tmp_path / 'forward-v16.pt'
    ckpt_obj = dict(
        schema=cand.schema,
        architecture=cand.architecture,
        model={k: v.cpu() for k, v in cand.state_dict().items()},
        seed=23,
        updates=12,
        parent_sha256=p_sha,
        input_channels=cand.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=receipt,
    )
    torch.save(ckpt_obj, cp)
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in cand.state_dict().items())

    # Tampering head 3 (yaw) must fail non_forward_sha256 check in load_direct_policy
    bad = copy.deepcopy(ckpt_obj)
    bad['model']['state_action_residual.heads.3.2.bias'][0] += 0.1
    torch.save(bad, cp)
    with pytest.raises(ValueError, match='steering digest'):
        load_direct_policy(cp, sha256(cp), 'cpu')


def test_forward_head_sibling_midpoint_exact_and_steering_mismatch_rejected(monkeypatch, tmp_path):
    m_a, sv_a, sha_a, p_sha, _, _ = _source_v16_fixture(monkeypatch, tmp_path)
    m_b = copy.deepcopy(m_a)
    with torch.no_grad():
        m_b.state_action_residual.heads[0][0].weight.add_(0.2)
        m_b.state_action_residual.heads[0][-1].bias.add_(-0.3)
    sv_b = copy.deepcopy(sv_a)
    sv_b['model'] = {k: v.cpu() for k, v in m_b.state_dict().items()}
    p_b = tmp_path / 'sibling-b.pt'
    torch.save(sv_b, p_b)
    sha_b = sha256(p_b)

    mid, receipt, sub = interpolate_forward_siblings(
        m_a, sv_a, sha_a, m_b, sv_b, sha_b, parent_sha=p_sha, source_sha='f' * 64
    )
    assert receipt['supervised_recipe'] == MIDPOINT_VERSION and sub['alpha'] == 0.5
    for k, v in mid.state_dict().items():
        if k.startswith(FORWARD_PREFIX):
            assert torch.equal(v, torch.lerp(m_a.state_dict()[k].cpu(), m_b.state_dict()[k].cpu(), 0.5))
        else:
            assert torch.equal(v, m_a.state_dict()[k].cpu())

    cp = tmp_path / 'mid.pt'
    torch.save(
        dict(
            schema=mid.schema,
            architecture=mid.architecture,
            model={k: v.cpu() for k, v in mid.state_dict().items()},
            seed=23,
            updates=0,
            parent_sha256=p_sha,
            input_channels=mid.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
            forward_head_midpoint=sub,
        ),
        cp,
    )
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in mid.state_dict().items())

    # Reject if sibling differs on head 3 (yaw)
    m_bad = copy.deepcopy(m_b)
    with torch.no_grad():
        m_bad.state_action_residual.heads[3][-1].bias[0] += 0.05
    with pytest.raises(ValueError, match='outside state_action_residual.heads.0'):
        interpolate_forward_siblings(m_a, sv_a, sha_a, m_bad, sv_b, sha_b, parent_sha=p_sha, source_sha='f' * 64)

