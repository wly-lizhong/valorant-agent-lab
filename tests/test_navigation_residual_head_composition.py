import copy
import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.observation import HUD, VERSION as OBS
from valorant_lab.navigation.policy import sha256
from valorant_lab.navigation.residual_head_composition import (
    EXPECTED_HEAD_SOURCES,
    VERSION as COMP_VERSION,
    compose_headwise_residual,
)
from valorant_lab.navigation.state_action_residual import initialize_candidate, VERSION as STATE_RESIDUAL
from valorant_lab.navigation.travel import OUTPUT_VERSION, frozen_digest


def _make_sibling_pair(monkeypatch, tmp_path):
    base, initial, args = sources(monkeypatch)
    parent, _ = backward_candidate(base, 23)
    parent_path = tmp_path / 'parent-v12.pt'
    torch.save(dict(model={k: v.cpu() for k, v in parent.state_dict().items()}), parent_path)
    p_sha = sha256(parent_path)

    m_steer, _ = initialize_candidate(parent, 23)
    m_fwd, _ = initialize_candidate(parent, 23)
    with torch.no_grad():
        for h in range(4):
            m_steer.state_action_residual.heads[h][0].weight.add_(0.02 * (h + 1))
            m_steer.state_action_residual.heads[h][0].bias.fill_(0.01 * (h + 1))
            m_steer.state_action_residual.heads[h][-1].weight.fill_(0.1 * (h + 1))
            m_steer.state_action_residual.heads[h][-1].bias.fill_(-0.05 * (h + 1))
            m_fwd.state_action_residual.heads[h][0].weight.sub_(0.03 * (h + 1))
            m_fwd.state_action_residual.heads[h][0].bias.fill_(-0.02 * (h + 1))
            m_fwd.state_action_residual.heads[h][-1].weight.fill_(-0.2 * (h + 1))
            m_fwd.state_action_residual.heads[h][-1].bias.fill_(0.15 * (h + 1))

    def save_v16(m, name, updates):
        saved = dict(
            schema=m.schema,
            architecture=m.architecture,
            model={k: v.cpu() for k, v in m.state_dict().items()},
            seed=23,
            updates=updates,
            parent_sha256=p_sha,
            input_channels=m.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=dict(
                version=OUTPUT_VERSION,
                mode='all-expert',
                updates=updates,
                cumulative_updates=updates,
                frozen_sha256=frozen_digest(m),
                frozen_parameters_unchanged=True,
                parking_parent_verified=True,
                backward_initialization=initial['backward_initialization'],
                backward_residual=BACKWARD,
                all_parent_tensors_unchanged=True,
                state_action_residual=STATE_RESIDUAL,
            ),
        )
        pt = tmp_path / name
        torch.save(saved, pt)
        return pt, sha256(pt), saved

    p_s, sha_s, sv_s = save_v16(m_steer, 'steering.pt', 256)
    p_f, sha_f, sv_f = save_v16(m_fwd, 'forward.pt', 256)
    return (m_steer, sv_s, p_s, sha_s), (m_fwd, sv_f, p_f, sha_f), p_sha, args


def test_compose_headwise_exact_provenance_and_loader_roundtrip(monkeypatch, tmp_path):
    (m_s, sv_s, _, sha_s), (m_f, sv_f, _, sha_f), p_sha, args = _make_sibling_pair(monkeypatch, tmp_path)
    src_sha = 'a' * 64
    composed, receipt, meta = compose_headwise_residual(
        m_s, sv_s, sha_s, m_f, sv_f, sha_f, parent_sha=p_sha, source_sha=src_sha
    )
    assert composed.schema == 'navigation-direct-goal-v16'
    assert receipt['supervised_recipe'] == COMP_VERSION
    assert meta['head_sources'] == EXPECTED_HEAD_SOURCES
    assert meta['optimizer_updates'] == 0

    for k, v in composed.state_dict().items():
        if k.startswith('state_action_residual.heads.0.'):
            assert torch.equal(v, m_f.state_dict()[k].cpu())
            assert not torch.equal(v, m_s.state_dict()[k].cpu())
        elif any(k.startswith(f'state_action_residual.heads.{h}.') for h in (1, 2, 3)):
            assert torch.equal(v, m_s.state_dict()[k].cpu())
            assert not torch.equal(v, m_f.state_dict()[k].cpu())
        else:
            assert torch.equal(v, m_s.state_dict()[k].cpu())

    # Forward output on head 0 matches forward_model exactly; conditioned on same chosen[0], heads 1..3 match steering_model
    composed.eval(); m_s.eval(); m_f.eval()
    out_c = composed(*args, encoded=True)
    out_f = m_f(*args, encoded=True)
    assert torch.equal(out_c.logits[0], out_f.logits[0])
    assert torch.equal(out_c.actions[:, :, 0], out_f.actions[:, :, 0])

    # Roundtrip via load_direct_policy
    cp = tmp_path / 'composed.pt'
    saved = dict(
        schema=composed.schema,
        architecture=composed.architecture,
        model={k: v.cpu() for k, v in composed.state_dict().items()},
        seed=23,
        updates=0,
        parent_sha256=p_sha,
        input_channels=composed.input_channels,
        observation=OBS,
        hud=HUD,
        travel_training=receipt,
        residual_head_composition=meta,
    )
    torch.save(saved, cp)
    loaded = load_direct_policy(cp, sha256(cp), 'cpu')
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in composed.state_dict().items())


def test_compose_rejects_mismatched_lineage_or_tampered_receipt(monkeypatch, tmp_path):
    (m_s, sv_s, _, sha_s), (m_f, sv_f, _, sha_f), p_sha, _ = _make_sibling_pair(monkeypatch, tmp_path)
    src_sha = 'b' * 64

    # Same checkpoint SHA rejected
    with pytest.raises(ValueError, match='Distinct'):
        compose_headwise_residual(m_s, sv_s, sha_s, m_f, sv_f, sha_s, parent_sha=p_sha, source_sha=src_sha)

    # Mismatched parent SHA rejected
    bad_sv_f = copy.deepcopy(sv_f)
    bad_sv_f['parent_sha256'] = 'c' * 64
    with pytest.raises(ValueError, match='parent SHA'):
        compose_headwise_residual(m_s, sv_s, sha_s, m_f, bad_sv_f, sha_f, parent_sha=p_sha, source_sha=src_sha)

    # Mismatched frozen tensor rejected
    bad_f = copy.deepcopy(m_f)
    with torch.no_grad():
        bad_f.fusion[0].bias[0] += 0.5
    with pytest.raises(ValueError, match='Frozen'):
        compose_headwise_residual(m_s, sv_s, sha_s, bad_f, sv_f, sha_f, parent_sha=p_sha, source_sha=src_sha)

    # Tampered saved receipt rejected by load_direct_policy
    composed, receipt, meta = compose_headwise_residual(
        m_s, sv_s, sha_s, m_f, sv_f, sha_f, parent_sha=p_sha, source_sha=src_sha
    )
    cp = tmp_path / 'tampered.pt'
    for tamper in ('missing_subreceipt', 'nonzero_updates', 'base_tamper'):
        bad_saved = dict(
            schema=composed.schema,
            architecture=composed.architecture,
            model={k: v.clone() for k, v in composed.state_dict().items()},
            seed=23,
            updates=0,
            parent_sha256=p_sha,
            input_channels=composed.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=copy.deepcopy(receipt),
            residual_head_composition=copy.deepcopy(meta),
        )
        if tamper == 'missing_subreceipt':
            bad_saved['travel_training'].pop('residual_head_composition')
        elif tamper == 'nonzero_updates':
            bad_saved['travel_training']['residual_head_composition']['optimizer_updates'] = 1
        else:
            bad_saved['model']['fusion.0.bias'][0] += 1.0
        torch.save(bad_saved, cp)
        with pytest.raises(ValueError):
            load_direct_policy(cp, sha256(cp), 'cpu')
