import copy
import pytest
import torch

from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as backward_candidate, VERSION as BACKWARD
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.goal_forward_yaw_residual import (
    BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
    BOUNDED_CRUISE_GATE_FLOOR,
    BOUNDED_CRUISE_GATE_INIT_BIAS,
    COMPOSED_VERSION,
    CONVEX_GATE_HEAD3_VERSION,
    CORRIDOR_GATE_INIT_BIAS,
    CORRIDOR_GATE_PARAMS_EXPECTED,
    DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
    DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
    FWD_PARAMS_EXPECTED,
    HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
    INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
    INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
    NONCRUISE_BOUNDED_GATE_VERSION,
    P54_NOOP_MODULATED_GATE_VERSION,
    R54_CALIBRATED_HEAD3_VERSION,
    SAR_HEAD3_PARAMS_EXPECTED,
    SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
    STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
    STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
    TRUST_CORRIDOR_VERSION,
    TRUST_YAW_CAP_LOGITS,
    VERSION as V20_VERSION,
    YAW_PARAMS_EXPECTED,
    compose_orthogonal_v20,
    compute_unaligned_same_side_stat_turn_head0_mask,
    convex_corridor_gate_head3_loss,
    deadlock_r54_noop_modulated_gate_head3_loss,
    deadlock_release_bounded_cruise_gate_head3_loss,
    head0_clean_approach_supervised_loss,
    head0_clean_nonbraking_supervised_loss,
    head0_decoupled_supervised_loss,
    head0_inband_aligned_nonbraking_supervised_loss,
    head3_correction_only_supervised_loss,
    head3_decoupled_supervised_loss,
    hemisphere_stat_bounded_cruise_gate_head3_loss,
    initialize_v20_from_v16,
    initialize_v20_v5_from_v16,
    initialize_v20_v6_from_v16,
    initialize_v20_v7_from_v16,
    initialize_v20_v8_from_v16,
    initialize_v20_v9_from_v16,
    initialize_v20_v10_from_v16,
    initialize_v20_v11_from_v16,
    initialize_v20_v12_from_v16,
    initialize_v20_v13_from_v16,
    initialize_v20_v14_from_v16,
    initialize_v20_v15_from_v16,
    initialize_v20_v16_from_v16,
    initialize_v20_v17_from_v16,
    noncruise_bounded_cruise_gate_head3_loss,
    old_nonterminal_aligned_moving_head0_kl,
    old_nonterminal_soft_decel_free_head0_kl,
    old_nonterminal_moving_head0_kl,
    old_nonterminal_single_head_kl,
    old_valid_single_head_kl,
    opposite_large_yaw_reversal_loss,
    public_approach_forward_envelope,
    public_corridor_yaw_envelope,
    public_forward_hemisphere_stat_support,
    r54_noop_modulated_gate_head3_loss,
    r54_old_expert_yaw_kl_and_l2,
    teacher_correct_expert_yaw_kl,
    validate_goal_forward_yaw_receipt,
)
from valorant_lab.navigation.forward_goal_residual import initialize_v17_from_v16
from valorant_lab.navigation.observation import HUD, VERSION as OBS
from valorant_lab.navigation.policy import sha256
from valorant_lab.navigation.state_action_residual import initialize_candidate, VERSION as STATE_RESIDUAL
from valorant_lab.navigation.travel import OUTPUT_VERSION, frozen_digest


def _make_v12_and_v16(monkeypatch, tmp_path):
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
            v16.state_action_residual.heads[h][-1].weight.fill_(0.04 * (h + 1))
            v16.state_action_residual.heads[h][-1].bias.fill_(-0.02 * (h + 1))
            v16.state_action_residual.heads[h][-1].bias[0] += 0.45 * (h + 1)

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
    return v12, s12, v16, saved16, sha256(p16), initial, args


def test_public_approach_forward_and_corridor_yaw_envelopes():
    goals = torch.zeros(6, 16)
    goals[:, 2] = torch.tensor([0.4821, 0.525, 0.680, 1.067, 1.245, 5.894]) / 25.0
    f_env = public_approach_forward_envelope(goals)
    y_env = public_corridor_yaw_envelope(goals)
    assert f_env.shape == (6, 1) and y_env.shape == (6, 1)
    assert float(f_env[1, 0]) > 0.98
    assert float(f_env[3, 0]) > 0.97
    assert float(f_env[4, 0]) > 0.95
    assert float(f_env[5, 0]) < 1e-8
    assert float(y_env[0, 0]) < 0.045
    assert float(y_env[2, 0]) > 0.999
    assert float(y_env[5, 0]) > 0.999


def test_teacher_correct_expert_yaw_kl_ymass_and_masking():
    t_h3 = torch.zeros(1, 2, 9)
    t_h3[0, 0, 0] = 3.0  # matches expert 0
    t_h3[0, 1, 4] = 3.0  # disagrees with expert 0
    stu_h3 = torch.zeros(1, 2, 9)
    actions3 = torch.tensor([[0, 0]])
    sup_mask = torch.tensor([[True, True]])
    valid = torch.tensor([[True, True]])
    weights = torch.tensor([[8.0, 8.0]])
    yaw_w = torch.ones(9)
    yaw_w[0] = 5.0
    old_rows = torch.tensor([True])

    kl_val = teacher_correct_expert_yaw_kl(stu_h3, t_h3, actions3, sup_mask, valid, weights, yaw_w, old_rows, 2.0)
    assert float(kl_val) > 1.0

    only_wrong = torch.tensor([[False, True]])
    kl_wrong = teacher_correct_expert_yaw_kl(stu_h3, t_h3, actions3, only_wrong, valid, weights, yaw_w, old_rows, 2.0)
    assert float(kl_wrong) == 0.0


def test_v20_v3_r101_trust_corridor_yaw_and_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_from_v16(
        v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12, version=TRUST_CORRIDOR_VERSION
    )
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    assert v20.schema == 'navigation-direct-goal-v20'
    assert info['corridor_safe_yaw'] is True
    assert info['yaw_cap_logits'] == TRUST_YAW_CAP_LOGITS == 1.5
    assert info['forward_parameters'] == FWD_PARAMS_EXPECTED
    assert info['yaw_parameters'] == YAW_PARAMS_EXPECTED == 9609

    v16.eval(); v20.eval()
    o16 = v16(*args, encoded=True)
    o20 = v20(*args, encoded=True)
    assert all(torch.equal(a, b) for a, b in zip(o16.logits, o20.logits))
    assert torch.equal(o16.actions, o20.actions)

    near_args = list(args)
    near_goals = args[2].clone()
    near_goals[..., 2] = 1.05 / 25.0
    near_args[2] = near_goals
    labels = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    b_sz, t_sz = args[0].shape[:2]
    sup_mask = torch.ones((b_sz, t_sz), dtype=torch.bool)
    valid = torch.ones((b_sz, t_sz), dtype=torch.bool)
    weights = torch.ones((b_sz, t_sz))
    yaw_w = torch.ones(9)
    old_rows = torch.ones(b_sz, dtype=torch.bool)
    steer_corr = torch.zeros(b_sz, dtype=torch.bool)
    norms = [[float(b_sz * t_sz), float(b_sz * t_sz)], [1.0, 1.0]]

    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}

    v20.train(); v16.train()
    out_joint = v20(*near_args, encoded=True, labels=labels, travel_training=True)
    with torch.no_grad():
        ref16 = v16(*near_args, encoded=True, labels=labels, travel_training=True)
    lf, _ = head0_decoupled_supervised_loss(out_joint.logits[0], labels[..., 0], sup_mask, valid, weights, old_rows, norms)
    ly, _ = head3_decoupled_supervised_loss(out_joint.logits[3], labels[..., 3], sup_mask, valid, weights, yaw_w, old_rows, steer_corr, norms)
    r101_kl = teacher_correct_expert_yaw_kl(out_joint.logits[3], ref16.logits[3], labels[..., 3], sup_mask, valid, weights, yaw_w, old_rows, norms[0][1])
    assert float(r101_kl.detach()) == pytest.approx(0.0, abs=1e-6)
    (lf + ly + r101_kl).backward()

    opt_f = torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2)
    opt_y = torch.optim.AdamW(list(v20.yaw_goal_residual.parameters()), lr=5e-2)
    opt_f.step()
    opt_y.step()

    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    h3_feat = torch.randn(2, 280)
    prev_y = torch.tensor([0, 8])
    g_a = torch.zeros(2, 16)
    g_a[:, 2] = 12.6 / 25.0
    g_a[:, 0], g_a[:, 1], g_a[:, 3], g_a[:, 4] = 0.5, 0.4, 0.6, 0.8
    g_b = g_a.clone()
    g_b[:, 0], g_b[:, 1], g_b[:, 3], g_b[:, 4] = -0.5, -0.4, -0.6, -0.8
    with torch.no_grad():
        dy_a = v20.yaw_goal_residual(h3_feat, g_a, prev_y)
        dy_b = v20.yaw_goal_residual(h3_feat, g_b, prev_y)
    assert torch.equal(dy_a, dy_b)
    assert torch.all(dy_a.abs() <= TRUST_YAW_CAP_LOGITS + 1e-5)

    sub = dict(
        version=TRUST_CORRIDOR_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=YAW_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + YAW_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        r54_correct_expert_only_yaw_kl=True,
        r101_ymass_correct_expert_yaw_kl=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        yaw_cap_logits=TRUST_YAW_CAP_LOGITS,
        stage_updates=128,
        raw_expert_presentations=1024,
        nonterminal_expert_presentations=800,
        terminal_presentations_excluded=224,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=TRUST_CORRIDOR_VERSION,
        updates=128,
        raw_expert_presentations=1024,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='a' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)

    p20 = tmp_path / 'ckpt-v20-v3.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=128,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in v20.state_dict().items())


def test_compose_orthogonal_v20_headwise_parity_and_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v17, _ = initialize_v17_from_v16(v16, saved16, s16, root_v12_sha=s12)
    v20, _ = initialize_v20_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    with torch.no_grad():
        v17.forward_goal_residual.net[-1].weight.fill_(0.12)
        v17.forward_goal_residual.net[-1].bias.copy_(torch.tensor([-0.2, 0.35, -0.1]))
        v20.yaw_goal_residual.net[-1].weight.fill_(-0.08)
        v20.yaw_goal_residual.net[-1].bias.copy_(torch.linspace(-0.3, 0.3, 9))

    saved17 = dict(schema=v17.schema, seed=23, parent_sha256=s12, parent_v16_sha256=s16)
    saved20 = dict(schema=v20.schema, seed=23, parent_sha256=s12, parent_v16_sha256=s16)
    s17, s20 = 'b' * 64, 'c' * 64

    comp, sub = compose_orthogonal_v20(
        v17, saved17, s17,
        v20, saved20, s20,
        parent_v16_model=v16, parent_v16_sha=s16, root_v12_sha=s12,
    )
    assert comp.schema == 'navigation-direct-goal-v20'
    assert comp.architecture['navigation_goal_forward_yaw_residual'] == COMPOSED_VERSION
    assert not any(p.requires_grad for p in comp.parameters())

    near_args = list(args)
    near_goals = args[2].clone()
    near_goals[..., 2] = 0.62 / 25.0
    near_args[2] = near_goals
    labels = torch.tensor([1, 0, 1, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    with torch.no_grad():
        comp.train(); v17.train(); v20.train()
        oc = comp(*near_args, encoded=True, labels=labels, travel_training=True)
        o17 = v17(*near_args, encoded=True, labels=labels, travel_training=True)
        o20 = v20(*near_args, encoded=True, labels=labels, travel_training=True)
    for h in (0, 1, 2):
        assert torch.equal(oc.logits[h], o17.logits[h])
    for h in (1, 2, 3):
        assert torch.equal(oc.logits[h], o20.logits[h])

    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=COMPOSED_VERSION,
        updates=0,
        optimizer_updates=0,
        frozen_parameters_unchanged=True,
        frozen_sha256=sub['frozen_sha256'],
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='d' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(comp, receipt, sub)
    pc = tmp_path / 'ckpt-v20-v4.pt'
    torch.save(
        dict(
            schema=comp.schema,
            architecture=comp.architecture,
            model={k: v.cpu() for k, v in comp.state_dict().items()},
            seed=23,
            updates=0,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            forward_source_v17_sha256=s17,
            yaw_source_v20_sha256=s20,
            input_channels=comp.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        pc,
    )
    loaded = load_direct_policy(pc, sha256(pc), 'cpu')
    assert loaded.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in comp.state_dict().items())


def test_v20_v5_r54_expert_kl_head3_and_clean_approach_forward_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v5_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12, seed=627321)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == R54_CALIBRATED_HEAD3_VERSION
    assert v20.yaw_goal_residual is None
    assert info['forward_parameters'] == FWD_PARAMS_EXPECTED == 9091
    assert info['yaw_parameters'] == SAR_HEAD3_PARAMS_EXPECTED == 18569

    # Zero-update parity: heads 0..2 match R101 v16, head 3 matches R54 v12 under shared teacher labels
    labels = torch.tensor([1, 0, 1, 4, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12 = v12(*args, encoded=True, labels=labels, travel_training=True)
        o16 = v16(*args, encoded=True, labels=labels, travel_training=True)
        o20 = v20(*args, encoded=True, labels=labels, travel_training=True)
    for h in (0, 1, 2):
        assert torch.equal(o20.logits[h], o16.logits[h])
    assert torch.equal(o20.logits[3], o12.logits[3])

    # Verify clean approach forward loss masks out <=1.85m stationary-turn forward=0 frames in correction rows
    logits0 = torch.zeros(2, 2, 3, requires_grad=True)
    actions0 = torch.tensor([[1, 0], [0, 1]])  # row 1 frame 0 is forward=0 at 0.774m (must be masked!)
    goals_loss = torch.zeros(2, 2, 16)
    goals_loss[..., 2] = 0.774 / 25.0
    sup_m = torch.ones(2, 2, dtype=torch.bool)
    val_m = torch.ones(2, 2, dtype=torch.bool)
    w_m = torch.ones(2, 2) * 8.0
    old_r = torch.tensor([True, False])
    norms = [[4.0, 4.0], [4.0, 4.0]]
    sup0, parts0 = head0_clean_approach_supervised_loss(logits0, actions0, goals_loss, sup_m, val_m, w_m, old_r, norms)
    # Row 1 only supervises frame 1 (1 frame * 8.0 / 4.0 / 4.0 = 0.5 * ce); changing row 1 frame 0 action to 0 has zero corr_h0_ce contribution if frame 1 masked
    only_stationary_turn = torch.tensor([[False, False], [True, False]])
    _, parts_zero = head0_clean_approach_supervised_loss(logits0, actions0, goals_loss, only_stationary_turn, val_m, w_m, old_r, norms)
    assert float(parts_zero['corr_h0_ce'].detach()) == 0.0
    assert float(parts0['corr_h0_ce'].detach()) > 0.0

    # Verify Head-3 correction-only CE ignores old_rows (0 double-counting) and R54 expert KL + L2 update only allowed prefixes
    before_digest = frozen_digest(v20)
    before_frozen = {
        k: v.clone() for k, v in v20.state_dict().items()
        if not k.startswith(('forward_goal_residual.', 'state_action_residual.heads.3.'))
    }
    near_args = list(args)
    near_goals = args[2].clone()
    near_goals[..., 2] = 1.10 / 25.0
    near_args[2] = near_goals
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz))
    yaw_w = torch.ones(9) * 5.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)

    with torch.no_grad():
        ref12_near = v12(*near_args, encoded=True, labels=labels, travel_training=True)
    out20 = v20(*near_args, encoded=True, labels=labels, travel_training=True)
    lf, _ = head0_clean_approach_supervised_loss(out20.logits[0], labels[..., 0], near_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]])
    ly_corr, yparts = head3_correction_only_supervised_loss(out20.logits[3], labels[..., 3], sup_b, val_b, w_b, yaw_w, old_b, steer_c, 4.0)
    assert float(ly_corr.detach()) == 0.0 and float(yparts['corr_h3_ce'].detach()) == 0.0
    r54_kl, sar_l2 = r54_old_expert_yaw_kl_and_l2(out20.logits[3], ref12_near.logits[3], out20.logits[3] - ref12_near.logits[3], sup_b, val_b, old_b)
    assert float(r54_kl.detach()) == pytest.approx(0.0, abs=1e-6)
    (lf + r54_kl + sar_l2).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.state_action_residual.heads[3].parameters()), lr=5e-2).step()

    assert frozen_digest(v20) == before_digest
    for k, expected in before_frozen.items():
        assert torch.equal(v20.state_dict()[k], expected)

    # Verify <=0.482m inner arrival cutoff attenuates trained state_action_residual.heads[3] inside goal circle
    with torch.no_grad():
        v20.state_action_residual.heads[3][-1].bias.fill_(4.0)
        in_circle_args = list(args)
        g_in = args[2].clone()
        g_in[..., 2] = 0.480 / 25.0
        in_circle_args[2] = g_in
        o12_in = v12(*in_circle_args, encoded=True, labels=labels, travel_training=True)
        o20_in = v20(*in_circle_args, encoded=True, labels=labels, travel_training=True)
    assert float((o20_in.logits[3] - o12_in.logits[3]).abs().max()) < 0.20

    sub = dict(
        version=R54_CALIBRATED_HEAD3_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=SAR_HEAD3_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + SAR_HEAD3_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        no_double_counted_old_yaw_ce=True,
        r54_old_expert_yaw_kl=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=61674,
        nonterminal_expert_presentations=40100,
        terminal_presentations_excluded=21574,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=R54_CALIBRATED_HEAD3_VERSION,
        updates=256,
        raw_expert_presentations=61674,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='e' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v5.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v6_convex_corridor_gate_head3_and_clean_approach_forward_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v6_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == CONVEX_GATE_HEAD3_VERSION
    assert v20.yaw_goal_residual is None
    assert v20.corridor_yaw_gate is not None
    assert info['forward_parameters'] == FWD_PARAMS_EXPECTED == 9091
    assert info['yaw_parameters'] == CORRIDOR_GATE_PARAMS_EXPECTED == 9441

    # Verify zero-update parity on heads 0..2 with R101 v16 and convex R54/R101 interpolation on head 3
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12 = v12(*far_args, encoded=True, labels=labels, travel_training=True)
        o16 = v16(*far_args, encoded=True, labels=labels, travel_training=True)
        o20 = v20(*far_args, encoded=True, labels=labels, travel_training=True)
    for h in (0, 1, 2):
        assert torch.equal(o20.logits[h], o16.logits[h])
    g0 = float(torch.sigmoid(torch.tensor(CORRIDOR_GATE_INIT_BIAS)))
    expected_h3 = o12.logits[3] + (g0 * public_corridor_yaw_envelope(far_goals)) * (o16.logits[3] - o12.logits[3])
    assert torch.allclose(o20.logits[3], expected_h3, atol=1e-5)
    agree = o12.logits[3].argmax(-1) == o16.logits[3].argmax(-1)
    assert torch.all(o20.logits[3].argmax(-1)[agree] == o12.logits[3].argmax(-1)[agree])

    # Verify corridor-safe invariance to unoccluded Euclidean bearing coordinates
    hf3 = torch.randn(2, 280)
    prev_a = torch.zeros(2, 8, dtype=torch.long)
    prev_a[0, 0], prev_a[0, 3] = 2, 0
    prev_a[1, 0], prev_a[1, 3] = 1, 4
    ga = torch.zeros(2, 16)
    ga[:, 2] = 10.0 / 25.0
    ga[:, 0], ga[:, 1], ga[:, 3], ga[:, 4] = 0.6, 0.3, 0.7, 0.7
    gb = ga.clone()
    gb[:, 0], gb[:, 1], gb[:, 3], gb[:, 4] = -0.6, -0.3, -0.7, -0.7
    with torch.no_grad():
        assert torch.equal(v20.corridor_yaw_gate(hf3, prev_a, ga), v20.corridor_yaw_gate(hf3, prev_a, gb))

    # Verify training step updates ONLY forward_goal_residual and corridor_yaw_gate (all 4 v16 SAR heads frozen!)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    near_args = list(args)
    near_goals = args[2].clone()
    near_goals[..., 2] = 1.08 / 25.0
    near_args[2] = near_goals
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0
    yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    if b_sz > 1:
        old_b[-1] = False
        steer_c[-1] = True

    with torch.no_grad():
        ref12_n = v12(*near_args, encoded=True, labels=labels, travel_training=True)
        ref16_n = v16(*near_args, encoded=True, labels=labels, travel_training=True)
    out20 = v20(*near_args, encoded=True, labels=labels, travel_training=True)
    lf, _ = head0_clean_approach_supervised_loss(
        out20.logits[0], labels[..., 0], near_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    gate_dummy = v20.corridor_yaw_gate(
        torch.randn(b_sz, t_sz, 280), near_args[3], near_goals
    )
    ly, yparts = convex_corridor_gate_head3_loss(
        out20.logits[3], ref12_n.logits[3], ref16_n.logits[3], gate_dummy, labels[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    assert torch.isfinite(lf) and torch.isfinite(ly) and float(yparts['g_open'].detach()) >= 0.0
    (lf + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()

    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    # Verify <=0.482m inner arrival cutoff attenuates gated residual inside goal circle even if gate saturates to ~1.0
    with torch.no_grad():
        v20.corridor_yaw_gate.net[-1].bias.fill_(8.0)
        in_args = list(args)
        g_in = args[2].clone()
        g_in[..., 2] = 0.480 / 25.0
        in_args[2] = g_in
        o12_in = v12(*in_args, encoded=True, labels=labels, travel_training=True)
        o16_in = v16(*in_args, encoded=True, labels=labels, travel_training=True)
        o20_in = v20(*in_args, encoded=True, labels=labels, travel_training=True)
        max_raw_d93 = float((o16_in.logits[3] - o12_in.logits[3]).abs().max())
        max_gated_d93 = float((o20_in.logits[3] - o12_in.logits[3]).abs().max())
    assert max_gated_d93 < 0.05 * max_raw_d93 + 1e-6

    sub = dict(
        version=CONVEX_GATE_HEAD3_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=CORRIDOR_GATE_INIT_BIAS,
        forward_updates=128,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=63680,
        nonterminal_expert_presentations=42792,
        terminal_presentations_excluded=20888,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=CONVEX_GATE_HEAD3_VERSION,
        updates=256,
        raw_expert_presentations=63680,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v6.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=128,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v7_noncruise_full_release_and_bounded_cruise_gate_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v7_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == NONCRUISE_BOUNDED_GATE_VERSION
    assert v20.corridor_yaw_gate.noncruise_full_release is True
    assert v20.corridor_yaw_gate.cruise_floor == BOUNDED_CRUISE_GATE_FLOOR == 0.45

    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals

    # 1) Non-cruise (forward_choice == 0): exact R101 Head-3 release (times corridor envelope ~1.0)
    labels_nc = torch.tensor([0, 0, 0, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o16_nc = v16(*far_args, encoded=True, labels=labels_nc, travel_training=True)
        o20_nc = v20(*far_args, encoded=True, labels=labels_nc, travel_training=True)
    assert torch.allclose(o20_nc.logits[3], o16_nc.logits[3], atol=1e-4)

    # 2) Cruise (forward_choice == 1): bounded convex interpolation 0.45 + 0.55 * sigmoid(-2.0)
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o20_cr = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    g_cr = BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    exp_cr = o12_cr.logits[3] + (g_cr * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(o20_cr.logits[3], exp_cr, atol=1e-5)

    # 3) Loss + optimizer update leaves all frozen v16/v12 tensors bit-for-bit untouched
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0
    yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    ly.backward()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=NONCRUISE_BOUNDED_GATE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        noncruise_full_release=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=128,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=NONCRUISE_BOUNDED_GATE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v7.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=128,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v8_r54_noop_modulated_gate_and_clean_nonterminal_head0_kl_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v8_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == P54_NOOP_MODULATED_GATE_VERSION
    assert v20.corridor_yaw_gate.r54_noop_modulated is True
    assert v20.corridor_yaw_gate.noncruise_full_release is False
    assert v20.corridor_yaw_gate.cruise_floor == BOUNDED_CRUISE_GATE_FLOOR == 0.45

    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals

    # 1) Backward (forward_choice == 2): exact R101 Head-3 release (times corridor envelope ~1.0)
    labels_back = torch.tensor([2, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o16_bk = v16(*far_args, encoded=True, labels=labels_back, travel_training=True)
        o20_bk = v20(*far_args, encoded=True, labels=labels_back, travel_training=True)
    assert torch.allclose(o20_bk.logits[3], o16_bk.logits[3], atol=1e-4)

    # 2) Direct gate check: stationary deadlock (R54 predicts yaw=4) opens to ~1.0; stationary active turn (R54 predicts yaw=8) stays ~sigmoid(-2.0)
    hf3 = torch.randn(2, 280)
    prev_a = torch.zeros(2, 8, dtype=torch.long)
    gl_2 = torch.zeros(2, 16)
    gl_2[:, 2] = 8.0 / 25.0
    fc_stat = torch.tensor([0, 0])
    base3_pair = torch.zeros(2, 9)
    base3_pair[0, 4] = 12.0   # stationary NOOP deadlock -> p54_noop ~ 1.0 -> g ~ 1.0
    base3_pair[1, 8] = 12.0   # stationary active right turn -> p54_noop ~ 0.0 -> g ~ sigmoid(-2.0) = 0.1192
    with torch.no_grad():
        g_pair = v20.corridor_yaw_gate(hf3, prev_a, gl_2, forward_choice=fc_stat, base3_logits=base3_pair)
    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    assert float(g_pair[0, 0]) > 0.999
    assert float(g_pair[1, 0]) == pytest.approx(s0, abs=1e-4)

    # 3) Clean non-terminal Head-0 KL masks out <=1.35m teacher stop (argmax==0) and ~sup_mask terminal frames
    stu0 = torch.zeros(1, 3, 3, requires_grad=True)
    tch0 = torch.zeros(1, 3, 3)
    tch0[0, 0, 0] = 4.0  # d=0.55m premature stop -> MUST BE MASKED OUT
    tch0[0, 1, 0] = 4.0  # d=1.60m far stop -> MUST BE KEPT
    tch0[0, 2, 1] = 4.0  # d=0.55m moving forward -> MUST BE KEPT
    gl_kl = torch.zeros(1, 3, 16)
    gl_kl[0, :, 2] = torch.tensor([0.55, 1.60, 0.55]) / 25.0
    val_kl = torch.ones(1, 3, dtype=torch.bool)
    old_kl = torch.tensor([True])
    only_near_stop = torch.tensor([[True, False, False]])
    assert float(old_nonterminal_moving_head0_kl(stu0, tch0, gl_kl, only_near_stop, val_kl, old_kl).detach()) == 0.0
    kept_frames = torch.tensor([[False, True, True]])
    assert float(old_nonterminal_moving_head0_kl(stu0, tch0, gl_kl, kept_frames, val_kl, old_kl).detach()) > 0.05

    # 4) Full forward + loss + optimizer step leaves all frozen v16/v12 tensors bit-for-bit untouched
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0
    yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    eff_g = v20.corridor_yaw_gate.compute_r54_noop_modulated_gate(raw_s, labels_cr[..., 0], o12_cr.logits[3])
    exp_h3 = o12_cr.logits[3] + (eff_g * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(out20.logits[3], exp_h3, atol=1e-5)

    ly, _ = r54_noop_modulated_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, eff_g, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    ly.backward()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=P54_NOOP_MODULATED_GATE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        r54_noop_modulated_gate=True,
        old_nonterminal_moving_head0_kl=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=P54_NOOP_MODULATED_GATE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v8.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v9_deadlock_release_bounded_cruise_gate_and_nonbraking_head0_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v9_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION
    assert v20.corridor_yaw_gate.deadlock_only_stat_release is True
    assert v20.corridor_yaw_gate.r54_noop_modulated is False
    assert v20.corridor_yaw_gate.noncruise_full_release is False
    assert v20.corridor_yaw_gate.cruise_floor == BOUNDED_CRUISE_GATE_FLOOR == 0.45

    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals

    # 1) Backward (forward_choice == 2): exact g = 1.0 -> full R101 Head-3 release (times corridor envelope ~1.0)
    labels_back = torch.tensor([2, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o16_bk = v16(*far_args, encoded=True, labels=labels_back, travel_training=True)
        o20_bk = v20(*far_args, encoded=True, labels=labels_back, travel_training=True)
    assert torch.allclose(o20_bk.logits[3], o16_bk.logits[3], atol=1e-4)

    # 2) Direct 4-regime gate check:
    #    row 0: backward (c0=2, R54 yaw=8) -> exact 1.0
    #    row 1: stationary deadlock (c0=0, R54 argmax==4) -> exact 1.0 (even with weak soft margin!)
    #    row 2: stationary active turn (c0=0, R54 argmax==8) -> s0 = sigmoid(-2.0) ~ 0.1192
    #    row 3: cruise (c0=1, R54 argmax==8) -> 0.45 + 0.55 * s0 ~ 0.5156 (unscaled by p54_noop!)
    hf3 = torch.randn(4, 280)
    prev_a = torch.zeros(4, 8, dtype=torch.long)
    gl_4 = torch.zeros(4, 16)
    gl_4[:, 2] = 8.0 / 25.0
    fc_4 = torch.tensor([2, 0, 0, 1])
    base3_4 = torch.zeros(4, 9)
    base3_4[0, 8] = 5.0
    base3_4[1, 4] = 0.25   # weak argmax==4 deadlock still releases to exact 1.0!
    base3_4[2, 8] = 5.0
    base3_4[3, 8] = 5.0
    with torch.no_grad():
        g_4 = v20.corridor_yaw_gate(hf3, prev_a, gl_4, forward_choice=fc_4, base3_logits=base3_4)
    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    assert float(g_4[0, 0]) == 1.0
    assert float(g_4[1, 0]) == 1.0
    assert float(g_4[2, 0]) == pytest.approx(s0, abs=1e-5)
    assert float(g_4[3, 0]) == pytest.approx(BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0, abs=1e-5)

    # 3) Clean non-braking Head-0 supervised loss:
    #    masks <=0.90m [0, 0, *, *] stops in old_rows, keeps <=0.90m [0, 2, 1, 5] strafe frames & >0.90m stops
    logits0_t = torch.zeros(1, 3, 3)
    logits0_t[..., 1] = 3.0  # model predicts forward=1, so forward=0 label incurs high CE if unmasked
    act_t = torch.zeros(1, 3, 8, dtype=torch.long)
    act_t[0, 0, 0], act_t[0, 0, 1] = 0, 0  # d=0.75m non-strafe stop -> MASKED OUT in old_rows
    act_t[0, 1, 0], act_t[0, 1, 1] = 0, 2  # d=0.75m strafe [0,2,..] -> KEPT in old_rows
    act_t[0, 2, 0], act_t[0, 2, 1] = 0, 0  # d=1.20m far stationary turn -> KEPT in old_rows
    gl_h0 = torch.zeros(1, 3, 16)
    gl_h0[0, :, 2] = torch.tensor([0.75, 0.75, 1.20]) / 25.0
    val_h0 = torch.ones(1, 3, dtype=torch.bool)
    w_h0 = torch.ones(1, 3) * 8.0
    old_h0 = torch.tensor([True])
    norms_h0 = [[4.0, 4.0], [4.0, 4.0]]
    sup_only_braking, p_brk = head0_clean_nonbraking_supervised_loss(
        logits0_t, act_t, gl_h0, torch.tensor([[True, False, False]]), val_h0, w_h0, old_h0, norms_h0
    )
    assert float(sup_only_braking) == 0.0 and float(p_brk['old_h0_ce']) == 0.0
    _, p_strafe = head0_clean_nonbraking_supervised_loss(
        logits0_t, act_t, gl_h0, torch.tensor([[False, True, False]]), val_h0, w_h0, old_h0, norms_h0
    )
    _, p_far = head0_clean_nonbraking_supervised_loss(
        logits0_t, act_t, gl_h0, torch.tensor([[False, False, True]]), val_h0, w_h0, old_h0, norms_h0
    )
    assert float(p_strafe['old_h0_ce']) > 0.5 and float(p_far['old_h0_ce']) > 0.5

    # 4) Non-terminal old Head-0 KL masks ~sup_mask terminal parked frames while keeping non-terminal frames
    stu_kl = torch.zeros(1, 2, 3)
    tch_kl = torch.zeros(1, 2, 3)
    tch_kl[0, 0, 0] = 4.0  # terminal ~sup_mask frame -> MASKED OUT
    tch_kl[0, 1, 1] = 4.0  # nonterminal sup_mask frame -> KEPT
    assert float(old_nonterminal_single_head_kl(
        stu_kl, tch_kl, torch.tensor([[False, False]]), torch.ones(1, 2, dtype=torch.bool), old_h0
    )) == 0.0
    assert float(old_nonterminal_single_head_kl(
        stu_kl, tch_kl, torch.tensor([[False, True]]), torch.ones(1, 2, dtype=torch.bool), old_h0
    )) > 0.1

    # 5) Full forward + loss + optimizer step leaves all frozen v16/v12 tensors bit-for-bit untouched
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0
    yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    eff_g = v20.corridor_yaw_gate.compute_deadlock_release_bounded_cruise_gate(raw_s, labels_cr[..., 0], o12_cr.logits[3])
    exp_h3 = o12_cr.logits[3] + (eff_g * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(out20.logits[3], exp_h3, atol=1e-5)

    lf, _ = head0_clean_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_single_head_kl(out20.logits[0], o16_cr.logits[0], sup_b, val_b, old_b)
    ly, _ = deadlock_release_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, eff_g, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        deadlock_only_stat_release=True,
        nonterminal_old_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=128,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=DEADLOCK_RELEASE_BOUNDED_CRUISE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v9.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=128,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v10_deadlock_r54_noop_modulated_gate_and_clean_moving_kl_head0_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v10_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == DEADLOCK_NOOP_MODULATED_CLEAN_VERSION
    assert v20.corridor_yaw_gate.deadlock_r54_noop_modulated is True
    assert v20.corridor_yaw_gate.deadlock_only_stat_release is False
    assert v20.corridor_yaw_gate.r54_noop_modulated is False
    assert v20.corridor_yaw_gate.noncruise_full_release is False
    assert v20.corridor_yaw_gate.cruise_floor == BOUNDED_CRUISE_GATE_FLOOR == 0.45

    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals

    # 1) 5-regime gate check:
    #    row 0: backward (c0=2, R54=8) -> exact 1.0
    #    row 1: stationary deadlock (c0=0, R54 argmax==4 even with weak 0.20 margin!) -> exact 1.0 (cures 040 & 002 d=6.4m)
    #    row 2: stationary active turn (c0=0, R54=8 strong) -> p54_noop ~ 0 -> ~s0 (cures 038 & 034 f41)
    #    row 3: cruise straight (c0=1, R54=4 strong) -> p54_noop ~ 1 -> ~0.45 + 0.55*s0
    #    row 4: cruise active turn (c0=1, R54=0 strong) -> p54_noop ~ 0 -> ~s0 (cures 019 f53)
    hf3 = torch.randn(5, 280)
    prev_a = torch.zeros(5, 8, dtype=torch.long)
    gl_5 = torch.zeros(5, 16)
    gl_5[:, 2] = 8.0 / 25.0
    fc_5 = torch.tensor([2, 0, 0, 1, 1])
    base3_5 = torch.zeros(5, 9)
    base3_5[0, 8] = 8.0
    base3_5[1, 4] = 0.20
    base3_5[2, 8] = 12.0
    base3_5[3, 4] = 12.0
    base3_5[4, 0] = 12.0
    with torch.no_grad():
        g_5 = v20.corridor_yaw_gate(hf3, prev_a, gl_5, forward_choice=fc_5, base3_logits=base3_5)
    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    assert float(g_5[0, 0]) == 1.0
    assert float(g_5[1, 0]) == 1.0
    assert float(g_5[2, 0]) == pytest.approx(s0, abs=1e-4)
    assert float(g_5[3, 0]) == pytest.approx(BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0, abs=1e-4)
    assert float(g_5[4, 0]) == pytest.approx(s0, abs=1e-4)

    # 2) Verify g_shrink ONLY penalizes straight (actions3 == 4) both_ok frames, NOT turning (actions3 == 0) both_ok frames
    r54_turn = torch.zeros(1, 1, 9); r54_turn[0, 0, 0] = 6.0
    r101_turn = torch.zeros(1, 1, 9); r101_turn[0, 0, 0] = 6.0
    raw_s_hi = torch.full((1, 1, 1), 0.90)
    eff_g_hi = torch.full((1, 1, 1), 0.90)
    _, parts_turn = deadlock_r54_noop_modulated_gate_head3_loss(
        r101_turn, r54_turn, r101_turn, raw_s_hi, eff_g_hi,
        torch.tensor([[0]]), torch.tensor([[0]]),
        torch.ones(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1, 1), torch.ones(9), torch.tensor([True]), torch.tensor([False]), [[4.0, 4.0], [4.0, 4.0]],
    )
    assert float(parts_turn['g_straight_shrink']) == 0.0

    # 3) Full forward + combined nonbraking CE + stop-free moving KL + gate loss leaves frozen tensors untouched
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    eff_g = v20.corridor_yaw_gate.compute_deadlock_r54_noop_modulated_gate(raw_s, labels_cr[..., 0], o12_cr.logits[3])
    exp_h3 = o12_cr.logits[3] + (eff_g * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(out20.logits[3], exp_h3, atol=1e-5)

    lf, _ = head0_clean_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_moving_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = deadlock_r54_noop_modulated_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, eff_g, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        deadlock_r54_noop_modulated=True,
        old_nonterminal_moving_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=DEADLOCK_NOOP_MODULATED_CLEAN_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v10.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v11_hemisphere_stat_bounded_cruise_gate_and_clean_moving_kl_head0_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    v20, info = initialize_v20_v11_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION
    assert v20.corridor_yaw_gate.hemisphere_stat_release is True
    assert v20.corridor_yaw_gate.deadlock_r54_noop_modulated is False
    assert v20.corridor_yaw_gate.cruise_floor == BOUNDED_CRUISE_GATE_FLOOR == 0.45

    # 1) 5-regime gate check across backward, deadlock, forward-hemisphere obstacle turn, rear-hemisphere reorient, and cruise:
    #    row 0: backward (c0=2, cos=-0.95) -> exact 1.0
    #    row 1: stationary deadlock (c0=0, R54 argmax==4, cos=-0.64 like 040!) -> exact 1.0
    #    row 2: forward/side stationary obstacle turn (c0=0, R54=8, cos=+0.21 like 011 f88!) -> >0.9999 (~1.0)
    #    row 3: rear-hemisphere open-space reorientation (c0=0, R54=8, cos=-0.92 like 034 f41 & 038!) -> ~s0 (0.1192)
    #    row 4: forward cruise (c0=1, R54=8, any cos=-0.80) -> invariant 0.45 + 0.55*s0 (0.5156)
    hf3 = torch.randn(5, 280)
    prev_a = torch.zeros(5, 8, dtype=torch.long)
    gl_5 = torch.zeros(5, 16)
    gl_5[:, 2] = 8.0 / 25.0
    gl_5[:, 4] = torch.tensor([-0.95, -0.64, 0.21, -0.92, -0.80])
    fc_5 = torch.tensor([2, 0, 0, 0, 1])
    base3_5 = torch.zeros(5, 9)
    base3_5[0, 8] = 8.0
    base3_5[1, 4] = 0.20
    base3_5[2, 8] = 8.0
    base3_5[3, 8] = 8.0
    base3_5[4, 8] = 8.0
    with torch.no_grad():
        g_5 = v20.corridor_yaw_gate(hf3, prev_a, gl_5, forward_choice=fc_5, base3_logits=base3_5)
    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    assert float(g_5[0, 0]) == 1.0
    assert float(g_5[1, 0]) == 1.0
    assert float(g_5[2, 0]) > 0.999
    assert float(g_5[3, 0]) == pytest.approx(s0, abs=1e-4)
    assert float(g_5[4, 0]) == pytest.approx(BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0, abs=1e-5)

    # Verify cruise gate (c0 == 1) is 100% invariant to Euclidean bearing goals[..., 0:5]
    gl_cr_a = gl_5[4:5].clone(); gl_cr_a[:, :5] = torch.tensor([[0.6, 0.3, 8.0/25.0, 0.7, 0.7]])
    gl_cr_b = gl_5[4:5].clone(); gl_cr_b[:, :5] = torch.tensor([[-0.6, -0.3, 8.0/25.0, -0.7, -0.7]])
    with torch.no_grad():
        assert torch.equal(
            v20.corridor_yaw_gate(hf3[4:5], prev_a[4:5], gl_cr_a, forward_choice=fc_5[4:5], base3_logits=base3_5[4:5]),
            v20.corridor_yaw_gate(hf3[4:5], prev_a[4:5], gl_cr_b, forward_choice=fc_5[4:5], base3_logits=base3_5[4:5]),
        )

    # 2) Full forward + combined loss + optimizer update leaves all frozen v16/v12 tensors untouched
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    eff_g = v20.corridor_yaw_gate.compute_hemisphere_stat_bounded_cruise_gate(raw_s, far_goals, labels_cr[..., 0], o12_cr.logits[3])
    exp_h3 = o12_cr.logits[3] + (eff_g * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(out20.logits[3], exp_h3, atol=1e-5)

    lf, _ = head0_clean_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_moving_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = hemisphere_stat_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, eff_g, far_goals, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        hemisphere_stat_release=True,
        old_nonterminal_moving_head0_kl=True,
        nonbraking_near_goal_old_h0_mask=True,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=HEMISPHERE_STAT_BOUNDED_CRUISE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v11.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v12_inband_aligned_head0_and_cruise_only_dual_deadlock_hemisphere_gate_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v12_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION
    assert v20.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere is True
    assert info['forward_parameters'] == FWD_PARAMS_EXPECTED == 9091
    assert info['yaw_parameters'] == CORRIDOR_GATE_PARAMS_EXPECTED == 9441

    # 1) Verify all 6 stationary/backward/cruise branches of dual-deadlock hemisphere gate:
    # row 0: backward (c0==2) -> g == 1.0
    # row 1: R54 deadlock (c0==0 & argmax(base3)==4) -> g == 1.0 even on rear hemisphere
    # row 2: persistent R101 deadlock (c0==0 & prev==[0,..,4] & argmax(R101)==4 & argmax(R54)!=4) -> g == 0.0 (R54 active turn, e.g. R112-055)
    # row 3: first coasting frame R101 yaw==4 (c0==0 & prev[0]==1 & argmax(R101)==4 & argmax(R54)!=4, cos=+0.9) -> g > 0.99 (preserves R119 002 step 52)
    # row 4: rear-hemisphere OOD active turn (c0==0 & both!=4 & cos=-0.95) -> g < 0.01 (R54 smooth turn, e.g. 034 f41 & 038 f0..8)
    # row 5: forward cruise (c0==1) -> g == 0.45 + 0.55 * s0, 100% bearing-invariant
    hf3 = torch.randn(6, 280)
    prev_6 = torch.zeros(6, 8, dtype=torch.long)
    prev_6[:, 3] = 4
    prev_6[3, 0] = 1  # row 3 was walking forward on previous step!
    gl_6 = torch.zeros(6, 16)
    gl_6[:, 2] = 6.0 / 25.0
    gl_6[0, 4] = -0.80
    gl_6[1, 4] = -0.80
    gl_6[2, 4] = 0.85
    gl_6[3, 4] = 0.90
    gl_6[4, 4] = -0.95
    gl_6[5, 4] = -0.90
    fc_6 = torch.tensor([2, 0, 0, 0, 0, 1], dtype=torch.long)
    base3_6 = torch.zeros(6, 9)
    delta3_6 = torch.zeros(6, 9)
    base3_6[0, 8] = 3.0; delta3_6[0, 0] = 5.0
    base3_6[1, 4] = 4.0; delta3_6[1, 0] = 6.0  # R54 deadlock -> R101 turns left
    base3_6[2, 0] = 3.0; delta3_6[2, 4] = 5.0  # R54 turns left, persistent R101 deadlocks at 4 -> g == 0.0!
    base3_6[3, 8] = 3.0; delta3_6[3, 4] = 5.0  # R54 turns right, 1st coasting frame R101==4 -> g > 0.99!
    base3_6[4, 8] = 3.0; delta3_6[4, 0] = 6.0  # rear OOD -> g < 0.01
    base3_6[5, 4] = 3.0; delta3_6[5, 7] = 2.0  # cruise

    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    with torch.no_grad():
        g_6 = v20.corridor_yaw_gate(hf3, prev_6, gl_6, forward_choice=fc_6, base3_logits=base3_6, delta93_logits=delta3_6)
    assert float(g_6[0, 0]) == 1.0
    assert float(g_6[1, 0]) == 1.0
    assert float(g_6[2, 0]) == 0.0
    assert float(g_6[3, 0]) > 0.999
    assert float(g_6[4, 0]) < 0.001
    assert float(g_6[5, 0]) == pytest.approx(BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0, abs=1e-5)

    # 2) Verify in-band aligned nonbraking Head-0 loss masks aligned <=2.5m stops while keeping unaligned corner turns
    lg0_test = torch.zeros(1, 3, 3, requires_grad=True)
    act_test = torch.zeros(1, 3, 8, dtype=torch.long)
    # frame 0: d=1.20m, cos=+0.95 (aligned braking stop act0=0, act1=0) -> MUST be masked out!
    # frame 1: d=1.40m, cos=-0.40 (unaligned stationary turn act0=0, act1=0, act3=0) -> MUST be kept!
    # frame 2: d=0.58m, cos=+0.99 (active forward approach act0=1) -> MUST be kept with 3.5x scale!
    act_test[0, 1, 3] = 0
    act_test[0, 2, 0] = 1
    g_test = torch.zeros(1, 3, 16)
    g_test[0, :, 2] = torch.tensor([1.20, 1.40, 0.58]) / 25.0
    g_test[0, :, 4] = torch.tensor([0.95, -0.40, 0.99])
    sup_t = torch.ones(1, 3, dtype=torch.bool)
    w_t = torch.ones(1, 3)
    old_t = torch.ones(1, dtype=torch.bool)
    loss_h0, parts_h0 = head0_inband_aligned_nonbraking_supervised_loss(
        lg0_test, act_test, g_test, sup_t, sup_t, w_t, old_t, [[2.0, 2.0], [2.0, 2.0]], inband_ce_scale=3.5
    )
    expected_ce = 3.5 * (2.0 * float(torch.log(torch.tensor(3.0))) / 2.0 / 4.0) * 0.5
    assert float(loss_h0.detach()) == pytest.approx(expected_ce, rel=1e-5)

    # 3) Full forward + optimizer update + checkpoint save/load roundtrip preserves all frozen v16/v12 tensors
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)
    eff_g = v20.corridor_yaw_gate.compute_cruise_only_dual_deadlock_hemisphere_gate(
        raw_s, far_args[3], far_goals, labels_cr[..., 0], o12_cr.logits[3], o16_cr.logits[3] - o12_cr.logits[3]
    )
    exp_h3 = o12_cr.logits[3] + (eff_g * public_corridor_yaw_envelope(far_goals)) * (o16_cr.logits[3] - o12_cr.logits[3])
    assert torch.allclose(out20.logits[3], exp_h3, atol=1e-5)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_aligned_moving_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        cruise_only_dual_deadlock_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_aligned_moving_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=INBAND_FWD_CRUISE_DUAL_DEADLOCK_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v12.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v13_soft_decel_free_inband_head0_and_cruise_dual_deadlock_gate_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v13_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION
    assert v20.corridor_yaw_gate.cruise_only_dual_deadlock_hemisphere is True

    # 1) Verify old_nonterminal_soft_decel_free_head0_kl excludes soft-deceleration frames inside (<=1.35m & cos>=0.70)
    # EVEN when teacher argmax == 1, while still anchoring far-field (d=4.0m) and unaligned turns (d=1.0m, cos=-0.50)!
    student0 = torch.tensor([[[0.0, 4.0, -4.0], [0.0, 2.0, -3.0], [1.0, 0.0, -3.0]]], requires_grad=True)
    teacher0 = torch.tensor([[[0.9, 1.0, -4.0], [0.0, 3.0, -3.0], [2.0, 0.0, -3.0]]])  # frame 0 has argmax==1 with soft P(stop)~0.47!
    g_kl = torch.zeros(1, 3, 16)
    g_kl[0, :, 2] = torch.tensor([0.58, 4.00, 1.50]) / 25.0
    g_kl[0, :, 4] = torch.tensor([0.99, 0.99, -0.50])
    sup_kl = torch.ones(1, 3, dtype=torch.bool)
    old_kl = torch.ones(1, dtype=torch.bool)
    kl_val = old_nonterminal_soft_decel_free_head0_kl(student0, teacher0, g_kl, sup_kl, sup_kl, old_kl)
    # Frame 0 MUST be excluded from KL; frames 1 and 2 MUST be anchored!
    kl_val.backward()
    assert float(student0.grad[0, 0].abs().max()) == 0.0
    assert float(student0.grad[0, 1].abs().max()) > 0.0
    assert float(student0.grad[0, 2].abs().max()) > 0.0

    # 2) Full forward + optimizer update + checkpoint save/load roundtrip preserves all frozen v16/v12 tensors
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(torch.randn(b_sz, t_sz, 280), far_args[3], far_goals)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_soft_decel_free_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        cruise_only_dual_deadlock_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=SOFT_DECEL_FREE_FWD_DUAL_DEADLOCK_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v13.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v14_inv_noop_cruise_and_stationary_antiphase_gate_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v14_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION
    assert v20.corridor_yaw_gate.inv_noop_cruise_antiphase_hemisphere is True

    # 1) Verify all 8 gate regimes:
    # row 0: backward (c0==2) -> g == 1.0
    # row 1: R54 stationary deadlock (c0==0 & argmax(base3)==4) -> g == 1.0 even on rear hemisphere
    # row 2: immediate stationary R101 deadlock (c0==0 & prev==[0,..,1] & p101==4 & p54!=4, e.g. train-055 f39) -> g == 0.0
    # row 3: first coasting frame R101==4 (c0==0 & prev[0]==1 & p101==4 & p54!=4, e.g. 002 f52) -> g > 0.999
    # row 4: stationary antiphase reversal (c0==0 & prev==[0,..,0] & p54==0 & p101==8, e.g. train-055 f46/f58) -> g == 0.0
    # row 5: stationary obstacle-escape switch where R54 agrees with R101 against prev3 (prev==[0,..,8], p54==1, p101==0, e.g. 019 f57) -> g > 0.999
    # row 6: active-turn cruise (c0==1 & p54==8 strong -> p54_noop ~ 0, e.g. 005 f4 & 040 f15) -> g ~ 0.45 + 0.55*s0
    # row 7: straight-corridor cruise (c0==1 & p54==4 strong -> p54_noop ~ 1) -> g ~ s0 (~0.1192, suppressing straight hunting)
    hf3 = torch.randn(8, 280)
    prev_8 = torch.zeros(8, 8, dtype=torch.long)
    prev_8[:, 3] = 4
    prev_8[2, 3] = 1   # prev3 != 4 stationary turn before R101 deadlock!
    prev_8[3, 0] = 1   # prev0 == 1 coasting
    prev_8[4, 3] = 0   # prev3 < 4 stationary left turn
    prev_8[5, 3] = 8   # prev3 > 4 stationary right turn
    gl_8 = torch.zeros(8, 16)
    gl_8[:, 2] = 8.0 / 25.0
    gl_8[:, 4] = torch.tensor([-0.80, -0.80, 0.47, 0.90, 0.87, 0.92, -0.50, 0.99])
    fc_8 = torch.tensor([2, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long)
    base3_8 = torch.zeros(8, 9)
    delta3_8 = torch.zeros(8, 9)
    base3_8[0, 8] = 3.0; delta3_8[0, 0] = 5.0
    base3_8[1, 4] = 4.0; delta3_8[1, 0] = 6.0
    base3_8[2, 0] = 3.0; delta3_8[2, 4] = 5.0
    base3_8[3, 8] = 3.0; delta3_8[3, 4] = 5.0
    base3_8[4, 0] = 3.0; delta3_8[4, 8] = 6.0   # p54=0 (<4), p101=8 (>4), prev3=0 (<4) -> antiphase g==0.0!
    base3_8[5, 1] = 3.0; delta3_8[5, 0] = 6.0   # p54=1 (<4), p101=0 (<4), prev3=8 (>4) -> NOT antiphase, g > 0.999!
    base3_8[6, 8] = 12.0; delta3_8[6, 1] = 2.0  # p54_noop ~ 0 -> floor ~ 0.45
    base3_8[7, 4] = 12.0; delta3_8[7, 7] = 2.0  # p54_noop ~ 1 -> floor ~ 0.0 -> g ~ s0

    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    with torch.no_grad():
        g_8 = v20.corridor_yaw_gate(hf3, prev_8, gl_8, forward_choice=fc_8, base3_logits=base3_8, delta93_logits=delta3_8)
    assert float(g_8[0, 0]) == 1.0
    assert float(g_8[1, 0]) == 1.0
    assert float(g_8[2, 0]) == 0.0
    assert float(g_8[3, 0]) > 0.999
    assert float(g_8[4, 0]) == 0.0
    assert float(g_8[5, 0]) > 0.999
    assert float(g_8[6, 0]) == pytest.approx(BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0, abs=1e-4)
    assert float(g_8[7, 0]) == pytest.approx(s0, abs=1e-4)

    # 2) Full forward + optimizer update + checkpoint save/load roundtrip preserves all frozen v16/v12 tensors
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(far_args[0].new_zeros(b_sz, t_sz, 280), far_args[3], far_goals)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_soft_decel_free_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        inv_noop_cruise_antiphase_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=INV_NOOP_CRUISE_ANTIPHASE_GATE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v14.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v15_bounded_cruise_and_stationary_antiphase_gate_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v15_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION
    assert v20.corridor_yaw_gate.bounded_cruise_antiphase_hemisphere is True

    # Verify all 8 gate regimes:
    # rows 0..5: identical stationary/backward protection to v14 (antiphase & R101-deadlock -> 0.0, coasting 002 f52 -> ~1.0, 019 f57 -> ~1.0)
    # rows 6..7: BOTH active-turn cruise AND R54-straight cruise (002 f54, 013 f47, 014 f35) preserve unscaled 0.45 + 0.55*s0 floor!
    hf3 = torch.randn(8, 280)
    prev_8 = torch.zeros(8, 8, dtype=torch.long)
    prev_8[:, 3] = 4
    prev_8[2, 3] = 1
    prev_8[3, 0] = 1
    prev_8[4, 3] = 0
    prev_8[5, 3] = 8
    gl_8 = torch.zeros(8, 16)
    gl_8[:, 2] = 8.0 / 25.0
    gl_8[:, 4] = torch.tensor([-0.80, -0.80, 0.47, 0.90, 0.87, 0.92, -0.50, 0.99])
    fc_8 = torch.tensor([2, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long)
    base3_8 = torch.zeros(8, 9)
    delta3_8 = torch.zeros(8, 9)
    base3_8[0, 8] = 3.0; delta3_8[0, 0] = 5.0
    base3_8[1, 4] = 4.0; delta3_8[1, 0] = 6.0
    base3_8[2, 0] = 3.0; delta3_8[2, 4] = 5.0
    base3_8[3, 8] = 3.0; delta3_8[3, 4] = 5.0
    base3_8[4, 0] = 3.0; delta3_8[4, 8] = 6.0
    base3_8[5, 1] = 3.0; delta3_8[5, 0] = 6.0
    base3_8[6, 8] = 12.0; delta3_8[6, 1] = 2.0
    base3_8[7, 4] = 12.0; delta3_8[7, 1] = 4.0

    s0 = float(torch.sigmoid(torch.tensor(BOUNDED_CRUISE_GATE_INIT_BIAS)))
    exp_cruise = BOUNDED_CRUISE_GATE_FLOOR + (1.0 - BOUNDED_CRUISE_GATE_FLOOR) * s0
    with torch.no_grad():
        g_8 = v20.corridor_yaw_gate(hf3, prev_8, gl_8, forward_choice=fc_8, base3_logits=base3_8, delta93_logits=delta3_8)
    assert float(g_8[0, 0]) == 1.0
    assert float(g_8[1, 0]) == 1.0
    assert float(g_8[2, 0]) == 0.0
    assert float(g_8[3, 0]) > 0.999
    assert float(g_8[4, 0]) == 0.0
    assert float(g_8[5, 0]) > 0.999
    assert float(g_8[6, 0]) == pytest.approx(exp_cruise, abs=1e-4)
    assert float(g_8[7, 0]) == pytest.approx(exp_cruise, abs=1e-4)

    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(far_args[0].new_zeros(b_sz, t_sz, 280), far_args[3], far_goals)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_soft_decel_free_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        bounded_cruise_antiphase_hemisphere=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=BOUNDED_CRUISE_ANTIPHASE_GATE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v15.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())



def test_v20_v16_stat_turn_protected_head0_and_bounded_cruise_antiphase_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v16_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION
    assert v20.stat_turn_aligned_head0_gate is True
    assert v20.corridor_yaw_gate.bounded_cruise_antiphase_hemisphere is True

    # 1) Verify compute_unaligned_same_side_stat_turn_head0_mask directly across 5 distinct regimes:
    # row 0: prev0==0, base0_r54->0, y54=8, y101=8 (same side), d=3.5m, cos=0.80 -> True (protected stationary turn!)
    # row 1: prev0==0, base0_r54->0, y54=8, y101=8 (same side), d=0.70m, cos=0.99 -> False (near-aligned restart allowed!)
    # row 2: prev0==1 (already walking), base0_r54->0, y54=8, y101=8, d=9.8m, cos=-0.20 -> False (011/013 f78..83 untouched!)
    # row 3: prev0==0, base0_r54->0, y54=8 (>4), y101=0 (<4, opposite obstacle-bypass side!), d=9.7m, cos=-0.03 -> False (011/013 f77 untouched!)
    # row 4: prev0==0, base0_r54->0, y54=4 (R54 stationary deadlock!), y101=8, d=5.0m, cos=0.50 -> False (deadlock wake-up allowed!)
    with torch.no_grad():
        v20.heads[3].weight.zero_(); v20.heads[3].bias.zero_()
        v20.state_action_residual.heads[3][-1].weight.zero_()
        v20.state_action_residual.heads[3][-1].bias.zero_()
        # First test rows 0, 1, 2 where y54 == 8 and y101 == 8
        v20.heads[3].bias[8] = 5.0
        z5 = torch.zeros(5, 256)
        prev5 = torch.zeros(5, 8, dtype=torch.long)
        prev5[2, 0] = 1  # walking
        gl5 = torch.zeros(5, 16)
        gl5[:, 2] = torch.tensor([3.50, 0.70, 9.80, 9.70, 5.00]) / 25.0
        gl5[:, 4] = torch.tensor([0.80, 0.99, -0.20, -0.03, 0.50])
        b0_5 = torch.tensor([[5.0, 0.0, -3.0]] * 5)
        m_a = compute_unaligned_same_side_stat_turn_head0_mask(v20, z5[:3], prev5[:3], gl5[:3], b0_5[:3])
        assert m_a.tolist() == [True, False, False]

        # Test row 3: y54=8 (>4) vs y101=0 (<4) opposite turn side -> False
        v20.state_action_residual.heads[3][-1].bias[0] = 10.0
        m_opp = compute_unaligned_same_side_stat_turn_head0_mask(v20, z5[3:4], prev5[3:4], gl5[3:4], b0_5[3:4])
        assert m_opp.tolist() == [False]

        # Test row 4: y54=4 (R54 deadlock) -> False
        v20.heads[3].bias.zero_(); v20.heads[3].bias[4] = 6.0
        v20.state_action_residual.heads[3][-1].bias.zero_(); v20.state_action_residual.heads[3][-1].bias[8] = 10.0
        m_dl = compute_unaligned_same_side_stat_turn_head0_mask(v20, z5[4:5], prev5[4:5], gl5[4:5], b0_5[4:5])
        assert m_dl.tolist() == [False]

    # Re-init fresh unmodified v20 from v16 for frozen-parameter integrity & save/load roundtrip check!
    v20, info = initialize_v20_v16_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s = v20.corridor_yaw_gate.raw_sigmoid(far_args[0].new_zeros(b_sz, t_sz, 280), far_args[3], far_goals)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_soft_decel_free_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        bounded_cruise_antiphase_hemisphere=True,
        stat_turn_aligned_head0_gate=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=STAT_TURN_HEAD0_BOUNDED_CRUISE_ANTIPHASE_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v16.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())


def test_v20_v17_straight_cruise_and_antiphase_floor_release_roundtrip(monkeypatch, tmp_path):
    v12, s12, v16, saved16, s16, initial, args = _make_v12_and_v16(monkeypatch, tmp_path)
    assert V20_VERSION == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    v20, info = initialize_v20_v17_from_v16(v16, saved16, s16, root_v12_model=v12, root_v12_sha=s12)
    assert v20.schema == 'navigation-direct-goal-v20'
    assert v20.architecture['navigation_goal_forward_yaw_residual'] == STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION
    assert v20.stat_turn_aligned_head0_gate is True
    assert v20.corridor_yaw_gate.straight_cruise_antiphase_hemisphere is True

    gate = v20.corridor_yaw_gate
    raw_s = torch.full((6, 1), 0.10)
    prev6 = torch.zeros(6, 8, dtype=torch.long)
    gl6 = torch.zeros(6, 16)
    gl6[:, 2] = 6.0 / 25.0
    gl6[:, 4] = 0.85
    c0_6 = torch.ones(6, dtype=torch.long)
    b3_6 = torch.zeros(6, 9)
    d3_6 = torch.zeros(6, 9)

    # row 0: steady straight cruise prev==[1,..,4] & p54==4 & p101==2 -> floor suppressed to 0.0 (g == s == 0.10)!
    prev6[0, 0], prev6[0, 3] = 1, 4
    b3_6[0, 4] = 5.0
    d3_6[0, 2] = 7.0
    # row 1: active multi-frame turn continuation prev==[1,..,1] & p54==4 & p101==0 (013 f047!) -> floor=0.45 (g == 0.45+0.55*0.10 = 0.505)!
    prev6[1, 0], prev6[1, 3] = 1, 1
    b3_6[1, 4] = 5.0
    d3_6[1, 0] = 7.0
    # row 2: step-out from stationary turn prev==[0,..,8] & p54==4 & p101==1 (002 f054!) -> floor=0.45 (g == 0.505)!
    prev6[2, 0], prev6[2, 3] = 0, 8
    b3_6[2, 4] = 5.0
    d3_6[2, 1] = 7.0
    # row 3: near-goal aligned straight-in d=1.2m<=2.0m & cos=0.98>=0.94 & p54==4 (even if prev_yaw==2) -> floor suppressed (g == 0.10)!
    prev6[3, 0], prev6[3, 3] = 1, 2
    gl6[3, 2], gl6[3, 4] = 1.2 / 25.0, 0.98
    b3_6[3, 4] = 5.0
    d3_6[3, 2] = 7.0
    # row 4: cruise antiphase reversal prev==[1,..,1] (<4) & p54==1 (<=4) & p101==7 (>4) (019 f054!) -> floor suppressed (g == 0.10)!
    prev6[4, 0], prev6[4, 3] = 1, 1
    b3_6[4, 1] = 5.0
    d3_6[4, 7] = 8.0
    # row 5: R54-initiated turn from straight cruise prev==[1,..,4] & p54==7 (!=4) & p101==7 (014 f034!) -> floor=0.45 (g == 0.505)!
    prev6[5, 0], prev6[5, 3] = 1, 4
    b3_6[5, 7] = 5.0
    d3_6[5, 7] = 3.0

    g_out = gate.compute_straight_cruise_antiphase_hemisphere_gate(raw_s, prev6, gl6, c0_6, b3_6, d3_6)
    assert torch.allclose(g_out.squeeze(-1), torch.tensor([0.10, 0.505, 0.505, 0.10, 0.10, 0.505]), atol=1e-5)

    # Full forward/backward & checkpoint roundtrip check
    far_args = list(args)
    far_goals = args[2].clone()
    far_goals[..., 2] = 6.0 / 25.0
    far_args[2] = far_goals
    labels_cr = torch.tensor([1, 0, 1, 0, 4, 0, 0, 0]).expand(*args[0].shape[:2], 8)
    before_digest = frozen_digest(v20)
    before_v16 = {k: v.clone() for k, v in v16.state_dict().items()}
    v12.train(); v16.train(); v20.train()
    with torch.no_grad():
        o12_cr = v12(*far_args, encoded=True, labels=labels_cr, travel_training=True)
        o16_cr = v16(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    out20 = v20(*far_args, encoded=True, labels=labels_cr, travel_training=True)
    b_sz, t_sz = args[0].shape[:2]
    sup_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    val_b = torch.ones((b_sz, t_sz), dtype=torch.bool)
    w_b = torch.ones((b_sz, t_sz)) * 8.0
    yaw_w = torch.ones(9) * 5.0; yaw_w[4] = 1.0
    old_b = torch.ones(b_sz, dtype=torch.bool)
    steer_c = torch.zeros(b_sz, dtype=torch.bool)
    raw_s_b = v20.corridor_yaw_gate.raw_sigmoid(far_args[0].new_zeros(b_sz, t_sz, 280), far_args[3], far_goals)

    lf, _ = head0_inband_aligned_nonbraking_supervised_loss(
        out20.logits[0], labels_cr, far_goals, sup_b, val_b, w_b, old_b, [[4.0, 4.0], [4.0, 4.0]]
    )
    lkl0 = old_nonterminal_soft_decel_free_head0_kl(out20.logits[0], o16_cr.logits[0], far_goals, sup_b, val_b, old_b)
    ly, _ = noncruise_bounded_cruise_gate_head3_loss(
        out20.logits[3], o12_cr.logits[3], o16_cr.logits[3], raw_s_b, labels_cr[..., 0], labels_cr[..., 3],
        sup_b, val_b, w_b, yaw_w, old_b, steer_c, [[4.0, 4.0], [4.0, 4.0]],
        eff_gate_values=raw_s_b,
    )
    (lf + lkl0 + ly).backward()
    torch.optim.AdamW(list(v20.forward_goal_residual.parameters()), lr=5e-2).step()
    torch.optim.AdamW(list(v20.corridor_yaw_gate.parameters()), lr=5e-2).step()
    assert frozen_digest(v20) == before_digest
    for k, expected in before_v16.items():
        assert torch.equal(v20.state_dict()[k], expected)

    sub = dict(
        version=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
        parent_v16_sha256=s16,
        root_v12_sha256=s12,
        frozen_sha256=before_digest,
        forward_parameters=FWD_PARAMS_EXPECTED,
        yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
        total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
        parking_boundary_metres=info['parking_boundary_metres'],
        nonterminal_arrival_masking=True,
        decoupled_dual_optimizers=True,
        convex_corridor_gate_head3=True,
        straight_cruise_antiphase_hemisphere=True,
        stat_turn_aligned_head0_gate=True,
        inband_aligned_nonbraking_head0=True,
        old_nonterminal_soft_decel_free_head0_kl=True,
        inband_ce_scale=3.5,
        cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
        r54_correct_only_yaw_kl=True,
        all_v16_parameters_frozen=True,
        clean_near_goal_forward_corr_mask=True,
        corridor_safe_yaw=True,
        near_goal_yaw_cutoff_envelope=True,
        gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
        forward_updates=256,
        stage_updates=256,
        passes=2,
        raw_expert_presentations=64440,
        nonterminal_expert_presentations=43744,
        terminal_presentations_excluded=20696,
        runtime_blending=False,
        rule_override=False,
    )
    receipt = dict(
        mode='nonterminal-expert',
        version=OUTPUT_VERSION,
        supervised_recipe=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
        updates=256,
        raw_expert_presentations=64440,
        frozen_parameters_unchanged=True,
        frozen_sha256=before_digest,
        parking_parent_verified=True,
        all_parent_tensors_unchanged=True,
        state_action_residual=STATE_RESIDUAL,
        backward_initialization=copy.deepcopy(initial['backward_initialization']),
        backward_residual=BACKWARD,
        parent_sha256=s12,
        source_sha256='f' * 64,
        goal_forward_yaw_training=sub,
    )
    validate_goal_forward_yaw_receipt(v20, receipt, sub)
    p20 = tmp_path / 'ckpt-v20-v17.pt'
    torch.save(
        dict(
            schema=v20.schema,
            architecture=v20.architecture,
            model={k: v.cpu() for k, v in v20.state_dict().items()},
            seed=23,
            updates=256,
            forward_updates=256,
            parent_sha256=s12,
            parent_v16_sha256=s16,
            input_channels=v20.input_channels,
            observation=OBS,
            hud=HUD,
            travel_training=receipt,
        ),
        p20,
    )
    loaded20 = load_direct_policy(p20, sha256(p20), 'cpu')
    assert loaded20.schema == 'navigation-direct-goal-v20'
    assert all(torch.equal(v, loaded20.state_dict()[k]) for k, v in v20.state_dict().items())
