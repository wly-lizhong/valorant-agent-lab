"""Train v20-v17 decoupled 256u stationary-turn-protected Head-0 and 256u straight-cruise/near-aligned/antiphase CorridorResidualGate Head-3."""
import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path

FORWARD_ONLY_CORRECTION_PREFIXES = (
    'correction-r96-',
    'correction-r104-',
    'correction-r112-',
)


def main():
    p = argparse.ArgumentParser()
    for n in ('root', 'manifest', 'root-v12', 'parent-v16', 'feature-cache', 'cache-source', 'admission', 'weight-recipe', 'sequence-plan', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('manifest-sha', 'root-v12-sha', 'parent-v16-sha', 'source-sha', 'admission-sha', 'weight-recipe-sha', 'sequence-plan-sha'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--stage-updates', type=int, default=128)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--forward-updates', type=int, default=256)
    p.add_argument('--max-presentations', type=int, default=65536)
    p.add_argument('--fit-seconds', type=int, default=420)
    p.add_argument('--forward-lr', type=float, default=1e-3)
    p.add_argument('--inband-ce-scale', type=float, default=3.5)
    p.add_argument('--yaw-lr', type=float, default=2e-3)
    p.add_argument('--yaw-weight-decay', type=float, default=0.02)
    p.add_argument('--old-valid-head0-kl-weight', type=float, default=1.0)
    p.add_argument('--r54-correct-yaw-kl-weight', type=float, default=1.0)
    p.add_argument('--gate-open-weight', type=float, default=0.40)
    p.add_argument('--gate-close-weight', type=float, default=0.35)
    p.add_argument('--gate-straight-shrink-weight', type=float, default=0.08)
    p.add_argument('--old-backward-kl-weight', type=float, default=0.5)
    a = p.parse_args()

    if a.output.exists():
        raise ValueError('Isolated fresh output required')
    total_planned_updates = a.stage_updates * a.passes
    if not (
        1 <= a.passes <= 2 and
        1 <= a.stage_updates <= 256 and
        1 <= total_planned_updates <= 384 and
        1 <= a.forward_updates <= total_planned_updates and
        1 <= a.max_presentations <= 65536 and
        1 <= a.fit_seconds <= 600 and
        0 < a.forward_lr <= 3e-3 and
        1.0 <= a.inband_ce_scale <= 6.0 and
        0 < a.yaw_lr <= 3e-3 and
        0 <= a.yaw_weight_decay <= 0.1
    ):
        raise ValueError('Bounded v20-v13 forward-yaw residual parameters required')

    import numpy as np
    import torch
    from torch.nn import functional as F
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    from valorant_lab.navigation.data import NavigationDataset, cap_expert_mask, family_weights, file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.forward_goal_residual import nonterminal_arrival_supervision_mask
    from valorant_lab.navigation.goal_forward_yaw_residual import (
        BOUNDED_CRUISE_GATE_FLOOR,
        BOUNDED_CRUISE_GATE_INIT_BIAS,
        CORRIDOR_GATE_PARAMS_EXPECTED,
        FWD_PARAMS_EXPECTED,
        STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
        compute_unaligned_same_side_stat_turn_head0_mask,
        head0_inband_aligned_nonbraking_supervised_loss,
        initialize_v20_v17_from_v16,
        noncruise_bounded_cruise_gate_head3_loss,
        old_nonterminal_soft_decel_free_head0_kl,
        public_corridor_yaw_envelope,
        single_head_backward_kl,
        validate_goal_forward_yaw_receipt,
    )
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.state_action_residual import VERSION as STATE_RESIDUAL_VERSION
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.training import atomic_json, batch_arrays, move, reuse_features, warm_memory
    from valorant_lab.navigation.transition_plan import load_plan
    from valorant_lab.navigation.travel import frozen_digest
    from valorant_lab.sequence.contract import ACTION_SIZES

    if (file_sha(a.manifest) != a.manifest_sha or
            file_sha(a.root_v12) != a.root_v12_sha or
            file_sha(a.parent_v16) != a.parent_v16_sha or
            file_sha(a.weight_recipe) != a.weight_recipe_sha):
        raise ValueError('Frozen input SHA mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('Cloud CUDA required')

    torch.set_num_threads(4)
    torch.manual_seed(627321)
    torch.cuda.manual_seed_all(627321)
    start = time.monotonic()
    a.output.mkdir(parents=True, exist_ok=False)
    save = lambda n, v: atomic_json(a.output / n, v)
    updates = fwd_updates = presented = nonterminal_presented = terminal_masked_out = 0
    stages = {k: 0.0 for k in ('data', 'transfer', 'warmup', 'optimization', 'checkpoint')}

    try:
        data = NavigationDataset(a.manifest, split='train', cache_mib=0)
        if any(e['split'] != 'train' for e in data.manifest['episodes']):
            raise ValueError('Exact approved train set required')
        new_ids, admission = verify_correction_admission(data, a.admission, a.admission_sha)

        v12_model = load_direct_policy(a.root_v12, a.root_v12_sha, 'cpu')
        v16_model = load_direct_policy(a.parent_v16, a.parent_v16_sha, 'cpu')
        v16_saved = torch.load(a.parent_v16, map_location='cpu', weights_only=True)

        model, transfer = initialize_v20_v17_from_v16(
            v16_model, v16_saved, a.parent_v16_sha,
            root_v12_model=v12_model, root_v12_sha=a.root_v12_sha,
        )
        ref_v12_cuda = copy.deepcopy(v12_model).to('cuda').requires_grad_(False)
        ref_v16_cuda = copy.deepcopy(v16_model).to('cuda').requires_grad_(False)
        model.to('cuda')

        initial_frozen = frozen_digest(model)
        frozen_expected_tensors = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not k.startswith(('forward_goal_residual.', 'corridor_yaw_gate.'))
        }
        del v12_model, v16_model

        features = reuse_features(model, data, a.feature_cache, a.cache_source, a.root)
        view = ValidatedBatchView(data, cache_mib=4096)
        weights = family_weights(data)
        prior_recipe = json.loads(a.weight_recipe.read_text())
        yaw = np.asarray(prior_recipe['yaw_weights'], np.float32)
        yaw_tensor = torch.from_numpy(yaw).to('cuda')

        masses = {}
        for i, e in enumerate(data.episodes):
            d = view.episode(i)
            mask = d['valid'] & d['expert']
            mass = mask * weights[e['family']] * event_multipliers(d['actions'], d['previous_actions'], d['expert'], d['valid'], 8)
            masses[i] = (mass, mass * yaw[d['actions'][:, 3]])

        plan_single, normalizers, plan_receipt = load_plan(
            a.sequence_plan, a.sequence_plan_sha, data, new_ids, masses, a.stage_updates
        )
        plan = list(plan_single) * a.passes
        plan_sha = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
        save('batch-plan.json', plan)

        cfg = dict(
            recipe=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
            seed=627321,
            stage_updates=a.stage_updates,
            passes=a.passes,
            forward_updates=a.forward_updates,
            max_updates=total_planned_updates,
            max_seconds=a.fit_seconds,
            max_presentations=a.max_presentations,
            forward_lr=a.forward_lr,
            inband_ce_scale=a.inband_ce_scale,
            yaw_lr=a.yaw_lr,
            forward_weight_decay=0.01,
            yaw_weight_decay=a.yaw_weight_decay,
            clip_grad_norm=1.0,
            event_weight=8,
            old_h0_ce_mixture=0.5,
            corr_h0_ce_mixture=0.5,
            corr_and_r101_fix_h3_ce_mixture=0.5,
            old_valid_head0_kl_weight=a.old_valid_head0_kl_weight,
            r54_correct_yaw_kl_weight=a.r54_correct_yaw_kl_weight,
            gate_open_weight=a.gate_open_weight,
            gate_close_weight=a.gate_close_weight,
            gate_straight_shrink_weight=a.gate_straight_shrink_weight,
            old_backward_kl_weight=a.old_backward_kl_weight,
            gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
            cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
            straight_cruise_antiphase_hemisphere=True,
            stat_turn_aligned_head0_gate=True,
            inband_aligned_nonbraking_head0=True,
            old_nonterminal_soft_decel_free_head0_kl=True,
            head0_soft_decel_free_metres=1.350,
            head0_soft_decel_cos_min=0.70,
            head0_inner_stop_free_metres=1.350,
            head0_aligned_stop_free_metres=2.500,
            head0_aligned_cos_min=0.50,
            old_inner_no_stop_radius_metres=0.900,
            decoupled_dual_optimizers=True,
            convex_corridor_gate_head3=True,
            r54_correct_only_yaw_kl=True,
            all_v16_parameters_frozen=True,
            clean_near_goal_forward_corr_mask=True,
            corridor_safe_yaw=True,
            near_goal_yaw_cutoff_envelope=True,
            nonterminal_arrival_masking=True,
            forward_only_correction_prefixes=list(FORWARD_ONLY_CORRECTION_PREFIXES),
            forward_envelope_spec='sigmoid((dist_m - 0.465) / 0.015) * sigmoid((1.850 - dist_m) / 0.200)',
            yaw_gate_spec='straight_cruise_or_near_aligned_or_antiphase_floor_released(0.0_or_0.45 + .. * sigmoid(MLP)) * sigmoid((dist_m - 0.530) / 0.015) * frozen_R101_sar_head3',
            normalizers=normalizers,
            batch_plan_sha256=plan_sha,
            sequence_plan=plan_receipt,
            source_sha256=a.source_sha,
            root_v12_sha256=a.root_v12_sha,
            parent_v16_sha256=a.parent_v16_sha,
            manifest_sha256=a.manifest_sha,
            cache_identity_sha256=file_sha(a.feature_cache / 'identity.json'),
            weight_recipe_sha256=a.weight_recipe_sha,
            transfer=transfer,
            admission=admission,
        )
        save('frozen-inputs.json', cfg)

        fwd_params = list(model.forward_goal_residual.parameters())
        yaw_params = list(model.corridor_yaw_gate.parameters())
        all_trainable = [v for v in model.parameters() if v.requires_grad]
        assert sum(v.numel() for v in fwd_params) == FWD_PARAMS_EXPECTED
        assert sum(v.numel() for v in yaw_params) == CORRIDOR_GATE_PARAMS_EXPECTED
        assert sum(v.numel() for v in all_trainable) == FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED

        opt_fwd = torch.optim.AdamW(fwd_params, lr=a.forward_lr, weight_decay=0.01)
        opt_yaw = torch.optim.AdamW(yaw_params, lr=a.yaw_lr, weight_decay=a.yaw_weight_decay)
        fwd_snapshot_after_pass1 = None

        def forward_single_pass(batch_d, mem_state, *, train_fwd):
            bt_b, bt_t = batch_d['features'].shape[:2]
            logits0, logits1, logits2, logits3 = [], [], [], []
            ref101_0, ref54_3, ref101_3, raw_sigs, eff_gates, gh0_masks = [], [], [], [], [], []
            for i in range(bt_t):
                with torch.no_grad():
                    proposed = model.memory(batch_d['features'][:, i], mem_state)
                    prior = tuple(torch.zeros_like(s_i) for s_i in proposed) if mem_state is None else mem_state
                    mem_state = tuple(torch.where(batch_d['valid'][:, i, None, None, None], n, o) for n, o in zip(proposed, prior))
                    prev_oh = torch.cat([F.one_hot(batch_d['previous'][:, i, j], n) for j, n in enumerate(ACTION_SIZES)], -1).float()
                    vis = model.memory_readout(mem_state[0])
                    z = model.fusion(torch.cat((
                        model.memory_norm(vis),
                        model.minimap_norm(model.encode_minimap(batch_d['minimap'][:, i], batch_d['goals'][:, i])),
                        model.goal_embedding(model.encode_goal(batch_d['goals'][:, i])),
                        prev_oh, batch_d['dt'][:, i]
                    ), -1))
                    c0 = batch_d['actions'][:, i, 0]
                    c1 = batch_d['actions'][:, i, 1]
                    c2 = batch_d['actions'][:, i, 2]
                    base0_r54 = model.heads[0](z)
                    base0 = base0_r54 + model.state_action_residual(0, z, forward_choice=None)
                    gh0_i = compute_unaligned_same_side_stat_turn_head0_mask(
                        model, z, batch_d['previous'][:, i], batch_d['goals'][:, i], base0_r54
                    )
                    hf1 = torch.cat([z, model.condition[0](c0)], -1)
                    base1 = model.heads[1](hf1) + model.state_action_residual(1, hf1, forward_choice=c0)
                    hf2 = torch.cat([hf1, model.condition[1](c1)], -1)
                    base2 = model.heads[2](hf2) + model.backward_residual(2, hf2, c0) + model.state_action_residual(2, hf2, forward_choice=c0)
                    hf3 = torch.cat([hf2, model.condition[2](c2)], -1)
                    base3 = model.heads[3](hf3) + model.backward_residual(3, hf3, c0)
                    delta93 = model.state_action_residual(3, hf3, forward_choice=c0)
                if train_fwd:
                    d_fwd = model.forward_goal_residual(z, batch_d['goals'][:, i])
                else:
                    with torch.no_grad():
                        d_fwd = model.forward_goal_residual(z, batch_d['goals'][:, i])
                s_i = model.corridor_yaw_gate.raw_sigmoid(hf3, batch_d['previous'][:, i], batch_d['goals'][:, i])
                g_i = model.corridor_yaw_gate.compute_straight_cruise_antiphase_hemisphere_gate(
                    s_i, batch_d['previous'][:, i], batch_d['goals'][:, i], c0, base3, delta93
                )
                env_i = public_corridor_yaw_envelope(batch_d['goals'][:, i])
                ref101_0.append(base0)
                gh0_masks.append(gh0_i)
                logits0.append(torch.where(gh0_i[..., None], base0_r54, base0 + d_fwd))
                logits1.append(base1)
                logits2.append(base2)
                ref54_3.append(base3)
                ref101_3.append(base3 + delta93)
                raw_sigs.append(s_i)
                eff_gates.append(g_i)
                logits3.append(base3 + (g_i * env_i) * delta93)
            return (
                [torch.stack(logits0, 1), torch.stack(logits1, 1), torch.stack(logits2, 1), torch.stack(logits3, 1)],
                torch.stack(ref101_0, 1),
                torch.stack(ref54_3, 1),
                torch.stack(ref101_3, 1),
                torch.stack(raw_sigs, 1),
                torch.stack(eff_gates, 1),
                torch.stack(gh0_masks, 1),
                mem_state,
            )

        history = []
        stop = 'update_limit'
        for group_index, group in enumerate(plan):
            if time.monotonic() - start >= a.fit_seconds or presented >= a.max_presentations:
                stop = 'wall_limit' if time.monotonic() - start >= a.fit_seconds else 'presentation_limit'
                break
            t = time.monotonic()
            warm, b = batch_arrays(view, features, group, weights, memory_only_warmup=True, event_weight=8)
            old_rows = torch.tensor([q[0] not in new_ids for q in group], device='cuda')
            steering_corr_rows = torch.tensor(
                [(q[0] in new_ids) and (not data.episodes[q[0]]['id'].startswith(FORWARD_ONLY_CORRECTION_PREFIXES)) for q in group],
                device='cuda',
            )
            n_pres = cap_expert_mask(b, a.max_presentations - presented)
            stages['data'] += time.monotonic() - t

            t = time.monotonic()
            warm, b = move(warm, 'cuda'), move(b, 'cuda')
            torch.cuda.synchronize()
            stages['transfer'] += time.monotonic() - t

            t = time.monotonic()
            state = warm_memory(model, warm) if warm['valid'].shape[1] else None
            torch.cuda.synchronize()
            stages['warmup'] += time.monotonic() - t

            train_fwd = (updates < a.forward_updates)
            model.train()
            opt_fwd.zero_grad(set_to_none=True)
            opt_yaw.zero_grad(set_to_none=True)

            t = time.monotonic()
            logits, ref101_0, ref54_3, ref101_3, raw_sigs, eff_gates, gh0_masks, end_state = forward_single_pass(b, state, train_fwd=train_fwd)

            if group_index == 0:
                with torch.no_grad():
                    ref_v12_cuda.train()
                    ref_v16_cuda.train()
                    s12 = warm_memory(ref_v12_cuda, warm) if warm['valid'].shape[1] else None
                    o12 = ref_v12_cuda(b['features'], b['minimap'], b['goals'], b['previous'], b['dt'], state=s12, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True)
                    s16 = warm_memory(ref_v16_cuda, warm) if warm['valid'].shape[1] else None
                    o16 = ref_v16_cuda(b['features'], b['minimap'], b['goals'], b['previous'], b['dt'], state=s16, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True)
                    o_full = model(b['features'], b['minimap'], b['goals'], b['previous'], b['dt'], state=state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True)
                state_eq = all(torch.equal(v, w) for v, w in zip(end_state, o16.state)) and all(torch.equal(v, w) for v, w in zip(o_full.state, o16.state))
                full_eq = all(torch.equal(v, w) for v, w in zip(logits, o_full.logits))
                exp_h0_init = torch.where(gh0_masks[..., None], o12.logits[0], o16.logits[0])
                h012_eq = torch.equal(logits[0], exp_h0_init) and all(torch.equal(logits[h], o16.logits[h]) for h in (1, 2)) and torch.equal(ref101_0, o16.logits[0])
                agree = o12.logits[3].argmax(-1) == o16.logits[3].argmax(-1)
                convex_eq = bool(torch.all(logits[3].argmax(-1)[agree] == o12.logits[3].argmax(-1)[agree]))
                deadlock_or_back_far = (
                    (b['actions'][..., 0] == 2) |
                    ((b['actions'][..., 0] == 0) & (o12.logits[3].argmax(-1) == 4))
                ) & ((b['goals'][..., 2] * 25.0) >= 0.70)
                dl_eq = (not deadlock_or_back_far.any()) or bool(
                    torch.allclose(logits[3][deadlock_or_back_far], o16.logits[3][deadlock_or_back_far], atol=2e-3)
                )
                r101_persist_dl = (
                    (b['actions'][..., 0] == 0) &
                    (b['previous'][..., 0] == 0) &
                    (o16.logits[3].argmax(-1) == 4) &
                    (o12.logits[3].argmax(-1) != 4)
                )
                r101_antiphase = (
                    (b['actions'][..., 0] == 0) &
                    (b['previous'][..., 0] == 0) &
                    (
                        ((b['previous'][..., 3] < 4) & (o12.logits[3].argmax(-1) < 4) & (o16.logits[3].argmax(-1) > 4)) |
                        ((b['previous'][..., 3] > 4) & (o12.logits[3].argmax(-1) > 4) & (o16.logits[3].argmax(-1) < 4))
                    )
                )
                r101_dl_eq = (not (r101_persist_dl | r101_antiphase).any()) or bool(
                    torch.equal(logits[3][r101_persist_dl | r101_antiphase], o12.logits[3][r101_persist_dl | r101_antiphase])
                )
                if not (state_eq and full_eq and h012_eq and convex_eq and dl_eq and r101_dl_eq):
                    raise ValueError('Zero-update v20-v17 single-pass parity, antiphase/deadlock parity, or convex check failed')
                save('mechanism.json', dict(
                    zero_update_v16_heads012_parity=True,
                    zero_update_stat_turn_r54_head0_parity=True,
                    zero_update_straight_cruise_antiphase_gate_parity=True,
                    zero_update_deadlock_and_backward_r101_head3_parity=True,
                    zero_update_persistent_r101_deadlock_r54_head3_parity=True,
                    zero_update_antiphase_r101_reversal_r54_head3_parity=True,
                    zero_update_convex_r54_r101_head3_agreement=True,
                    single_pass_matches_full_policy_forward=True,
                    each_model_rebuilt_actual_prefix=True,
                ))
                del ref_v12_cuda, ref_v16_cuda

            sup_mask, _ = nonterminal_arrival_supervision_mask(
                model.parking, b['actions'], b['expert'], b['valid'], b['goals']
            )
            raw_mask = b['expert'].bool() & b['valid'].bool()

            if train_fwd:
                fwd_sup, fwd_parts = head0_inband_aligned_nonbraking_supervised_loss(
                    logits[0], b['actions'], b['goals'], sup_mask, b['valid'], b['weights'], old_rows, normalizers,
                    inband_ce_scale=a.inband_ce_scale,
                )
                old_h0_kl = old_nonterminal_soft_decel_free_head0_kl(
                    logits[0], ref101_0, b['goals'], sup_mask, b['valid'], old_rows
                )
                rare_h0_kl = single_head_backward_kl(logits[0], ref101_0, b['actions'], 0, sup_mask, b['valid'], old_rows)
                loss_fwd = fwd_sup + a.old_valid_head0_kl_weight * old_h0_kl + a.old_backward_kl_weight * rare_h0_kl
            else:
                with torch.no_grad():
                    fwd_sup, fwd_parts = head0_inband_aligned_nonbraking_supervised_loss(
                        logits[0], b['actions'], b['goals'], sup_mask, b['valid'], b['weights'], old_rows, normalizers,
                        inband_ce_scale=a.inband_ce_scale,
                    )
                    old_h0_kl = old_nonterminal_soft_decel_free_head0_kl(
                        logits[0], ref101_0, b['goals'], sup_mask, b['valid'], old_rows
                    )
                loss_fwd = logits[3].new_zeros(())

            loss_yaw, yaw_parts = noncruise_bounded_cruise_gate_head3_loss(
                logits[3], ref54_3, ref101_3, raw_sigs, b['actions'][..., 0], b['actions'][..., 3],
                sup_mask, b['valid'], b['weights'], yaw_tensor, old_rows, steering_corr_rows, normalizers,
                r54_kl_weight=a.r54_correct_yaw_kl_weight,
                gate_open_weight=a.gate_open_weight,
                gate_close_weight=a.gate_close_weight,
                gate_straight_shrink_weight=a.gate_straight_shrink_weight,
                eff_gate_values=eff_gates,
            )

            total_loss = (loss_fwd + loss_yaw) if train_fwd else loss_yaw
            if not (torch.isfinite(loss_fwd) and torch.isfinite(loss_yaw) and torch.isfinite(total_loss)):
                raise FloatingPointError('Nonfinite v20-v12 forward-yaw loss')
            total_loss.backward()

            if train_fwd:
                norm_fwd = float(torch.nn.utils.clip_grad_norm_(fwd_params, 1.0))
                if not np.isfinite(norm_fwd):
                    raise FloatingPointError('Nonfinite v20-v12 forward gradient')
                opt_fwd.step()
                fwd_updates += 1
                if fwd_updates == a.forward_updates:
                    fwd_snapshot_after_pass1 = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                        if k.startswith('forward_goal_residual.')
                    }
            else:
                norm_fwd = 0.0

            norm_yaw = float(torch.nn.utils.clip_grad_norm_(yaw_params, 1.0))
            if not np.isfinite(norm_yaw):
                raise FloatingPointError('Nonfinite v20-v12 yaw gate gradient')
            opt_yaw.step()
            torch.cuda.synchronize()
            stages['optimization'] += time.monotonic() - t

            updates += 1
            presented += int(n_pres)
            nonterminal_presented += int(sup_mask.sum())
            terminal_masked_out += int((raw_mask & ~sup_mask).sum())
            history.append(dict(
                update=updates,
                forward_updated=bool(train_fwd),
                loss_fwd=float(loss_fwd.detach()),
                loss_yaw=float(loss_yaw.detach()),
                fwd_sup=float(fwd_sup.detach()),
                old_h0_ce=float(fwd_parts['old_h0_ce'].detach()),
                corr_h0_ce=float(fwd_parts['corr_h0_ce'].detach()),
                old_h0_kl=float(old_h0_kl.detach()),
                yaw_sup=float(yaw_parts['yaw_sup'].detach()),
                corr_h3_ce=float(yaw_parts['corr_h3_ce'].detach()),
                fix_h3_ce=float(yaw_parts['fix_h3_ce'].detach()),
                r54_correct_kl=float(yaw_parts['r54_correct_kl'].detach()),
                g_open=float(yaw_parts['g_open'].detach()),
                g_close=float(yaw_parts['g_close'].detach()),
                g_straight_shrink=float(yaw_parts['g_straight_shrink'].detach()),
                mean_g_r54_ok=float(yaw_parts['mean_g_r54_ok'].detach()),
                mean_g_need_r101=float(yaw_parts['mean_g_need_r101'].detach()),
                grad_norm_fwd=norm_fwd,
                grad_norm_yaw=norm_yaw,
            ))

        t = time.monotonic()
        if frozen_digest(model) != initial_frozen:
            raise ValueError('Training mutated frozen R101/R54 parent parameters')
        for k, expected_v in frozen_expected_tensors.items():
            if not torch.equal(model.state_dict()[k].detach().cpu(), expected_v):
                raise ValueError('Frozen tensor changed: ' + k)
        if fwd_snapshot_after_pass1 is not None:
            for k, expected_f in fwd_snapshot_after_pass1.items():
                if not torch.equal(model.state_dict()[k].detach().cpu(), expected_f):
                    raise ValueError('Forward residual mutated after forward_updates freeze: ' + k)

        tr_v16 = v16_saved['travel_training']
        sub_receipt = dict(
            version=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
            parent_v16_sha256=a.parent_v16_sha,
            root_v12_sha256=a.root_v12_sha,
            frozen_sha256=initial_frozen,
            forward_parameters=FWD_PARAMS_EXPECTED,
            yaw_parameters=CORRIDOR_GATE_PARAMS_EXPECTED,
            total_new_parameters=FWD_PARAMS_EXPECTED + CORRIDOR_GATE_PARAMS_EXPECTED,
            parking_boundary_metres=transfer['parking_boundary_metres'],
            nonterminal_arrival_masking=True,
            decoupled_dual_optimizers=True,
            convex_corridor_gate_head3=True,
            straight_cruise_antiphase_hemisphere=True,
            stat_turn_aligned_head0_gate=True,
            inband_aligned_nonbraking_head0=True,
            old_nonterminal_soft_decel_free_head0_kl=True,
            inband_ce_scale=a.inband_ce_scale,
            cruise_gate_floor=BOUNDED_CRUISE_GATE_FLOOR,
            r54_correct_only_yaw_kl=True,
            all_v16_parameters_frozen=True,
            clean_near_goal_forward_corr_mask=True,
            corridor_safe_yaw=True,
            near_goal_yaw_cutoff_envelope=True,
            gate_init_bias=BOUNDED_CRUISE_GATE_INIT_BIAS,
            forward_updates=fwd_updates,
            stage_updates=updates,
            passes=a.passes,
            raw_expert_presentations=presented,
            nonterminal_expert_presentations=nonterminal_presented,
            terminal_presentations_excluded=terminal_masked_out,
            old_valid_head0_kl_weight=a.old_valid_head0_kl_weight,
            r54_correct_yaw_kl_weight=a.r54_correct_yaw_kl_weight,
            gate_open_weight=a.gate_open_weight,
            gate_close_weight=a.gate_close_weight,
            gate_straight_shrink_weight=a.gate_straight_shrink_weight,
            runtime_blending=False,
            rule_override=False,
        )
        travel_receipt = dict(
            mode='nonterminal-expert',
            version=tr_v16['version'],
            supervised_recipe=STRAIGHT_CRUISE_FREE_STAT_TURN_HEAD0_VERSION,
            updates=updates,
            raw_expert_presentations=presented,
            frozen_parameters_unchanged=True,
            frozen_sha256=initial_frozen,
            parking_parent_verified=True,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL_VERSION,
            backward_initialization=copy.deepcopy(tr_v16['backward_initialization']),
            backward_residual=tr_v16['backward_residual'],
            parent_sha256=a.root_v12_sha,
            source_sha256=a.source_sha,
            goal_forward_yaw_training=sub_receipt,
        )
        validate_goal_forward_yaw_receipt(model, travel_receipt, sub_receipt)

        ckpt_name = 'checkpoint-stat-turn-head0-straight-cruise-antiphase-gate-v20.pt'
        ckpt_path = a.output / ckpt_name
        torch.save(
            dict(
                schema=model.schema,
                architecture=model.architecture,
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                optimizer_fwd=opt_fwd.state_dict(),
                optimizer_yaw=opt_yaw.state_dict(),
                config=cfg,
                input_channels=model.input_channels,
                observation=OBS,
                hud=HUD,
                seed=v16_saved['seed'],
                updates=updates,
                forward_updates=fwd_updates,
                parent_sha256=a.root_v12_sha,
                parent_v16_sha256=a.parent_v16_sha,
                data_sha256=a.manifest_sha,
                travel_training=travel_receipt,
            ),
            ckpt_path,
        )
        saved_sha = file_sha(ckpt_path)
        loaded = load_direct_policy(ckpt_path, saved_sha, 'cpu')
        assert all(torch.equal(v.detach().cpu(), loaded.state_dict()[k]) for k, v in model.state_dict().items())
        stages['checkpoint'] += time.monotonic() - t

        save('history.json', history)
        save('result.json', dict(
            status='complete',
            stop=stop,
            checkpoint=ckpt_name,
            checkpoint_sha256=saved_sha,
            updates=updates,
            forward_updates=fwd_updates,
            passes=a.passes,
            raw_expert_presentations=presented,
            nonterminal_expert_presentations=nonterminal_presented,
            terminal_presentations_excluded=terminal_masked_out,
            batch_plan_sha256=plan_sha,
            receipt=travel_receipt,
            stages=stages,
            elapsed_seconds=time.monotonic() - start,
        ))
    except BaseException:
        (a.output / 'first-error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
