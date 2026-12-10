"""Train only state_action_residual.heads.0 starting from and anchored to a verified v16 checkpoint."""
import argparse
import copy
import hashlib
import json
import random
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('root', 'manifest', 'parent', 'source-v16', 'feature-cache', 'cache-source', 'admission', 'weight-recipe', 'reference-states', 'sequence-plan', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('manifest-sha', 'parent-sha', 'source-v16-sha', 'source-sha', 'admission-sha', 'weight-recipe-sha', 'reference-states-sha', 'sequence-plan-sha'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--stage-updates', type=int, default=128)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--max-presentations', type=int, default=65536)
    p.add_argument('--fit-seconds', type=int, default=450)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--old-head0-kl-weight', type=float, default=0.5)
    p.add_argument('--ref-head0-kl-weight', type=float, default=0.5)
    a = p.parse_args()

    if a.output.exists():
        raise ValueError('Isolated fresh output required')
    total_planned_updates = a.stage_updates * a.passes
    if not (1 <= a.passes <= 2 and 1 <= a.stage_updates <= 256 and 1 <= total_planned_updates <= 384 and 1 <= a.max_presentations <= 65536 and 1 <= a.fit_seconds <= 600 and 0 < a.learning_rate <= 1e-3):
        raise ValueError('Bounded forward-head continuation parameters required')

    import numpy as np
    import torch
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    from valorant_lab.navigation.data import NavigationDataset, cap_expert_mask, family_weights, file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.forward_head_continuation import (
        FORWARD_PREFIX,
        VERSION as FWD_VERSION,
        initialize_forward_only_candidate,
        non_forward_digest,
        r93_correct_old_head0_kl,
        r93_reference_head0_kl,
        validate_forward_continuation_receipt,
    )
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.reference_retention import ReferenceStates, backward_reference_loss
    from valorant_lab.navigation.retention import retained_correction_loss
    from valorant_lab.navigation.state_action_residual import VERSION as STATE_RESIDUAL_VERSION
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.training import atomic_json, batch_arrays, move, reuse_features, warm_memory
    from valorant_lab.navigation.transition_plan import load_plan
    from valorant_lab.navigation.travel import action_supervision, frozen_digest

    if (file_sha(a.manifest) != a.manifest_sha or
            file_sha(a.parent) != a.parent_sha or
            file_sha(a.source_v16) != a.source_v16_sha or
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
    updates = presented = reference_presentations = backward_reference_presentations = 0
    stages = {k: 0.0 for k in ('data', 'transfer', 'warmup', 'reference', 'optimization', 'checkpoint')}

    try:
        data = NavigationDataset(a.manifest, split='train', cache_mib=0)
        if any(e['split'] != 'train' for e in data.manifest['episodes']):
            raise ValueError('Exact approved train set required')
        new_ids, admission = verify_correction_admission(data, a.admission, a.admission_sha)

        # Verify v12 parent and v16 source policy
        _ = load_direct_policy(a.parent, a.parent_sha, 'cpu')
        source_model = load_direct_policy(a.source_v16, a.source_v16_sha, 'cpu')
        source_saved = torch.load(a.source_v16, map_location='cpu', weights_only=True)
        model, transfer = initialize_forward_only_candidate(
            source_model, source_saved, a.source_v16_sha, parent_sha=a.parent_sha
        )
        teacher = copy.deepcopy(source_model).to('cuda').requires_grad_(False)
        teacher.train()
        model.to('cuda')

        initial_nf_digest = non_forward_digest(model)
        initial_frozen_digest = frozen_digest(model)
        frozen_non_fwd = {
            k: v.detach().cpu().clone()
            for k, v in source_model.state_dict().items()
            if not k.startswith(FORWARD_PREFIX)
        }
        del source_model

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

        references = ReferenceStates(a.reference_states, a.reference_states_sha)
        references.bind(model)
        if references.manifest['parent_sha256'] != a.parent_sha:
            raise ValueError('Reference parent identity mismatch')

        def stream(values, seed):
            cycle = 0
            while True:
                order = list(values)
                random.Random(seed + cycle).shuffle(order)
                cycle += 1
                yield from order

        reference_stream = stream(list(range(references.count)), 637321)
        reference_plan = [[next(reference_stream) for _ in range(32)] for _ in plan]
        save('reference-plan.json', reference_plan)

        cfg = dict(
            recipe=FWD_VERSION,
            seed=627321,
            stage_updates=a.stage_updates,
            passes=a.passes,
            max_updates=total_planned_updates,
            max_seconds=a.fit_seconds,
            max_presentations=a.max_presentations,
            learning_rate=a.learning_rate,
            weight_decay=0.01,
            clip_grad_norm=1.0,
            event_weight=8,
            old_ce_mixture=0.5,
            correction_ce_mixture=0.5,
            old_head0_kl_weight=a.old_head0_kl_weight,
            ref_head0_kl_weight=a.ref_head0_kl_weight,
            old_backward_kl_weight=0.5,
            normalizers=normalizers,
            batch_plan_sha256=plan_sha,
            sequence_plan=plan_receipt,
            source_sha256=a.source_sha,
            parent_sha256=a.parent_sha,
            source_v16_sha256=a.source_v16_sha,
            manifest_sha256=a.manifest_sha,
            reference_manifest_sha256=a.reference_states_sha,
            cache_identity_sha256=file_sha(a.feature_cache / 'identity.json'),
            weight_recipe_sha256=a.weight_recipe_sha,
            transfer=transfer,
            admission=admission,
        )
        save('frozen-inputs.json', cfg)

        params = [v for v in model.parameters() if v.requires_grad]
        assert sum(v.numel() for v in params) == 16643
        opt = torch.optim.AdamW(params, lr=a.learning_rate, weight_decay=0.01)

        history = []
        stop = 'update_limit'
        for group_index, group in enumerate(plan):
            if time.monotonic() - start >= a.fit_seconds or presented >= a.max_presentations:
                stop = 'wall_limit' if time.monotonic() - start >= a.fit_seconds else 'presentation_limit'
                break
            t = time.monotonic()
            warm, b = batch_arrays(view, features, group, weights, memory_only_warmup=True, event_weight=8)
            old_rows = torch.tensor([q[0] not in new_ids for q in group], device='cuda')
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

            model.train()
            opt.zero_grad(set_to_none=True)

            t = time.monotonic()
            with torch.no_grad():
                ref_state = warm_memory(teacher, warm) if warm['valid'].shape[1] else None
                ref = teacher(
                    b['features'], b['minimap'], b['goals'], b['previous'], b['dt'],
                    state=ref_state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True
                )
            torch.cuda.synchronize()
            stages['reference'] += time.monotonic() - t

            t = time.monotonic()
            out = model(
                b['features'], b['minimap'], b['goals'], b['previous'], b['dt'],
                state=state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True
            )
            if group_index == 0:
                state_equal = all(torch.equal(v, w) for v, w in zip(out.state, ref.state))
                logits_equal = all(torch.equal(v, w) for v, w in zip(out.logits, ref.logits))
                if not (state_equal and logits_equal):
                    raise ValueError('Initial zero-update parity with source v16 policy failed')
                save('mechanism.json', dict(zero_update_v16_parity=True, each_model_rebuilt_actual_prefix=True))

            # Verify heads 1..3 logits are always bit-for-bit identical to teacher under teacher-forced conditions
            if any(not torch.equal(out.logits[h], ref.logits[h]) for h in (1, 2, 3)):
                raise ValueError('Frozen steering/mode residual heads changed output')

            mask = action_supervision(b['actions'], b['expert'], b['valid'], b['goals'], mode='all-expert')
            sup_loss, parts = retained_correction_loss(
                out, ref, b['actions'], mask, b['valid'], b['weights'], yaw_tensor, old_rows, normalizers, 0.0
            )
            old_h0_kl = r93_correct_old_head0_kl(
                out.logits[0], ref.logits[0], b['actions'][..., 0], mask, b['weights'], old_rows, normalizers[0][0]
            )
            ref_idx = np.asarray(reference_plan[group_index])
            ref_z = torch.as_tensor(references.data['fusion'][ref_idx], device='cuda')
            ref_h0_kl = r93_reference_head0_kl(model, teacher, ref_z)
            rare_kl, rare_count = backward_reference_loss(out, ref, b['actions'], mask, b['valid'], old_rows)

            loss = (
                sup_loss
                + a.old_head0_kl_weight * old_h0_kl
                + a.ref_head0_kl_weight * ref_h0_kl
                + 0.5 * rare_kl
            )
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite forward-head continuation loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite forward-head gradient')
            opt.step()
            torch.cuda.synchronize()
            stages['optimization'] += time.monotonic() - t

            updates += 1
            presented += int(n_pres)
            reference_presentations += len(ref_idx)
            backward_reference_presentations += int(rare_count)
            history.append(dict(
                update=updates,
                loss=float(loss.detach()),
                supervised=float(parts['supervised'].detach()),
                old_ce=float(parts['old'].detach()),
                correction_ce=float(parts['correction'].detach()),
                old_h0_kl=float(old_h0_kl.detach()),
                ref_h0_kl=float(ref_h0_kl.detach()),
                grad_norm=float(norm),
            ))

        t = time.monotonic()
        if non_forward_digest(model) != initial_nf_digest or frozen_digest(model) != initial_frozen_digest:
            raise ValueError('Training mutated frozen base or steering/mode residual parameters')
        for k, expected_v in frozen_non_fwd.items():
            if not torch.equal(model.state_dict()[k].detach().cpu(), expected_v):
                raise ValueError('Tensor changed outside state_action_residual.heads.0: ' + k)

        tr_source = source_saved['travel_training']
        sub_receipt = dict(
            version=FWD_VERSION,
            source_v16_sha256=a.source_v16_sha,
            parent_sha256=a.parent_sha,
            reference_manifest_sha256=a.reference_states_sha,
            frozen_sha256=initial_frozen_digest,
            base_sha256=transfer['base_sha256'],
            non_forward_sha256=initial_nf_digest,
            trainable_parameters=16643,
            frozen_residual_parameters=53391,
            source_cumulative_updates=transfer['source_cumulative_updates'],
            stage_updates=updates,
            raw_expert_presentations=presented,
            actual_reference_presentations=reference_presentations,
            old_head0_kl_weight=a.old_head0_kl_weight,
            ref_head0_kl_weight=a.ref_head0_kl_weight,
            runtime_blending=False,
            rule_override=False,
        )
        travel_receipt = dict(
            mode='all-expert',
            version=tr_source['version'],
            supervised_recipe=FWD_VERSION,
            updates=updates,
            raw_expert_presentations=presented,
            frozen_parameters_unchanged=True,
            frozen_sha256=initial_frozen_digest,
            parking_parent_verified=True,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL_VERSION,
            backward_initialization=copy.deepcopy(tr_source['backward_initialization']),
            backward_residual=tr_source['backward_residual'],
            parent_sha256=a.parent_sha,
            source_sha256=a.source_sha,
            forward_head_continuation=sub_receipt,
        )
        validate_forward_continuation_receipt(model, travel_receipt, sub_receipt)

        ckpt_name = 'checkpoint-forward-v16.pt'
        ckpt_path = a.output / ckpt_name
        torch.save(
            dict(
                schema=model.schema,
                architecture=model.architecture,
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                optimizer=opt.state_dict(),
                config=cfg,
                input_channels=model.input_channels,
                observation=OBS,
                hud=HUD,
                seed=source_saved['seed'],
                updates=updates,
                parent_sha256=a.parent_sha,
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
            raw_expert_presentations=presented,
            reference_presentations=reference_presentations,
            backward_reference_presentations=backward_reference_presentations,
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
