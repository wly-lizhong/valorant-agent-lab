"""Train v18-v2 warm proximal R54-KL steering calibration over frozen v17 R107 forward stack."""
import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('root', 'manifest', 'root-v12', 'parent-v17', 'feature-cache', 'cache-source', 'admission', 'weight-recipe', 'sequence-plan', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('manifest-sha', 'root-v12-sha', 'parent-v17-sha', 'source-sha', 'admission-sha', 'weight-recipe-sha', 'sequence-plan-sha'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--stage-updates', type=int, default=128)
    p.add_argument('--passes', type=int, default=1)
    p.add_argument('--max-presentations', type=int, default=32768)
    p.add_argument('--fit-seconds', type=int, default=300)
    p.add_argument('--learning-rate', type=float, default=2e-4)
    p.add_argument('--r54-kl-weight', type=float, default=1.5)
    p.add_argument('--proximal-kl-weight', type=float, default=0.25)
    a = p.parse_args()

    if a.output.exists():
        raise ValueError('Isolated fresh output required')
    total_planned_updates = a.stage_updates * a.passes
    if not (1 <= a.passes <= 2 and 1 <= a.stage_updates <= 256 and 1 <= total_planned_updates <= 384 and 1 <= a.max_presentations <= 65536 and 1 <= a.fit_seconds <= 600 and 0 < a.learning_rate <= 2e-3):
        raise ValueError('Bounded v18-v2 steering calibration parameters required')

    import numpy as np
    import torch
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    from valorant_lab.navigation.data import NavigationDataset, cap_expert_mask, family_weights, file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.forward_goal_residual import nonterminal_arrival_supervision_mask
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.reference_retention import backward_reference_loss
    from valorant_lab.navigation.retention import retained_correction_loss
    from valorant_lab.navigation.state_action_residual import VERSION as STATE_RESIDUAL_VERSION
    from valorant_lab.navigation.steering_recalibration import (
        STEERING_PREFIXES,
        WARM_VERSION,
        initialize_v18_from_v17,
        r54_all_valid_old_steering_kl,
        validate_steering_recalibration_receipt,
    )
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.training import atomic_json, batch_arrays, move, reuse_features, warm_memory
    from valorant_lab.navigation.transition_plan import load_plan
    from valorant_lab.navigation.travel import frozen_digest

    if (file_sha(a.manifest) != a.manifest_sha or
            file_sha(a.root_v12) != a.root_v12_sha or
            file_sha(a.parent_v17) != a.parent_v17_sha or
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
    updates = presented = nonterminal_presented = terminal_masked_out = 0
    stages = {k: 0.0 for k in ('data', 'transfer', 'warmup', 'reference', 'optimization', 'checkpoint')}

    try:
        data = NavigationDataset(a.manifest, split='train', cache_mib=0)
        if any(e['split'] != 'train' for e in data.manifest['episodes']):
            raise ValueError('Exact approved train set required')
        new_ids, admission = verify_correction_admission(data, a.admission, a.admission_sha)

        v12_model = load_direct_policy(a.root_v12, a.root_v12_sha, 'cpu')
        v17_model = load_direct_policy(a.parent_v17, a.parent_v17_sha, 'cpu')
        v17_saved = torch.load(a.parent_v17, map_location='cpu', weights_only=True)

        model, transfer = initialize_v18_from_v17(
            v17_model, v17_saved, a.parent_v17_sha,
            root_v12_model=v12_model, root_v12_sha=a.root_v12_sha, version=WARM_VERSION,
        )
        teacher_r54 = copy.deepcopy(v12_model).to('cuda').requires_grad_(False)
        teacher_r54.train()
        teacher_v17 = copy.deepcopy(v17_model).to('cuda').requires_grad_(False)
        teacher_v17.train()
        model.to('cuda')

        initial_frozen = frozen_digest(model)
        frozen_v17_tensors = {
            k: v.detach().cpu().clone()
            for k, v in v17_model.state_dict().items()
            if not k.startswith(STEERING_PREFIXES)
        }
        del v12_model, v17_model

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
            recipe=WARM_VERSION,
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
            r54_kl_weight=a.r54_kl_weight,
            proximal_kl_weight=a.proximal_kl_weight,
            old_backward_kl_weight=0.5,
            warm_from_parent_v17=True,
            official_yaw_weights=True,
            weight_recipe_sha256=a.weight_recipe_sha,
            nonterminal_arrival_masking=True,
            normalizers=normalizers,
            batch_plan_sha256=plan_sha,
            sequence_plan=plan_receipt,
            source_sha256=a.source_sha,
            root_v12_sha256=a.root_v12_sha,
            parent_v17_sha256=a.parent_v17_sha,
            manifest_sha256=a.manifest_sha,
            cache_identity_sha256=file_sha(a.feature_cache / 'identity.json'),
            transfer=transfer,
            admission=admission,
        )
        save('frozen-inputs.json', cfg)

        params = [v for v in model.parameters() if v.requires_grad]
        assert sum(v.numel() for v in params) == 53391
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
                r54_state = warm_memory(teacher_r54, warm) if warm['valid'].shape[1] else None
                ref_r54 = teacher_r54(
                    b['features'], b['minimap'], b['goals'], b['previous'], b['dt'],
                    state=r54_state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True
                )
                v17_state = warm_memory(teacher_v17, warm) if warm['valid'].shape[1] else None
                ref_v17 = teacher_v17(
                    b['features'], b['minimap'], b['goals'], b['previous'], b['dt'],
                    state=v17_state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True
                )
            torch.cuda.synchronize()
            stages['reference'] += time.monotonic() - t

            t = time.monotonic()
            out = model(
                b['features'], b['minimap'], b['goals'], b['previous'], b['dt'],
                state=state, valid=b['valid'], encoded=True, labels=b['actions'], travel_training=True
            )
            if group_index == 0:
                state_equal = all(torch.equal(v, w) for v, w in zip(out.state, ref_v17.state))
                all_equal = all(torch.equal(out.logits[h], ref_v17.logits[h]) for h in range(4))
                if not (state_equal and all_equal):
                    raise ValueError('Zero-update warm parity with R107 v17 failed')
                save('mechanism.json', dict(
                    zero_update_v17_exact_parity=True,
                    each_model_rebuilt_actual_prefix=True,
                ))

            if not torch.equal(out.logits[0], ref_v17.logits[0]):
                raise ValueError('Frozen R107 forward head changed output')

            sup_mask, _ = nonterminal_arrival_supervision_mask(
                model.parking, b['actions'], b['expert'], b['valid'], b['goals']
            )
            raw_mask = b['expert'].bool() & b['valid'].bool()
            sup_loss, parts = retained_correction_loss(
                out, ref_r54, b['actions'], sup_mask, b['valid'], b['weights'], yaw_tensor, old_rows, normalizers, 0.0
            )
            r54_kl = r54_all_valid_old_steering_kl(out.logits, ref_r54.logits, b['valid'], old_rows)
            prox_kl = r54_all_valid_old_steering_kl(out.logits, ref_v17.logits, b['valid'], old_rows)
            rare_kl, _ = backward_reference_loss(out, ref_r54, b['actions'], sup_mask, b['valid'], old_rows)

            loss = sup_loss + a.r54_kl_weight * r54_kl + a.proximal_kl_weight * prox_kl + 0.5 * rare_kl
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite v18-v2 steering calibration loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite v18-v2 steering calibration gradient')
            opt.step()
            torch.cuda.synchronize()
            stages['optimization'] += time.monotonic() - t

            updates += 1
            presented += int(n_pres)
            nonterminal_presented += int(sup_mask.sum())
            terminal_masked_out += int((raw_mask & ~sup_mask).sum())
            history.append(dict(
                update=updates,
                loss=float(loss.detach()),
                supervised=float(parts['supervised'].detach()),
                old_ce=float(parts['old'].detach()),
                correction_ce=float(parts['correction'].detach()),
                r54_kl=float(r54_kl.detach()),
                proximal_kl=float(prox_kl.detach()),
                grad_norm=float(norm),
            ))

        t = time.monotonic()
        if frozen_digest(model) != initial_frozen:
            raise ValueError('Training mutated frozen v17/R54 parameters')
        for k, expected_v in frozen_v17_tensors.items():
            if not torch.equal(model.state_dict()[k].detach().cpu(), expected_v):
                raise ValueError('Frozen v17 tensor changed: ' + k)

        tr_v17 = v17_saved['travel_training']
        sub_receipt = dict(
            version=WARM_VERSION,
            parent_v17_sha256=a.parent_v17_sha,
            root_v12_sha256=a.root_v12_sha,
            weight_recipe_sha256=a.weight_recipe_sha,
            frozen_sha256=initial_frozen,
            trainable_parameters=53391,
            frozen_forward_residual_parameters=25734,
            warm_from_parent_v17=True,
            official_yaw_weights=True,
            nonterminal_arrival_masking=True,
            stage_updates=updates,
            raw_expert_presentations=presented,
            nonterminal_expert_presentations=nonterminal_presented,
            terminal_presentations_excluded=terminal_masked_out,
            r54_kl_weight=a.r54_kl_weight,
            proximal_kl_weight=a.proximal_kl_weight,
            learning_rate=a.learning_rate,
            runtime_blending=False,
            rule_override=False,
        )
        travel_receipt = dict(
            mode='nonterminal-expert',
            version=tr_v17['version'],
            supervised_recipe=WARM_VERSION,
            updates=updates,
            raw_expert_presentations=presented,
            frozen_parameters_unchanged=True,
            frozen_sha256=initial_frozen,
            parking_parent_verified=True,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL_VERSION,
            backward_initialization=copy.deepcopy(tr_v17['backward_initialization']),
            backward_residual=tr_v17['backward_residual'],
            parent_sha256=a.root_v12_sha,
            source_sha256=a.source_sha,
            steering_recalibration_training=sub_receipt,
        )
        validate_steering_recalibration_receipt(model, travel_receipt, sub_receipt)

        ckpt_name = 'checkpoint-warm-steering-v18.pt'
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
                seed=v17_saved['seed'],
                updates=updates,
                parent_sha256=a.root_v12_sha,
                parent_v17_sha256=a.parent_v17_sha,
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
