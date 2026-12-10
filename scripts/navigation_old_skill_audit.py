"""Bounded train-only regression audit; no optimizer, actions or pseudo-labels."""
import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'run', 'manifest', 'feature-cache', 'cache-source', 'models',
                 'selection', 'traces', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seconds', type=int, default=240)
    p.add_argument('--factor-diagnostic', action='store_true',
                   help='Fixed parent/adapted fusion-head decomposition, train-only; no checkpoint output')
    a = p.parse_args()
    if a.output.exists() or not 1 <= a.seconds <= 300:
        raise ValueError('Fresh bounded audit required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset, file_sha
    from valorant_lab.navigation.training import reuse_features, atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.parking import PARKING_LOGIT

    started = time.monotonic()
    torch.set_num_threads(4)
    a.output.mkdir()
    data = NavigationDataset(a.manifest, cache_mib=0)
    if any(e['split'] != 'train' for e in data.manifest['episodes']):
        raise ValueError('Train-only diagnostic')
    ids = json.loads(a.selection.read_text())
    known = {e['id']: i for i, e in enumerate(data.episodes)}
    if not 1 <= len(ids) <= 32 or len(set(ids)) != len(ids) or not set(ids) <= known.keys():
        raise ValueError('Explicit unique train selection required')
    fit = json.loads((a.run / 'fit/frozen-inputs.json').read_text())
    result_fit = json.loads((a.run / 'fit/result.json').read_text())
    plan = json.loads((a.run / 'fit/batch-plan.json').read_text())
    if hashlib.sha256(json.dumps(plan).encode()).hexdigest() != fit['batch_plan_sha256']:
        raise ValueError('Plan identity mismatch')
    if file_sha(a.manifest) != fit['manifest_sha256']:
        raise ValueError('Manifest identity mismatch')
    plan = plan[:result_fit['updates']]
    masks, seen, labels = {}, {}, {}
    for i, e in enumerate(data.episodes):
        with np.load(a.manifest.parent / e['file'], allow_pickle=False) as z:
            mask = z['expert'] & z['valid']
            if int(mask.sum()) != e['expert_frames'] or np.any(z['expert'] & (z['phase'] != 2)):
                raise ValueError('Expert mask changed')
            if not np.array_equal(z['previous_actions'][1:], z['actions'][:-1]):
                raise ValueError('Actual history mismatch')
            masks[i], labels[i] = mask, np.array(z['actions'])
            seen[i] = np.zeros(len(mask), np.int64)
    for batch in plan:
        for i, lo, hi in batch:
            if not 0 <= lo < hi <= len(seen[i]):
                raise ValueError('Invalid frozen window')
            seen[i][lo:hi] += masks[i][lo:hi]
    if sum(int(x.sum()) for x in seen.values()) != result_fit['raw_expert_presentations']:
        raise ValueError('Presentation count mismatch')
    coverage = [dict(id=e['id'], group=e['group_id'], expert_frames=int(masks[i].sum()),
                     unique_presented=int((seen[i] > 0).sum()),
                     total_presentations=int(seen[i].sum())) for i, e in enumerate(data.episodes)]
    atomic_json(a.output / 'coverage.json', coverage)

    cfg = json.loads(a.models.read_text())
    models = {name: load_direct_policy(Path(q['path']), q['sha256'], 'cuda').requires_grad_(False).eval()
              for name, q in cfg.items()}
    if not 1 <= len(models) <= 3:
        raise ValueError('Bounded model count')
    if a.factor_diagnostic:
        if set(models) != {'parent', 'adapted'}:
            raise ValueError('Factor diagnostic requires exactly parent and adapted sources')
        from valorant_lab.navigation.condition_factor import diagnostic_factors
        models = diagnostic_factors(models['parent'], models['adapted'])
    features = reuse_features(next(iter(models.values())), data, a.feature_cache, a.cache_source, a.root)
    episodes, details = [], []
    with torch.inference_mode():
        for eid in ids:
            if time.monotonic() - started > a.seconds:
                raise TimeoutError('Train audit budget')
            i = known[eid]
            d = data.episode(i)
            states = {name: None for name in models}
            outputs = {name: [] for name in models}
            parking = {name: [] for name in models}
            for lo in range(0, len(d['actions']), 40):
                hi = min(lo + 40, len(d['actions']))
                def tensor(v):
                    return torch.from_numpy(np.array(v, copy=True)).to('cuda')[None]
                x = tensor(features[i][lo:hi]).float()
                mm = tensor(d['minimap'][lo:hi].transpose(0, 3, 1, 2))
                g = tensor(d['goals'][lo:hi]).float()
                prev = tensor(d['previous_actions'][lo:hi]).long()
                dt = tensor(d['dt'][lo:hi, None]).float()
                valid = tensor(d['valid'][lo:hi])
                for name, m in models.items():
                    out = m(x, mm, g, prev, dt, state=states[name], valid=valid, encoded=True)
                    states[name] = out.state
                    outputs[name].append(out.actions[0].cpu().numpy())
                    parking[name].append((out.parking_logits[0] >= PARKING_LOGIT).cpu().numpy())
            y, prev, mask = d['actions'], d['previous_actions'], masks[i]
            dist = d['goals'][:, 2] * 25
            groups = dict(all=mask, near=mask & (dist <= 3),
                          near_motion=mask & (dist <= 3) & (y[:, :2] != 0).any(1),
                          turn=mask & (y[:, 3] != 4),
                          transition=mask & (y[:, :4] != prev[:, :4]).any(1),
                          stop=mask & (y[:, :2] == 0).all(1) & (y[:, 3] == 4))
            row = dict(id=eid, group=d.get('group_id', data.episodes[i]['group_id']), models={},
                       presentation_groups={key: dict(frames=int(z.sum()),
                           unique=int(((seen[i] > 0) & z).sum()), total=int(seen[i][z].sum()))
                           for key, z in groups.items()})
            arrays = {name: np.concatenate(v) for name, v in outputs.items()}
            for name, pred in arrays.items():
                row['models'][name] = {key: dict(n=int(z.sum()),
                    forward_correct=int((z & (y[:, 0] == pred[:, 0])).sum()),
                    yaw_correct=int((z & (y[:, 3] == pred[:, 3])).sum()),
                    joint_correct=int((z & (y[:, :4] == pred[:, :4]).all(1)).sum()),
                    false_stop=int((z & (y[:, :2] != 0).any(1) &
                                    (pred[:, :2] == 0).all(1) & (pred[:, 3] == 4)).sum()))
                    for key, z in groups.items()}
            parks = {name: np.concatenate(v) for name, v in parking.items()}
            rows = []
            for j in np.flatnonzero(mask):
                rows.append(dict(frame=int(j), label=y[j].tolist(), previous=prev[j].tolist(),
                    visible_distance_m=float(dist[j]), presentations=int(seen[i][j]),
                    models={name: dict(action=pred[j].tolist(), learned_parking=bool(parks[name][j]))
                            for name, pred in arrays.items()}))
            details.append(dict(id=eid, rows=rows))
            episodes.append(row)

    trace_spec = json.loads(a.traces.read_text())
    if len(trace_spec) > 8:
        raise ValueError('Bounded recorded traces')
    traces = []
    for spec in trace_spec:
        actor_path, diagnostics_path = Path(spec['actor']), Path(spec['diagnostics'])
        actor = json.loads(actor_path.read_text())
        diag = json.loads(diagnostics_path.read_text())
        if len(actor) != len(diag):
            raise ValueError('Observation/diagnostic count differs')
        events, previous, back, actual_count = [], None, 0, 0
        for j, (r, q) in enumerate(zip(actor, diag)):
            action = r['action']
            execution = r['execution']
            ticks = execution['ticks']
            if execution['to_tick'] - execution['from_tick'] != 3 or len(ticks) != 3:
                raise ValueError('Trace not full lockstep; cannot infer actual category')
            if any(t['action'] != action for t in ticks):
                raise ValueError('Command/execution difference must be diagnosed separately')
            if j and r['actual_previous_action'] != actor[j - 1]['action']:
                raise ValueError('Trace actual previous-action mismatch')
            actual_count += len(ticks)
            back += int(action[0] == 2)
            key = action[:3]
            if key != previous:
                pose, goal = r['pose'], r['goal']
                events.append(dict(frame=j, action=action, visible_distance_m=float(
                    ((goal['x'] - pose['x']) ** 2 + (goal['z'] - pose['z']) ** 2) ** .5),
                    after_time=q['time'], after_position=q['position']))
                previous = key
        traces.append(dict(id=spec['id'], model=spec['model'], frames=len(actor),
            backward_frames=back, verified_actual_ticks=actual_count, motion_events=events,
            actor_sha256=file_sha(actor_path), diagnostics_sha256=file_sha(diagnostics_path)))
    if any(file_sha(Path(q['path'])) != q['sha256'] for q in cfg.values()):
        raise ValueError('Model file changed during audit')
    summary = dict(status='complete', optimizer_updates=0, engine_episodes=0,
        manifest_sha256=file_sha(a.manifest), model_identities=cfg, source_fit=str(a.run.name),
        selection_sha256=file_sha(a.selection), batch_plan_sha256=fit['batch_plan_sha256'],
        total_unique_presented=sum(q['unique_presented'] for q in coverage),
        completely_unseen_episodes=[q['id'] for q in coverage if q['unique_presented'] == 0],
        episodes=episodes, traces=traces, seconds=time.monotonic() - started,
        diagnostic_factors=(dict(variants=list(models), source_keys=list(cfg),
            changed_blocks=['fusion.', 'heads.'], checkpoint_exported=False,
            promotion_allowed=False) if a.factor_diagnostic else None),
        limitation='Expert-history predictions and recorded execution only; no new autonomous score.')
    atomic_json(a.output / 'details.json', details)
    atomic_json(a.output / 'result.json', summary)
    print(json.dumps(dict(status='complete', episodes=len(episodes), seconds=summary['seconds'])))


if __name__ == '__main__':
    main()
