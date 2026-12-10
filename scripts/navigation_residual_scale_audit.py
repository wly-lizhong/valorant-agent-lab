"""Train-only scale check of a zero-initialized residual; no updates or actions."""
import argparse
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('root', 'models', 'manifest', 'feature-cache', 'cache-source', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Fresh scale-audit output required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset, file_sha
    from valorant_lab.navigation.training import reuse_features, atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    start = time.monotonic(); torch.set_num_threads(4)
    cfg = json.loads(a.models.read_text())
    if set(cfg) != {'parent', 'candidate'}:
        raise ValueError('One retained parent and one residual candidate required')
    models = {n: load_direct_policy(Path(q['path']), q['sha256'], 'cuda').requires_grad_(False)
              for n, q in cfg.items()}
    if models['parent'].schema != 'navigation-direct-goal-v12' or models['candidate'].schema != 'navigation-direct-goal-v16':
        raise ValueError('Explicit residual scale comparison required')
    for name, value in models['parent'].state_dict().items():
        if not torch.equal(value, models['candidate'].state_dict()[name]):
            raise ValueError('Parent base changed; logit difference is not an isolated residual')
    data = NavigationDataset(a.manifest, cache_mib=0)
    if any(e['split'] != 'train' for e in data.episodes):
        raise ValueError('Train-only scale diagnostic')
    selected = [i for i, e in enumerate(data.episodes) if e['id'].startswith('correction-r56collection-')]
    if len(selected) != 2:
        raise ValueError('Expected the two admitted transition episodes')
    features = reuse_features(models['parent'], data, a.feature_cache, a.cache_source, a.root)
    rows = []
    with torch.inference_mode():
        for i in selected:
            d = data.episode(i); states = {n: None for n in models}
            chosen = set(np.flatnonzero(d['expert'] & d['valid'])[:5].tolist())
            for lo in range(0, max(chosen) + 1, 40):
                if time.monotonic() - start > 90:
                    raise TimeoutError('Scale audit budget')
                hi = min(lo + 40, max(chosen) + 1)
                tensor = lambda v: torch.from_numpy(np.array(v, copy=True)).to('cuda')[None]
                args = (tensor(features[i][lo:hi]).float(), tensor(d['minimap'][lo:hi].transpose(0, 3, 1, 2)),
                        tensor(d['goals'][lo:hi]).float(), tensor(d['previous_actions'][lo:hi]).long(),
                        tensor(d['dt'][lo:hi, None]).float())
                outputs = {}
                for name, model in models.items():
                    model.train()
                    out = model(*args, state=states[name], valid=tensor(d['valid'][lo:hi]), encoded=True,
                                labels=tensor(d['actions'][lo:hi]).long(), travel_training=True)
                    outputs[name] = out; states[name] = out.state
                if not all(torch.equal(v, w) for v, w in zip(states['parent'], states['candidate'])):
                    raise ValueError('Residual unexpectedly changed actual-prefix memory')
                for frame in sorted(chosen.intersection(range(lo, hi))):
                    for head in (0, 2, 3):
                        label = int(d['actions'][frame, head])
                        source = outputs['parent'].logits[head][0, frame-lo]
                        dest = outputs['candidate'].logits[head][0, frame-lo]
                        def margin(v):
                            other = v.clone(); other[label] = -torch.inf
                            return float(v[label] - other.max())
                        rows.append(dict(episode=data.episodes[i]['id'], frame=frame, head=head, label=label,
                            parent_margin=margin(source), candidate_margin=margin(dest),
                            residual_max_abs=float((dest-source).abs().max())))
    target = [q for q in rows if q['parent_margin'] < 0]
    required = float(np.median([-q['parent_margin'] for q in target]))
    achieved = float(np.median([q['residual_max_abs'] for q in target]))
    result = dict(status='complete', optimizer_updates=0, engine_episodes=0, parent_tensors_unchanged=True,
        source_models=cfg, manifest_sha256=file_sha(a.manifest), rows=rows,
        median_parent_wrong_margin=required, median_residual_max_abs=achieved,
        scale_limited_hypothesis=required > 5 * achieved, seconds=time.monotonic()-start,
        limitation='Teacher-conditioned current heads on train prefixes; insufficient scale does not prove a higher rate will preserve skills.')
    atomic_json(a.output, result)
    print(json.dumps({k: result[k] for k in ('status', 'median_parent_wrong_margin', 'median_residual_max_abs', 'scale_limited_hypothesis', 'seconds')}))


if __name__ == '__main__':
    main()
