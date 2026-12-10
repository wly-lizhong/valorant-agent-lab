"""Actual TRAIN failure inputs versus frozen expert representations. No updates."""
import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'output', 'panel', 'checkpoint', 'parent', 'region', 'representations', 'manifest'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('model-sha', 'parent-sha', 'region-sha', 'representations-sha', 'manifest-sha'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--seconds', type=int, default=240)
    a = p.parse_args()
    import cv2
    import numpy as np
    import torch
    from valorant_lab.cloud import graphics_check, gpu_display
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.localization_region import load_region
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.parking import PARKING_LOGIT
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.reference_retention import base_digest, decode

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    panel = json.loads(a.panel.read_text())
    if not 1 <= len(panel['tasks']) <= 4 or any(t['split'] != 'train' for t in panel['tasks']):
        raise ValueError('At most four fixed TRAIN diagnostics')
    if file_sha(a.manifest) != a.manifest_sha or file_sha(a.representations) != a.representations_sha:
        raise ValueError('Wrong frozen TRAIN representation identity')
    manifest = json.loads(a.manifest.read_text())
    with np.load(a.representations, allow_pickle=False) as z:
        train = {k: z[k] for k in z.files}
    if len(train['fusion']) != 17237 or not np.isfinite(train['fusion']).all():
        raise ValueError('Wrong expert representation corpus')
    model = load_direct_policy(a.checkpoint, a.model_sha, 'cuda').requires_grad_(False).eval()
    parent = load_direct_policy(a.parent, a.parent_sha, 'cuda').requires_grad_(False).eval()
    if base_digest(model) != base_digest(parent):
        raise ValueError('Same-feature comparison needs exactly equal inherited tensors')
    scale = train['fusion'].std(0).clip(.05)
    normalized = train['fusion'] / scale
    a.output.mkdir(parents=True, exist_ok=False)

    class Probe:
        def __init__(self):
            self.rows = []
            self.vectors = []
            self.z = self.output = self.features = None

        def fusion(self, module, args, out):
            self.z = out.detach()

        def completed(self, module, args, out):
            self.features = args[2].detach()
            self.output = out

        def observe(self, obs, features, actual, *, valid, label_valid):
            if label_valid:
                raise ValueError('Autonomous predictions must never be expert labels')
            if not valid:
                self.rows.append(dict(frame=obs.frame_id, valid=False))
                self.vectors.append(np.zeros(256, np.float32))
                return
            if self.output is None or not np.allclose(self.features[0, 0].cpu().numpy(), features, atol=1e-7):
                raise ValueError('Observation/model mismatch')
            with torch.inference_mode():
                logits, prediction = decode(model, self.z)
                base_logits, baseline = decode(parent, self.z)
                parked = bool((model.parking(self.features[..., 2] * 25) >= PARKING_LOGIT).item())
                if parked:
                    prediction[:] = torch.tensor(NOOP[:4], device='cuda')
                    baseline[:] = torch.tensor(NOOP[:4], device='cuda')
                if not torch.equal(prediction[0], self.output.actions[0, 0, :4]) or any(
                        not torch.allclose(x, y[:, 0], atol=1e-5, rtol=1e-5)
                        for x, y in zip(logits, self.output.logits)):
                    raise ValueError('Shadow decode differs from real policy')
                self.rows.append(dict(frame=obs.frame_id, valid=True, features=features.tolist(),
                    distance=float(features[2] * 25), previous=list(obs.previous_action), actual=list(actual),
                    predicted=prediction[0].tolist(), parent=baseline[0].tolist(), parked=parked,
                    logits=[v[0].tolist() for v in logits], parent_logits=[v[0].tolist() for v in base_logits],
                    expert=False))
                self.vectors.append(self.z[0].cpu().numpy().copy())
            self.output = None

    graph = CorridorGraph(a.root / 'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    region = load_region(a.region, a.region_sha, graph=graph)
    results = []
    began = time.monotonic()
    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display)
        os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
        with ValorantNavigationEnv(a.root / 'configs/navigation_lotus_v1.json', root=a.root) as env:
            for case in panel['tasks']:
                probe = Probe()
                hooks = [model.fusion.register_forward_hook(probe.fusion), model.register_forward_hook(probe.completed)]
                try:
                    result = run_episode(env, a.root, graph, case, a.output / case['id'], began + a.seconds,
                        model=model, device='cuda', localization_region=region, observation_probe=probe)
                finally:
                    for hook in hooks:
                        hook.remove()
                    (a.output / (case['id'] + '-raw.json')).write_text(json.dumps(probe.rows))
                facts = json.loads((a.output / case['id'] / 'actor.json').read_text())
                if len(facts) != len(probe.rows):
                    raise ValueError('Missing actual control history')
                for row, fact in zip(probe.rows, facts):
                    if row['frame'] != fact['frame']:
                        raise ValueError('Misaligned control history')
                    row['owned'] = bool(row['valid'] and fact['phase'] == 2 and fact['owner'] == 'navigation'
                        and row['predicted'] == list(fact['action'][:4]))
                owned = [i for i, row in enumerate(probe.rows) if row['owned']]
                conditions = dict(first=lambda r: True, first_changed=lambda r: r['predicted'] != r['parent'],
                    first_near=lambda r: .5 < r['distance'] < 1.2,
                    first_near_idle=lambda r: .5 < r['distance'] < 1.2 and r['predicted'][0:2] == [0, 0] and r['predicted'][3] == 4)
                chosen = {name: next((i for i in owned if test(probe.rows[i])), None) for name, test in conditions.items()}
                chosen['last'] = owned[-1] if owned else None
                queries = {}
                for name, i in chosen.items():
                    if i is None:
                        queries[name] = None
                        continue
                    row = probe.rows[i]
                    distance = ((normalized - probe.vectors[i] / scale) ** 2).mean(1)
                    nearest = np.argsort(distance)[:5]
                    queries[name] = dict(index=i, observation=row, neighbours=[dict(
                        episode=manifest['episodes'][int(train['episode'][j])]['id'], frame=int(train['frame'][j]),
                        standardized_feature_mse=float(distance[j]), goal_distance=float(train['goals'][j, 2]*25),
                        goal_features=train['goals'][j].tolist(), previous=train['previous'][j].tolist(),
                        label=train['label'][j].tolist(), parent=train['parent'][j].tolist(),
                        candidate=train['candidate'][j].tolist()) for j in nearest])
                result['queries'] = queries
                result['owned_calls'] = len(owned)
                result['changed_calls'] = sum(probe.rows[i]['predicted'] != probe.rows[i]['parent'] for i in owned)
                (a.output / (case['id'] + '-controlled.json')).write_text(json.dumps(probe.rows))
                np.savez_compressed(a.output / (case['id'] + '-fusion.npz'), fusion=np.stack(probe.vectors))
                results.append(result)
    result = dict(status='complete', learning_updates=0, episodes=results, seconds=time.monotonic()-began,
        model_sha256=a.model_sha, parent_sha256=a.parent_sha, manifest_sha256=a.manifest_sha,
        representation_sha256=a.representations_sha, expert_labels_added=0,
        limitation='Neighbours are diagnostic similarity only, not equivalent states or causal expert labels; parent shadows never execute')
    (a.output / 'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
