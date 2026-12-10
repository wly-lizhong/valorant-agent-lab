"""Reference-model actual TRAIN states, without expert relabelling or updates."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from contextlib import nullcontext


def main():
    p = argparse.ArgumentParser()
    for key in ('root', 'output', 'panel', 'parent', 'region', 'candidates'):
        p.add_argument('--' + key, type=Path, required=True)
    for key in ('parent-sha', 'region-sha'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--seconds', type=int, default=400)
    a = p.parse_args()
    import numpy as np
    import torch
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    from valorant_lab.cloud import graphics_check, gpu_display
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.localization_region import load_region
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.parking import PARKING_LOGIT
    from valorant_lab.navigation.reference_retention import VERSION, ReferenceStates, base_digest, decode, owned_mask

    panel = json.loads(a.panel.read_text())
    if not 1 <= len(panel['tasks']) <= 16 or any(t['split'] != 'train' for t in panel['tasks']):
        raise ValueError('At most sixteen fixed train references')
    a.output.mkdir(parents=True, exist_ok=False)
    parent = load_direct_policy(a.parent, a.parent_sha, 'cuda')
    if parent.schema != 'navigation-direct-goal-v12':
        raise ValueError('Only the retained v12 reference')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    identity = base_digest(parent)
    graph = CorridorGraph(a.root / 'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    region = load_region(a.region, a.region_sha, graph=graph)
    began = time.monotonic()
    episodes, results = [], []

    class Capture:
        def __init__(self):
            self.rows = []

        def fusion(self, module, args, out):
            self.z = out.detach()

        def completed(self, module, args, out):
            self.out = out

        def observe(self, obs, features, actual, *, valid, label_valid):
            if label_valid:
                raise ValueError('Reference policy must never produce expert labels')
            row = dict(frame=obs.frame_id, valid=valid, previous=list(obs.previous_action), actual=list(actual),
                       public_sha=hashlib.sha256(obs.rgb.tobytes() + obs.minimap.tobytes() + features.tobytes()).hexdigest())
            if valid:
                with torch.inference_mode():
                    values, cond = decode(parent, self.z)
                    if any(not torch.allclose(v, w[:, 0], atol=1e-5, rtol=1e-5) for v, w in zip(values, self.out.logits)):
                        raise ValueError('Cached feature decode does not match actual reference')
                    row.update(fusion=self.z[0].cpu().numpy(), condition=cond[0].cpu().numpy(),
                        logits=[v[0].cpu().numpy() for v in values], predicted=self.out.actions[0, 0].tolist(),
                        parked=bool((self.out.parking_logits >= PARKING_LOGIT).item()))
            self.rows.append(row)

    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display)
        os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
        with ValorantNavigationEnv(a.root / 'configs/navigation_lotus_v1.json', root=a.root) as env:
            for case in panel['tasks']:
                capture = Capture()
                hooks = [parent.fusion.register_forward_hook(capture.fusion), parent.register_forward_hook(capture.completed)]
                try:
                    result = run_episode(env, a.root, graph, case, a.output / case['id'], began + a.seconds,
                        model=parent, device='cuda', localization_region=region, observation_probe=capture)
                finally:
                    for hook in hooks:
                        hook.remove()
                results.append(result)
                facts = json.loads((a.output / case['id'] / 'actor.json').read_text())
                if len(facts) != len(capture.rows) or any(x['frame'] != y['frame'] for x, y in zip(facts, capture.rows)):
                    raise ValueError('Actual reference ownership/frame alignment failed')
                valid = np.array([x['valid'] for x in capture.rows], bool)
                phase = np.array([x['phase'] for x in facts], np.int8)
                owner = np.array([x['owner'] == 'navigation' for x in facts], bool)
                matches = np.array([x.get('predicted') == y['action'] for x, y in zip(capture.rows, facts)], bool)
                parked = np.array([x.get('parked', False) for x in capture.rows], bool)
                eligible = owned_mask(phase, owner, matches, valid, parked)
                d = dict(fusion=np.array([x.get('fusion', np.zeros(256)) for x in capture.rows], np.float32),
                    condition=np.array([x.get('condition', [0, 0, 0, 4]) for x in capture.rows], np.int64),
                    valid=valid, phase=phase, owner_navigation=owner, actual_matches=matches, parked=parked, eligible=eligible,
                    expert=np.zeros(len(facts), bool), frame=np.array([x['frame'] for x in facts]),
                    previous=np.array([x['previous'] for x in capture.rows]), actual=np.array([x['actual'] for x in capture.rows]),
                    public_sha=np.array([x['public_sha'] for x in capture.rows]))
                for j, size in enumerate((3, 3, 3, 9)):
                    d['logits_' + str(j)] = np.array([x['logits'][j] if x['valid'] else np.zeros(size) for x in capture.rows], np.float32)
                file = a.output / case['id'] / 'reference-states.npz'
                np.savez_compressed(file, **d)
                entry = dict(id=case['id'], split=case['split'], file=str(file.relative_to(a.output)), sha256=sha(file),
                    strict_success=result['strict_success'], false_arrival=result['false_arrival'],
                    max_stall=result['longest_no_displacement_seconds'], frames=len(facts), eligible=int(eligible.sum()), expert_frames=0)
                episodes.append(entry)
                (a.output / 'progress.json').write_text(json.dumps(dict(completed=len(results), total=len(panel['tasks']), success=sum(r['strict_success'] for r in results))))
    admitted = all(e['strict_success'] and not e['false_arrival'] and e['max_stall'] <= 3 for e in episodes)
    manifest = dict(schema=VERSION, role='reference-consistency-only', train_eligible=False, parent_sha256=a.parent_sha,
        base_sha256=identity, panel_sha256=sha(a.panel), episodes=episodes, admitted=admitted,
        history='real rendered frames and actual executed prefix, inherited network frozen', learning_updates=0)
    path = a.output / 'reference-manifest.json'
    path.write_text(json.dumps(manifest, indent=2))
    audits = {}
    if admitted:
        reference = ReferenceStates(path, sha(path))
        del parent
        for name, spec in json.loads(a.candidates.read_text()).items():
            model = load_direct_policy(Path(spec['path']), spec['sha256'], 'cuda')
            model.requires_grad_(False)
            reference.bind(model)
            count = np.zeros(4, int)
            kl = 0.
            with torch.inference_mode():
                for lo in range(0, reference.count, 128):
                    ix = np.arange(lo, min(lo + 128, reference.count))
                    _, acts = decode(model, torch.as_tensor(reference.data['fusion'][ix], device='cuda'))
                    count += (acts.cpu().numpy() != reference.data['condition'][ix]).sum(0)
                    kl += float(reference.loss(ix, 'cuda')) * len(ix)
            audits[name] = dict(states=reference.count, wrong_heads=count.tolist(), kl=kl / reference.count, model_sha256=spec['sha256'])
            del model
    if base_digest(load_direct_policy(a.parent, a.parent_sha, 'cpu')) != identity:
        raise ValueError('Parent mutated')
    (a.output / 'result.json').write_text(json.dumps(dict(status='complete', admitted=admitted, manifest_sha256=sha(path),
        entries=episodes, candidate_audits=audits, learning_updates=0, seconds=time.monotonic() - began), indent=2))


if __name__ == '__main__':
    main()
