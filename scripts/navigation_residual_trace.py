"""Read-only head counterfactuals on actual TRAIN rollouts; no expert labels."""
import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for key in ('root', 'output', 'panel', 'checkpoint', 'parent', 'region'):
        p.add_argument('--' + key, type=Path, required=True)
    for key in ('model-sha', 'parent-sha', 'region-sha'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--seconds', type=int, default=240)
    a = p.parse_args()
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    from valorant_lab.cloud import graphics_check, gpu_display
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.localization_region import load_region
    from valorant_lab.navigation.nonbackward_probe import apply_probe, VERSION
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.parking import PARKING_LOGIT
    from valorant_lab.navigation.planning import CorridorGraph

    panel = json.loads(a.panel.read_text())
    if not 1 <= len(panel['tasks']) <= 2 or any(t['split'] != 'train' for t in panel['tasks']):
        raise ValueError('At most two fixed TRAIN diagnostic tasks')
    a.output.mkdir(parents=True, exist_ok=False)
    model = load_direct_policy(a.checkpoint, a.model_sha, 'cuda')
    parent = load_direct_policy(a.parent, a.parent_sha, 'cpu')
    # Counterfactual decoding is only valid if every inherited tensor is equal.
    state = model.state_dict()
    if set(state) - set(parent.state_dict()) != {k for k in state if k.startswith('state_action_residual.')}:
        raise ValueError('Unexpected parent/candidate keys')
    if any(not torch.equal(v, state[k].cpu()) for k, v in parent.state_dict().items()):
        raise ValueError('Cannot infer parent from unequal frozen features')
    del parent
    model = apply_probe(model, VERSION)

    class Probe:
        def __init__(self):
            self.rows = []
            self.z = self.output = self.features = None

        def fusion(self, module, args, output):
            self.z = output.detach()

        def completed(self, module, args, output):
            self.features = args[2].detach()
            self.output = output

        def decode(self, disabled=()):
            chosen, conditions, values = [], [], []
            for j, head in enumerate(model.heads):
                f = torch.cat([self.z, *conditions], -1)
                value = head(f)
                if j in (2, 3):
                    value = value + model.backward_residual(j, f, chosen[0])
                if j not in disabled:
                    value = value + model.state_action_residual(j, f, forward_choice=chosen[0] if chosen else None)
                choice = value.argmax(-1)
                values.append(value)
                chosen.append(choice)
                conditions.append(model.condition[j](choice))
            action = torch.tensor(NOOP, device='cuda').expand(1, 8).clone()
            action[:, :4] = torch.stack(chosen, -1)
            if (model.parking(self.features[..., 2] * 25) >= PARKING_LOGIT).item():
                action[:] = torch.tensor(NOOP, device='cuda')
            return action[0].tolist(), values

        def observe(self, obs, features, actual, *, valid, label_valid):
            if label_valid:
                raise ValueError('Model audit may not generate expert labels')
            if not valid:
                self.rows.append(dict(frame=obs.frame_id, valid=False))
                return
            if self.output is None or not np.allclose(self.features[0, 0].cpu().numpy(), features, atol=1e-7):
                raise ValueError('Audit observation/model call mismatch')
            with torch.inference_mode():
                decoded, values = self.decode()
                if decoded != self.output.actions[0, 0].tolist() or any(
                    not torch.allclose(x, y[:, 0], atol=1e-5, rtol=1e-5)
                    for x, y in zip(values, self.output.logits)
                ):
                    raise ValueError('Counterfactual decoder differs from real model')
                variants = {name: self.decode(disabled)[0] for name, disabled in (
                    ('parent', (0, 1, 2, 3)), ('no_forward_residual', (0,)),
                    ('no_mode_residual', (2,)), ('no_yaw_residual', (3,)))}
                self.rows.append(dict(frame=obs.frame_id, valid=True, distance=float(features[2] * 25),
                    features=features.tolist(), actual_previous=list(obs.previous_action), actual_executed=list(actual),
                    predicted=decoded, counterfactual=variants,
                    candidate_logits=[v[0].tolist() for v in values],
                    parent_logits=[v[0].tolist() for v in self.decode((0, 1, 2, 3))[1]],
                    observation_aligned=True, expert=False))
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
                    (a.output / (case['id'] + '-heads.json')).write_text(json.dumps(probe.rows))
                executed = json.loads((a.output / case['id'] / 'actor.json').read_text())
                if len(executed) != len(probe.rows):
                    raise ValueError('Actual control history is incomplete')
                for audit, fact in zip(probe.rows, executed):
                    if audit['frame'] != fact['frame']:
                        raise ValueError('Control history frame mismatch')
                    audit.update(phase=fact['phase'], owner=fact['owner'],
                        prediction_was_executed=bool(audit.get('valid') and fact['phase'] == 2
                            and fact['owner'] == 'navigation' and audit['predicted'] == fact['action']))
                (a.output / (case['id'] + '-controlled-heads.json')).write_text(json.dumps(probe.rows))
                result['audited_calls'] = sum(bool(r['valid']) for r in probe.rows)
                results.append(result)
    (a.output / 'summary.json').write_text(json.dumps(dict(status='complete', episodes=results,
        source='actual unsupervised train rollout', no_updates=True, no_counterfactual_execution=True,
        inherited_tensors_identical=True, parent_sha256=a.parent_sha, model_sha256=a.model_sha,
        seconds=time.monotonic() - began), indent=2))


if __name__ == '__main__':
    main()
