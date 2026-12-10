"""Observe frozen greedy gameplay and inspect alternative joint probabilities.

Alternatives are never executed or admitted as labels. Complete original frames
stay on the server. Public features are logged separately from scoring truth.
"""
import argparse
import json
import os
import time
from pathlib import Path
from contextlib import nullcontext


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'panel', 'checkpoint', 'output', 'reference'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--model-sha', required=True)
    p.add_argument('--seconds', type=int, default=360)
    a = p.parse_args()
    if a.output.exists() or not 0 < a.seconds <= 400:
        raise ValueError('Fresh bounded diagnostic required')
    import torch
    import numpy as np
    import cv2
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check, gpu_display
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.joint_diagnostic import enumerate_joint
    from valorant_lab.navigation.policy import sha256
    cv2.setNumThreads(1); torch.set_num_threads(4)
    model = load_direct_policy(a.checkpoint, a.model_sha, 'cuda')
    assert model.schema == 'navigation-direct-goal-v1'
    panel = json.loads(a.panel.read_text()); assert panel['split'] == 'dev'
    ids = ('dev-000', 'dev-001', 'dev-006', 'dev-008', 'dev-011', 'dev-013')
    cases = [c for c in panel['tasks'] if c['id'] in ids]; assert len(cases) == 6
    a.output.mkdir(); began = time.monotonic(); rows = []; all_results = []

    class ObservedModel:
        conditioning = model.conditioning
        def __call__(self, rgb, minimap, goals, previous, dt, **kwargs):
            captured = []
            hook = model.fusion.register_forward_hook(lambda module, args, out: captured.append(out))
            try:
                output = model(rgb, minimap, goals, previous, dt, **kwargs)
            finally:
                hook.remove()
            assert rgb.shape[:2] == (1, 1) and len(captured) == 1
            choices, scores, conditionals = enumerate_joint(model.heads, model.condition, captured[0])
            greedy = output.actions[0, 0, :4]
            gi = torch.nonzero((choices == greedy).all(-1)).item()
            best = scores[0].argmax().item()
            for j, value in enumerate(conditionals):
                assert torch.allclose(value[0, gi], output.logits[j][0, 0], atol=2e-5, rtol=1e-5)
            top_scores, top_indices = scores[0].topk(3)
            rows.append(dict(index=len(rows), features=goals[0, 0].cpu().tolist(),
                previous=previous[0, 0].cpu().tolist(), greedy=greedy.cpu().tolist(),
                greedy_logp=float(scores[0, gi]), joint=choices[best].cpu().tolist(),
                joint_logp=float(scores[0, best]),
                greedy_head_probabilities=[v[0, 0].softmax(-1).cpu().tolist() for v in output.logits],
                top3=[dict(action=choices[i].cpu().tolist(), logp=float(v)) for i, v in zip(top_indices, top_scores)]))
            return output

    graph = CorridorGraph(a.root / 'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display); os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
        with ValorantNavigationEnv(a.root / 'configs/navigation_lotus_v1.json', root=a.root) as env:
            for case in cases:
                rows.clear(); dest = a.output / case['id']
                result = run_episode(env, a.root, graph, case, dest, began+a.seconds,
                                     model=ObservedModel(), device='cuda', collect=True)
                actor = json.loads((dest/'actor.json').read_text())
                valid = [r for r in actor if r['pose']['valid']]
                assert len(valid) == len(rows)
                for row, fact in zip(rows, valid):
                    row.update(frame=fact['frame'], phase=fact['phase'], executed=fact['action'])
                (dest/'probabilities.json').write_text(json.dumps(rows))
                prior = json.loads((a.reference/case['id']/'actor.json').read_text())
                action_equal = len(prior)==len(actor) and all(x['action']==y['action'] for x,y in zip(prior,actor))
                # Instrumentation must not alter the actual greedy trajectory.
                if not action_equal:
                    raise ValueError('Diagnostic gameplay differs from frozen reference; inspect first mismatch')
                different = [r for r in rows if r['greedy'] != r['joint']]
                far_noop = [r for r in rows if r['features'][2]*25 > .8 and r['greedy'][0:2]==[0,0] and r['greedy'][3]==4 and r['phase']==2]
                changed_far = [r for r in far_noop if r['joint'][0:2]!=[0,0] or r['joint'][3]!=4]
                summary = dict(id=case['id'], strict_success=result['strict_success'],
                    reason=result['reason'], reference_action_exact=action_equal, frames=len(rows),
                    different=len(different), far_noop=len(far_noop), changed_far_noop=len(changed_far),
                    selected_examples=(different[:2]+far_noop[:2]+far_noop[-2:]),
                    total_turn=result['total_absolute_turn_degrees'], reversals=result['turn_reversals'])
                all_results.append(summary)
                (a.output/'progress.json').write_text(json.dumps(dict(completed=len(all_results))))
    out=dict(status='complete',schema='navigation-joint-probe-v1',learning_updates=0,alternative_actions_executed=0,
        model_sha256=sha256(a.checkpoint),panel_sha256=sha256(a.panel),results=all_results,
        elapsed_seconds=time.monotonic()-began,limitation='Distribution diagnosis, not improved gameplay')
    (a.output/'result.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(dict(status='complete',cases=len(all_results),seconds=out['elapsed_seconds'])))


if __name__ == '__main__':
    main()
