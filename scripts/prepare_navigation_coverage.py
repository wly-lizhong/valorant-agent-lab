"""Bounded fresh train tasks, without reading development or confirmation tasks.

Unlike the original eight-case r07 diagnostic, this balances all six task
families and both pre-existing train bands. Coordinates are reset/goal metadata,
never an alternative source of runtime actor self-position.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from valorant_lab.navigation.data import file_sha
from valorant_lab.navigation.planning import CorridorGraph


def make_panel(original, graph, *, seed, namespace, per_family=8):
    if original['split'] != 'train' or any(t['split'] != 'train' for t in original['tasks']):
        raise ValueError('Only original train strata may be extended')
    bands = original['spatial_strata']
    segments = original['segments']
    if bands != [[.18, .32], [.44, .58]] or len(segments) != 4:
        raise ValueError('Unregistered spatial stratum')
    if not 1 <= per_family <= 8 or not re.fullmatch(r'r[0-9]+', namespace) or seed < 0:
        raise ValueError('Bounded count, explicit seed and new round namespace required')
    rng = np.random.default_rng(seed)
    tasks, provenance = [], []

    def point(segment, band, task_id, role):
        u, v = [graph.nodes[n] for n in segments[segment]]
        normal = np.array([-(v-u)[1], (v-u)[0]]) / np.linalg.norm(v-u)
        for _ in range(30):
            fraction = float(rng.uniform(*bands[band]))
            lateral = float(rng.uniform(-.22, .22))
            q = u + fraction * (v-u) + normal * lateral
            if graph.static.contains(q):
                provenance.append(dict(task_id=task_id, role=role, segment=segment,
                    band=band, fraction=fraction, lateral=lateral, point=q.tolist()))
                return q.tolist()
        raise ValueError('No valid point; do not widen the frozen training bands')

    for repeat in range(per_family):
        for family_index in range(6):
            index = len(tasks)
            task_id = f'fresh-{namespace}-{index:03d}'
            segment = family_index if family_index < 4 else (repeat + family_index) % 4
            band = repeat % 2
            target = (segment + 1 + (repeat // 2) % 3) % 4
            start = point(segment, band, task_id, 'start')
            end = point(target, (repeat // 2) % 2, task_id, 'goal')
            if np.linalg.norm(np.asarray(start)-end) < 1.5:
                raise ValueError('Degenerate fresh task; never silently widen the scope')
            task = dict(id=task_id, split='train', group_id=f'train-{namespace}-source-{index:03d}',
                family=f'branch-{segment}', start=[start[0], 0., start[1]], goal=end,
                yaw=float(rng.uniform(-180, 180)), seed=seed*100+index, max_sim_seconds=25)
            if family_index == 4:
                changed = point((target+1) % 4, band, task_id, 'changed-goal')
                task.update(family='midroute-goal-change', events=[dict(step=35, kind='pause'),
                    dict(step=38, kind='goal', goal=changed)])
            elif family_index == 5:
                task.update(family='real-action-deviation', events=[
                    dict(step=30, kind='takeover', action=[0, 2, 1, 5, 4, 0, 0, 0]),
                    dict(step=37, kind='resume')])
            tasks.append(task)
    return dict(schema='continuous-navigation-panel-v1', split='train', tasks=tasks,
        spatial_strata=bands, segments=segments, sampling_provenance=provenance,
        seed=seed, sampling_version='balanced-train-coverage-v1', namespace=namespace,
        source='fresh six-family tasks inside original train bands only',
        not_independent_acceptance=True, development_or_confirmation_read=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'original', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--namespace', required=True)
    parser.add_argument('--per-family', type=int, default=8)
    args = parser.parse_args()
    graph = CorridorGraph(args.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    panel = make_panel(json.loads(args.original.read_text()), graph, seed=args.seed,
        namespace=args.namespace, per_family=args.per_family)
    panel['source_panel_sha256'] = file_sha(args.original)
    with args.output.open('x') as stream:
        json.dump(panel, stream, indent=2)
    print(json.dumps(dict(tasks=len(panel['tasks']), split='train', panel_sha256=file_sha(args.output))))
