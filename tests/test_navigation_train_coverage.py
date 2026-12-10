import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from valorant_lab.navigation.direct_correction import correction_cuts
from valorant_lab.navigation.observation import NOOP

spec = importlib.util.spec_from_file_location('train_coverage',
    Path(__file__).parents[1]/'scripts/prepare_navigation_coverage.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixtures():
    nodes, segments = {}, []
    for i in range(4):
        a, b = f'a{i}', f'b{i}'
        nodes[a], nodes[b] = np.array([i*10., 0]), np.array([i*10., 10.])
        segments.append([a, b])
    return (dict(split='train', tasks=[dict(split='train')],
        spatial_strata=[[.18, .32], [.44, .58]], segments=segments),
        SimpleNamespace(nodes=nodes, static=SimpleNamespace(contains=lambda p: True)))


def test_balanced_fresh_tasks_keep_train_bands_and_real_control_events():
    original, graph = fixtures()
    panel = module.make_panel(original, graph, seed=628038, namespace='r38')
    assert panel == module.make_panel(original, graph, seed=628038, namespace='r38')
    assert len(panel['tasks']) == len({t['group_id'] for t in panel['tasks']}) == 48
    assert set(Counter(t['family'] for t in panel['tasks']).values()) == {8}
    assert len({tuple(t['start']) for t in panel['tasks']}) == 48
    for point in panel['sampling_provenance']:
        low, high = original['spatial_strata'][point['band']]
        assert low <= point['fraction'] <= high and abs(point['lateral']) <= .22
    for task in panel['tasks']:
        assert task['split'] == 'train' and task['max_sim_seconds'] == 25
        if task['family'] == 'midroute-goal-change':
            assert [e['kind'] for e in task['events']] == ['pause', 'goal']
        if task['family'] == 'real-action-deviation':
            assert [e['kind'] for e in task['events']] == ['takeover', 'resume']


def test_disallowed_splits_or_bands_and_unbounded_generation_are_rejected():
    original, graph = fixtures()
    for change in ({'split': 'dev'}, {'tasks': [{'split': 'validation'}]},
                   {'spatial_strata': [[.65, .73]]}):
        with pytest.raises(ValueError):
            module.make_panel({**original, **change}, graph, seed=628038, namespace='r38')
    with pytest.raises(ValueError):
        module.make_panel(original, graph, seed=628038, namespace='r38', per_family=9)


def test_actual_premature_stop_does_not_need_or_invent_teacher_alignment():
    rows = [dict(action=list(NOOP), phase=2,
        pose=dict(x=0., z=0., valid=True), goal=dict(x=2., z=0.)) for _ in range(12)]
    assert correction_cuts({'split': 'train'}, rows, []) == [('premature-stop', 10)]
    rows[5]['action'] = [1, 0, 0, 4, 4, 0, 0, 0]
    assert correction_cuts({'split': 'train'}, rows, []) == []
