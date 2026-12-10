import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('goal_contrast_prepare',Path(__file__).parents[1]/'scripts/prepare_navigation_goal_contrasts.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_same_start_view_three_goals_are_train_only_and_keep_source_group():
    rows=[dict(id=f'train-{i:03d}',split='train',group_id=f'g-{i}',family=f'branch-{i%4}',
        start=[i,0,0],goal=[i,5],yaw=10) for i in range(12)]
    rows[11]['goal']=[0,-5]
    graph=SimpleNamespace(static=SimpleNamespace(contains=lambda p:True))
    p=module.make_panel({'split':'train','tasks':rows},graph)
    assert len(p['tasks'])==96
    for offset in range(0,96,3):
        a,b,c=p['tasks'][offset:offset+3]
        assert a['start']==b['start']==c['start'] and a['yaw']==b['yaw']==c['yaw']
        assert a['seed']==b['seed']==c['seed'] and len({tuple(x['goal']) for x in (a,b,c)})==3
        assert a['group_id']==b['group_id']==c['group_id']
        assert all(x['split']=='train' and 'events' not in x for x in (a,b,c))
    rows[0]['split']='dev'
    with pytest.raises(ValueError,match='Only train'):module.make_panel({'split':'train','tasks':rows},graph)
