import importlib.util
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('local_goals',Path(__file__).parents[1]/'scripts/prepare_navigation_local_goals.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def inputs():
    rows=[dict(id=f'train-{i}',split='train',group_id=f'source-{i}',family=f'branch-{i%4}') for i in range(16)]
    nodes={};segments=[]
    for i in range(4):
        nodes[f'a{i}']=np.array([i*20.,0.]);nodes[f'b{i}']=np.array([i*20.+10,0.]);segments.append([f'a{i}',f'b{i}'])
    graph=SimpleNamespace(nodes=nodes,static=SimpleNamespace(contains=lambda p:True,segment_clear=lambda a,b:True))
    return dict(split='train',tasks=rows,segments=segments,spatial_strata=[[.18,.32],[.44,.58]]),graph


def test_local_goals_keep_train_strata_direction_and_real_teacher_requirement():
    source,graph=inputs();panel=module.make_panel(source,graph)
    assert len(panel['tasks'])==128 and panel['teacher_qualified'] is False
    assert len({t['id'] for t in panel['tasks']})==128
    for t in panel['tasks']:
        assert t['split']=='train' and t['max_sim_seconds']==8 and 'events' not in t
        assert t['group_id'] in {x['group_id'] for x in source['tasks']}
        assert all(any(lo<=t[name]<=hi for lo,hi in source['spatial_strata']) for name in ('start_fraction','goal_fraction'))
        delta=np.array(t['goal'])-np.array(t['start'])[::2]
        error=(math.degrees(math.atan2(delta[0],-delta[1]))-t['yaw']+180)%360-180
        assert error==pytest.approx(t['initial_relative_bearing'])
        assert np.linalg.norm(delta)==pytest.approx(t['local_goal_distance_metres'])
    for j in range(0,128,8):
        a,b=panel['tasks'][j],panel['tasks'][j+4]
        assert a['start'][::2]==b['goal'] and b['start'][::2]==a['goal']


def test_eval_sources_and_unverified_floor_cannot_generate_curriculum():
    source,graph=inputs();source['tasks'][0]['split']='dev'
    with pytest.raises(ValueError,match='train partition'):module.make_panel(source,graph)
    source,graph=inputs();graph.static.segment_clear=lambda a,b:False
    with pytest.raises(ValueError,match='No safe'):module.make_panel(source,graph)
