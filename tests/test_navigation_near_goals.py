import importlib.util
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest


spec=importlib.util.spec_from_file_location('near_goals',Path(__file__).parents[1]/'scripts/prepare_navigation_near_goals.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_continuous_goals_preserve_train_strata_and_small_bearings():
    nodes={};segments=[];tasks=[]
    for s in range(4):
        left,right=f'l{s}',f'r{s}';nodes[left]=np.array([s*20.,0.]);nodes[right]=np.array([s*20.,10.]);segments.append([left,right])
        tasks.extend(dict(id=f't{s}-{j}',split='train',family=f'branch-{s}',group_id=f'g{s}-{j}') for j in range(8))
    graph=SimpleNamespace(nodes=nodes,static=SimpleNamespace(contains=lambda p:True,segment_clear=lambda p,q:True))
    original=dict(split='train',spatial_strata=[[.18,.32],[.44,.58]],segments=segments,tasks=tasks)
    result=module.make_panel(original,graph);assert len(result['tasks'])==128
    assert len({t['group_id'] for t in result['tasks']})==32
    for t in result['tasks']:
        assert all(any(lo<=t[k]<=hi for lo,hi in original['spatial_strata']) for k in ('start_fraction','goal_fraction'))
        assert .65<=t['local_goal_distance_metres']<=3.5
        delta=np.array(t['goal'])-np.array(t['start'])[::2]
        error=(math.degrees(math.atan2(delta[0],-delta[1]))-t['yaw']+180)%360-180
        assert abs(error-t['initial_relative_bearing'])<1e-8
    original['tasks'][0]['split']='dev'
    with pytest.raises(ValueError):module.make_panel(original,graph)
