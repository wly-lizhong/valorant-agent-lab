import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('fresh_train',Path(__file__).parents[1]/'scripts/prepare_navigation_fresh_train.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_new_tasks_stay_in_train_bands_and_keep_handoff_cases():
    nodes={};segments=[]
    for i in range(4):
        a,b=f'a{i}',f'b{i}';nodes[a]=np.array([i*10.,0]);nodes[b]=np.array([i*10.,10]);segments.append([a,b])
    graph=SimpleNamespace(nodes=nodes,static=SimpleNamespace(contains=lambda p:True))
    original=dict(split='train',tasks=[dict(split='train')],spatial_strata=[[.18,.32],[.44,.58]],segments=segments)
    panel=module.make_panel(original,graph)
    assert len(panel['tasks'])==8 and len({t['group_id'] for t in panel['tasks']})==8
    assert all(t['split']=='train' for t in panel['tasks'])
    for r in panel['sampling_provenance']:
        lo,hi=original['spatial_strata'][r['band']]
        assert lo<=r['fraction']<=hi and abs(r['lateral'])<=.22
    assert panel['tasks'][6]['events'][1]['kind']=='goal'
    assert panel['tasks'][7]['events'][1]['kind']=='resume'
    original['split']='dev'
    with pytest.raises(ValueError,match='Only original train'):module.make_panel(original,graph)
