import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from navigation_history_generalization import select_groups


def fixture():
    tasks=[];episodes=[]
    for family in range(4):
        for j in range(4):
            name=f'train-{family}-{j}'
            tasks.append(dict(id=name,split='train',family=f'branch-{family}'))
            episodes.append(dict(id=name,frames=8,sha256=name))
    class Data:
        def episode(self,i):
            goals=np.zeros((8,16));goals[:,2]=1.5/25
            actions=np.zeros((8,8),int);actions[:,0]=1
            return dict(goals=goals,actions=actions,valid=np.ones(8,bool),expert=np.ones(8,bool))
    data=Data();data.episodes=episodes
    return dict(split='train',tasks=tasks),data


def test_two_groups_are_deterministic_disjoint_and_balanced():
    panel,data=fixture();groups=select_groups(panel,data)
    assert len(groups['old'])==len(groups['new'])==8
    assert {s['task']['id'] for s in groups['old']}=={f'train-{f}-{j}' for f in range(4) for j in (0,1)}
    assert {s['task']['id'] for s in groups['new']}=={f'train-{f}-{j}' for f in range(4) for j in (2,3)}
    assert all(s['cut']==4 for group in groups.values() for s in group)


def test_validation_is_not_a_training_history_source():
    panel,data=fixture();panel['tasks'][4]['split']='validation'
    with pytest.raises(ValueError,match='Train panel only'):select_groups(panel,data)
