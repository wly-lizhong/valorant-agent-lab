import numpy as np
import torch
import pytest
from test_navigation_current_frame import fixture
from scripts.navigation_noop_condition_probe import counterfactual_goal,ConditionProbe


def test_counterfactual_target_is_geometrically_consistent_and_preserves_observation():
    f=np.zeros(16,np.float32);f[2]=2/25;f[4]=1;f[5:7]=[.2,.3];f[10]=1;f[11:]=1
    copy=f.copy();new=counterfactual_goal(f,distance=3,relative_degrees=90)
    assert np.array_equal(f,copy)
    assert np.allclose(new[[0,1,2,3,4]],[0,.12,.12,1,0],atol=1e-7)
    assert np.allclose(new[[7,8]],[.26,.3])
    assert np.array_equal(new[[5,6,9,10,11,12,13,14,15]],f[[5,6,9,10,11,12,13,14,15]])


def test_shadow_does_not_execute_conditions_or_mutate_memory(monkeypatch):
    parent,args=fixture(monkeypatch)
    inputs=[a[:1,:1].clone() for a in args];inputs[2][...,2]=2/25
    inputs[2][...,3]=0;inputs[2][...,4]=1;inputs[2][...,9]=0;inputs[2][...,10]=1
    probe=ConditionProbe(parent)
    with torch.inference_mode():
        first=parent(*inputs,encoded=True);a=parent(*inputs,encoded=True,state=first.state)
        snapshots=[x.clone() for x in first.state]
        b=probe(*inputs,encoded=True,state=first.state)
    assert probe.rows and torch.equal(a.actions,b.actions)
    assert all(torch.equal(x,y) for x,y in zip(a.state,b.state))
    assert all(torch.equal(x,y) for x,y in zip(first.state,snapshots))
    assert len(probe.rows[0]['distance_counterfactuals'])==9
    assert len(probe.rows[0]['head_conditions'])==2
    with pytest.raises(ValueError):probe(*inputs,encoded=True,labels=inputs[3])
