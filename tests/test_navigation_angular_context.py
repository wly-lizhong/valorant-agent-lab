from types import SimpleNamespace
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.navigation.angular_context import TrainAngularContext
from valorant_lab.navigation.direct_rollout import run_episode


TASK=dict(id='train-000',split='train',seed=1,events=[])


def test_paired_actual_yaw_context_is_bounded_and_single_use():
    a=TrainAngularContext(TASK,'clean');b=TrainAngularContext(TASK,'perturbed')
    assert a.schedule==b.schedule and len(a.schedule)==6
    pose=SimpleNamespace(valid=True,x=0.,z=0.);goal=SimpleNamespace(x=2.,z=0.)
    original=(1,0,1,6,4,0,0,0)
    for i in range(max(a.schedule)+1):
        x=a.choose(i,original,pose,goal,'following');y=b.choose(i,original,pose,goal,'following')
        if i in a.schedule:
            assert x==original and y[3] in (1,2,7)
            assert y[:3]+y[4:]==original[:3]+original[4:]
        else:assert x is None and y is None
    assert a.receipt()['applied']==b.receipt()['applied']==6
    assert not b.receipt()['controlled_frames_expert']
    with pytest.raises(ValueError,match='reconsume'):b.choose(i,original,pose,goal,'following')


def test_near_goal_parking_invalid_pose_and_nontrain_cannot_be_intervened(tmp_path):
    for state,valid,x in [('parking',True,0),('arrived',True,0),('following',False,0),('following',True,1.6)]:
        ctx=TrainAngularContext(TASK,'perturbed')
        for i in range(13):assert ctx.choose(i,(1,0,0,4,4,0,0,0),SimpleNamespace(valid=valid,x=x,z=0),SimpleNamespace(x=2,z=0),state) is None
        assert ctx.receipt()['applied']==0
    with pytest.raises(ValueError):TrainAngularContext({**TASK,'split':'dev'},'clean')
    ctx=TrainAngularContext(TASK,'clean')
    for case,kwargs in [({**TASK,'split':'dev'},{}),(TASK,{'model':object()}),(TASK,{'observation_probe':object()}),(TASK,{'history_context':object()})]:
        with pytest.raises(ValueError,match='isolated'):
            run_episode(None,None,None,case,tmp_path/'not-created',0,angular_context=ctx,**kwargs)
    assert not (tmp_path/'not-created').exists()


def test_intervention_labels_cannot_be_admitted(monkeypatch):
    path=Path(__file__).parents[1]/'scripts/navigation_angular_collection.py'
    spec=importlib.util.spec_from_file_location('angular_collection',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    ctx=TrainAngularContext(TASK,'perturbed');suggested=(1,0,0,4,4,0,0,0);actions=[];control=[]
    for i in range(14):
        action=ctx.choose(i,suggested,SimpleNamespace(valid=True,x=0,z=0),SimpleNamespace(x=2,z=0),'following')
        actions.append(action or suggested);control.append(action is not None)
    mask=np.array(control);data=dict(actions=np.array(actions),expert=~mask,phase=np.where(mask,0,2))
    row=dict(angular_context=ctx.receipt(),controller='angular-context-teacher',split='train')
    monkeypatch.setattr(m,'audit_execution',lambda *args:dict(truth_missing_prefix_frames=0,truth_yaw_error_degrees={'max':0}))
    actors=[dict(angular_controlled=c) for c in control]
    m.integrity_gate(row,data,actors,[],TASK,'perturbed')
    data['expert'][mask]=True
    with pytest.raises(ValueError,match='leaked'):m.integrity_gate(row,data,actors,[],TASK,'perturbed')
