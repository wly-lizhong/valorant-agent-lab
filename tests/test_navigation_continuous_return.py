from types import SimpleNamespace
import copy
import pytest
from test_navigation_observed_return import Grid,history
from valorant_lab.navigation.direct_correction import post_backward_cuts
from valorant_lab.navigation.observation import NOOP
from valorant_lab.navigation.observed_return_teacher import ObservedReturnTeacher


def test_teacher_handoff_uses_same_actual_observation_without_extra_command(monkeypatch):
    calls=[];loc=SimpleNamespace(locate=lambda obs:(SimpleNamespace(valid=True,x=0.,z=obs.z,yaw=0.),{}))
    class Delegate:
        def __init__(self,*args,**kwargs):self.state='following';self.reason='';self.recoveries=0
        def decide(self,obs):
            calls.append(obs)
            return (0,0,1,0,4,0,0,0),{'state':self.state}
    monkeypatch.setattr('valorant_lab.navigation.observed_return_teacher.ContinuousTeacher',Delegate)
    teacher=ObservedReturnTeacher(loc,SimpleNamespace(static=Grid()),object(),history(),continuous_handoff=True)
    def obs(i,z):return SimpleNamespace(episode_id='e',frame_id=i,capture_time=i*.05,dt=.05,z=z)
    action,_=teacher.decide(obs(13,0));assert action[0]==2
    boundary=obs(14,.4);action,_=teacher.decide(boundary)
    assert action!=NOOP and action[3]==0 and calls==[boundary]
    assert teacher.state=='following' and teacher.report()['completed']
    teacher.decide(obs(15,.4));assert len(calls)==2
    with pytest.raises(ValueError):teacher.decide(boundary)


def trace():
    actions=[[1,0,0,4,4,0,0,0],*[ [2,0,1,4,4,0,0,0] for _ in range(3)], [1,0,0,4,4,0,0,0]]
    return [dict(action=a,actual_previous_action=list(NOOP) if i==0 else actions[i-1],phase=2,
        goal=dict(x=10,z=10),pose=dict(x=0,z=i*.1,valid=True)) for i,a in enumerate(actions)]


def test_first_retreat_boundary_requires_train_actual_motion_and_control_continuity():
    t=trace();case={'split':'train'}
    assert post_backward_cuts(case,t)==[('post-backward-return',4)]
    with pytest.raises(ValueError):post_backward_cuts({'split':'dev'},t)
    for kind in ('invalid','goal_change','handoff','no_motion'):
        bad=copy.deepcopy(t)
        if kind=='invalid':bad[2]['pose']['valid']=False
        if kind=='goal_change':bad[2]['goal']['x']=20
        if kind=='handoff':bad[2]['phase']=1
        if kind=='no_motion':
            for row in bad:row['pose']['z']=0
        assert not post_backward_cuts(case,bad)
    bad=copy.deepcopy(t);bad[3]['actual_previous_action']=list(NOOP)
    with pytest.raises(ValueError,match='executed action'):post_backward_cuts(case,bad)
