from types import SimpleNamespace
import copy
import numpy as np
import pytest
from valorant_lab.navigation.direct_correction import atomic_teacher_handoff
from valorant_lab.navigation.observed_return_teacher import ObservedReturnTeacher
from valorant_lab.navigation.observation import NOOP
from test_navigation_observed_return import Grid,history


def boundary():
    back=(2,0,1,4,4,0,0,0)
    obs=SimpleNamespace(episode_id='e',frame_id=2,capture_time=.1,previous_action=back)
    source={'actions':np.array([NOOP,back,NOOP]),'previous_actions':np.array([NOOP,NOOP,back])}
    response={'nav_execution':dict(schema='navigation-lockstep-execution-v1',physics_hz=60,
        episode_id='e',from_tick=3,to_tick=6,ticks=[dict(tick=i,action=list(back)) for i in range(3,6)])}
    return obs,source,response


def test_atomic_boundary_preserves_real_previous_action_without_simulated_release():
    obs,source,response=boundary();saved=copy.deepcopy(response)
    receipt=atomic_teacher_handoff(obs,source,2,response)
    assert receipt['executed_ticks']==0 and not receipt['expert_label']
    assert receipt['previous_action']==list(obs.previous_action) and receipt['at_tick']==6
    assert response==saved


@pytest.mark.parametrize('bad',['partial','old_episode','missing','wrong_history','wrong_tick','no_prefix'])
def test_atomic_handoff_fails_closed_on_incomplete_or_misaligned_prefix(bad):
    obs,source,response=boundary();cut=2;r=response['nav_execution']
    if bad=='partial':r['ticks'][0]['action']=list(NOOP)
    if bad=='old_episode':r['episode_id']='other'
    if bad=='missing':r['ticks'].pop()
    if bad=='wrong_history':source['previous_actions'][2]=NOOP
    if bad=='wrong_tick':r['ticks'][0]['tick']=4
    if bad=='no_prefix':cut=0
    with pytest.raises(ValueError):atomic_teacher_handoff(obs,source,cut,response)


def test_supported_entry_never_forces_redundant_retreat_and_checks_actual_pixels(monkeypatch):
    calls=[]
    class Delegate:
        def __init__(self,*args,**kwargs):self.state='following';self.reason='';self.recoveries=0
        def decide(self,obs):calls.append(obs);return (0,0,1,0,4,0,0,0),{'state':self.state}
    monkeypatch.setattr('valorant_lab.navigation.observed_return_teacher.ContinuousTeacher',Delegate)
    h=history();h[-1]['pose']['z']=.4 # retraced to supported ground; old return geometry rejects this history
    loc=SimpleNamespace(locate=lambda o:(SimpleNamespace(valid=True,x=0.,z=o.z,yaw=0.),{}))
    graph=SimpleNamespace(static=Grid())
    t=ObservedReturnTeacher(loc,graph,object(),h,continuous_handoff=True,supported_entry=True)
    obs=SimpleNamespace(episode_id='e',frame_id=13,capture_time=.65,dt=.05,z=.4)
    action,_=t.decide(obs)
    assert calls==[obs] and action!=NOOP and t.return_completed
    assert t.report()['interventions']==0 and t.plan['entry']=='already-supported'
    stale=ObservedReturnTeacher(loc,graph,object(),h,continuous_handoff=True,supported_entry=True)
    action,_=stale.decide(SimpleNamespace(**{**vars(obs),'z':.3}))
    assert action==NOOP and stale.state=='failed' and not stale.return_completed


def test_unsupported_entry_still_uses_strict_original_return_geometry():
    h=history();h[7]['pose']['x']=.18
    with pytest.raises(ValueError):
        ObservedReturnTeacher(object(),SimpleNamespace(static=Grid()),object(),h,
            continuous_handoff=True,supported_entry=True)
