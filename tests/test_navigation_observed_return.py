from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.observed_return_teacher import observed_return_plan,ObservedReturnTeacher
from valorant_lab.navigation.observation import NOOP


class Grid:
    def contains(self,point):return point[1]>=.35


def history():
    return [dict(pose=dict(x=0.,z=float(z),valid=True,frame_id=i)) for i,z in enumerate(np.linspace(.6,0,13))]


def test_return_only_uses_actual_short_supported_approach():
    plan=observed_return_plan(history(),Grid())
    assert plan['target'][1]>=.35 and plan['distance_metres']<=.6
    assert plan['observed_line_error_metres']==pytest.approx(0.,abs=1e-12) and plan['last_frame']==12


@pytest.mark.parametrize('problem',['invalid','jump','duplicate','curved','no_entry'])
def test_uncertain_or_unobserved_returns_are_rejected(problem):
    h=history()
    if problem=='invalid':h[-1]['pose']['valid']=False
    if problem=='jump':h[-1]['pose']['x']=1.
    if problem=='duplicate':h[-1]['pose']['frame_id']=h[-2]['pose']['frame_id']
    if problem=='curved':h[7]['pose']['x']=.18
    if problem=='no_entry':
        for r in h:r['pose']['z']/=10
    with pytest.raises(ValueError):observed_return_plan(h,Grid())


def test_return_backsteps_once_per_observation_and_releases_before_replan():
    calls=[]
    def locate(obs):
        calls.append(obs.frame_id)
        return SimpleNamespace(valid=True,x=0.,z=obs.z,yaw=0.),{}
    loc=SimpleNamespace(locate=locate);graph=SimpleNamespace(static=Grid())
    teacher=ObservedReturnTeacher(loc,graph,object(),history())
    def obs(i,z):return SimpleNamespace(episode_id='e',frame_id=i,capture_time=i*.05,dt=.05,z=z)
    action,_=teacher.decide(obs(13,0.))
    assert action[0]==2 and action[3]==4 and action[4:]==(4,0,0,0)
    action,_=teacher.decide(obs(14,.4))
    assert action==NOOP and teacher.return_completed and teacher.state=='observed_return_complete'
    assert calls==[13,14] and teacher.report()['interventions']==1


def test_return_fails_closed_when_departing_observed_path():
    loc=SimpleNamespace(locate=lambda obs:(SimpleNamespace(valid=True,x=1.,z=0.,yaw=0.),{}))
    t=ObservedReturnTeacher(loc,SimpleNamespace(static=Grid()),object(),history())
    action,_=t.decide(SimpleNamespace(episode_id='e',frame_id=13,capture_time=.65,dt=.05))
    assert action==NOOP and t.state=='failed' and not t.return_completed
