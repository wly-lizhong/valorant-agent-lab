from dataclasses import replace
import numpy as np
import pytest
from valorant_lab.navigation.scoring import NavigationScore,SCORING_VERSION
from valorant_lab.navigation.stall import VisibleStall
from valorant_lab.navigation.controller import VisualFollower
from valorant_lab.navigation.observation import NOOP,public_from_response
from valorant_lab.navigation.localization import PoseEstimate
from valorant_lab.navigation.planning import CorridorGraph
from test_navigation_contract import ROOT,response


def synthetic(mode):
    s=NavigationScore([10,0,0]);s.set_route([[0,0],[10,0]])
    for i in range(200):
        yaw=(12 if i%2 else 0) if mode=='oscillate' else 0
        p=[i*.004,0,0] if mode=='slow' else [0,0,0]
        action=(0,0,0,8 if i%2 else 0,4,0,0,0) if mode=='oscillate' else NOOP
        s.add(dict(position=p,yaw=yaw,speed=0,simulation_time=i*.05),action,'following')
    return s.result(False,'synthetic')


def test_rotation_no_longer_masks_zero_displacement():
    a=synthetic('oscillate');b=synthetic('noop')
    assert a['scoring_version']==SCORING_VERSION
    assert a['longest_no_displacement_seconds']==pytest.approx(9.95)
    assert b['longest_no_displacement_seconds']==pytest.approx(9.95)
    assert a['legacy_v1_longest_no_progress_seconds']==0
    assert a['turn_reversals']==199 and a['stationary_oscillation_seconds']>8
    assert b['stationary_oscillation_seconds']==0
    assert a['longest_no_route_progress_seconds']==pytest.approx(9.95)


def test_accumulated_slow_progress_and_legitimate_turn_are_not_oscillation():
    s=synthetic('slow');assert s['longest_no_displacement_seconds']<1.1
    score=NavigationScore([10,0,0])
    for i in range(16):
        score.add(dict(position=[0,0,0],yaw=i*12,speed=0,simulation_time=i*.05),
                  (0,0,0,8,4,0,0,0),'following')
    assert score.result(False,'turn')['stationary_oscillation_seconds']==0
    assert score.longest==pytest.approx(.75) # measured, not discarded or called failure


@pytest.mark.parametrize('mode,expected',[('noop','no_input'),('wall','wall_contact'),('oscillate','turn_oscillation')])
def test_visible_monitor_detects_actual_failure_classes(mode,expected):
    monitor=VisibleStall();detected=None
    for i in range(70):
        yaw=12*(i%2) if mode=='oscillate' else 0
        detected=monitor.update([0,0],yaw,10,12 if i%2 else 0,mode=='wall',mode=='oscillate',0,.05)
        if detected:break
    assert detected==expected
    assert monitor.time<=3.


def test_normal_turn_then_motion_and_monitor_reset():
    monitor=VisibleStall()
    for i in range(15):
        assert monitor.update([0,0],i*12,10,180-i*12,False,True,5,.05) is None
    for i in range(60):
        assert monitor.update([i*.05,0],180,10-i*.05,0,True,False,5,.05) is None
    monitor.clear();assert monitor.time==0 and not monitor.samples


def follower():
    g=CorridorGraph(ROOT/'configs/navigation_graph_lotus_a_v1.json',engineering=True)
    class Locator:
        def locate(self,obs):return PoseEstimate(-18,30.5,0,'a-ground',1,1,True,'',obs.frame_id,obs.capture_time),{}
    a=VisualFollower(Locator(),g);a.set_goal('a_entry');return a


def observation(i,action=NOOP):
    return replace(public_from_response(response()),frame_id=i,capture_time=10+i*.05,previous_action=action)


def test_noop_model_can_trigger_only_bounded_common_recovery():
    a=follower()
    for i in range(300):
        action,d=a.decide(observation(i))
        if a.state=='failed':break
    assert a.state=='failed' and a.reason=='bounded_recovery_exhausted'
    assert a.recoveries==2 and a.recovery_total<=6
    assert len(a.recovery_events)==2


@pytest.mark.parametrize('command',['pause','cancel'])
def test_user_control_never_triggers_recovery(command):
    a=follower();getattr(a,command)()
    for i in range(100):assert a.decide(observation(i))[0]==NOOP
    assert not a.recoveries


def test_normal_arrival_parking_has_no_recovery():
    a=follower();a.set_goal('a_root')
    for i in range(30):a.decide(observation(i))
    assert a.state=='arrived' and not a.recoveries


def test_without_recovery_is_an_explicit_diagnostic_baseline():
    a=follower();a.shared_recovery=False
    for i in range(100):a.decide(observation(i))
    assert a.recoveries==0 and a.state=='following'
