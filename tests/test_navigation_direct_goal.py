from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from test_navigation_contract import response
from valorant_lab.navigation.task import GoalSpec,NavigationTask,direct_goal_features
from valorant_lab.navigation.observation import public_from_response,NOOP
from valorant_lab.navigation.localization import PoseEstimate
from valorant_lab.navigation.direct_actor import DirectGoalActor


def goal(x=3,z=4,revision=1):return GoalSpec(x,z,'a-ground','map-sha',revision)
def pose():return PoseEstimate(0,0,0,'a-ground',1,1,True,'',0,10.)


def test_continuous_conditions_change_without_waypoint_or_truth():
    a=direct_goal_features(pose(),goal(),.05)
    b=direct_goal_features(pose(),goal(x=3.125),.05)
    assert a.shape==(16,) and not np.array_equal(a,b)
    assert not any('route' in name or 'waypoint' in name for name in GoalSpec.__slots__)
    with pytest.raises(ValueError):goal(float('nan'))
    with pytest.raises(ValueError):replace(goal(),purpose='plant')
    with pytest.raises(ValueError):replace(goal(),facing=90)


def test_goal_admission_does_not_snap_invalid_target_or_wrong_floor():
    grid=SimpleNamespace(contains=lambda p:p[0]>=0)
    g=goal();assert g.validate_supported(map_version='map-sha',layer='a-ground',static_region=grid) is g
    with pytest.raises(ValueError,match='standable'):
        goal(x=-1).validate_supported(map_version='map-sha',layer='a-ground',static_region=grid)
    with pytest.raises(ValueError,match='version'):
        g.validate_supported(map_version='other-map',layer='a-ground',static_region=grid)
    with pytest.raises(ValueError,match='version'):
        g.validate_supported(map_version='map-sha',layer='upstairs',static_region=grid)


def test_ownership_goal_generation_and_cancel_reject_old_commands():
    o=public_from_response(response());t=NavigationTask(o.episode_id,goal())
    command=t.issue(NOOP,o);assert t.accepts(command,o)
    t.replace_goal(goal(x=-2,revision=2));assert not t.accepts(command,o)
    with pytest.raises(ValueError):t.replace_goal(goal(revision=1))
    command=t.issue(NOOP,o);t.suspend();assert not t.accepts(command,o)
    command=t.issue(NOOP,o);t.resume();assert not t.accepts(command,o)
    command=t.issue(NOOP,o);t.cancel();assert not t.accepts(command,o)
    with pytest.raises(ValueError):t.issue(NOOP,o)


def test_pure_actor_no_planner_call_and_hidden_truth_invariance():
    r=response();a=public_from_response(r)
    r['info']={'position':[999,10,99],'yaw':90,'path':[1,2,3]};b=public_from_response(r)
    outputs=[]
    for obs in (a,b):
        t=NavigationTask(obs.episode_id,goal())
        actor=DirectGoalActor(SimpleNamespace(locate=lambda o:(pose(),{})),t,SimpleNamespace(conditioning='direct-goal-v1'))
        actor._predict=lambda o,f:(1,2,1,3,4,0,0,0)
        action,decision=actor.decide(obs);outputs.append((action,decision['features']))
        assert not hasattr(actor,'graph') and not hasattr(actor,'path')
        assert action[1]==2 and action[3]==3 # independent strafe/look, no rule replacement
    assert outputs[0]==outputs[1]


def test_goal_change_preserves_visual_memory_but_cancels_old_action():
    o=public_from_response(response());task=NavigationTask(o.episode_id,goal())
    actor=DirectGoalActor(SimpleNamespace(locate=lambda o:(pose(),{})),task,SimpleNamespace(conditioning='direct-goal-v1'))
    actor._predict=lambda o,f:NOOP
    actor.decide(o);actor.memory='visual-history';old=task.issue(NOOP,o)
    task.replace_goal(goal(x=-3,revision=2))
    actor.decide(replace(o,frame_id=1,capture_time=10.05))
    assert actor.memory=='visual-history' and not task.accepts(old,o)


def test_arrival_requires_actual_stationary_history_not_distance_override():
    o=public_from_response(response());task=NavigationTask(o.episode_id,goal(x=0,z=0))
    actor=DirectGoalActor(SimpleNamespace(locate=lambda o:(pose(),{})),task,SimpleNamespace(conditioning='direct-goal-v1'))
    actor._predict=lambda o,f:(1,0,0,4,4,0,0,0)
    for i in range(8):
        action,_=actor.decide(replace(o,frame_id=i,capture_time=10+i*.05,previous_action=(1,0,0,4,4,0,0,0)))
        assert task.state=='running' and action[0]==1
    actor._predict=lambda o,f:NOOP
    for i in range(8,20):actor.decide(replace(o,frame_id=i,capture_time=10+i*.05))
    assert task.state=='arrived'


def test_old_checkpoint_rejected_without_silent_input_relabel():
    with pytest.raises(ValueError,match='incompatible'):
        DirectGoalActor(None,NavigationTask('e',goal()),SimpleNamespace(conditioning='normalized-v2'))


def test_partial_action_not_forged():
    o=public_from_response(response());task=NavigationTask('e',goal())
    actor=DirectGoalActor(None,task,SimpleNamespace(conditioning='direct-goal-v1'))
    from test_navigation_partial_execution import partial_frame
    from valorant_lab.navigation.realtime import factual_actions
    from valorant_lab.navigation.observation import EXECUTION_VERSION
    canonical,ticks=factual_actions(partial_frame())
    partial=replace(o,previous_action=canonical,execution_actions=ticks,execution_version=EXECUTION_VERSION)
    with pytest.raises(ValueError,match='partial categorical'):
        actor._predict(partial,np.zeros(16,np.float32))
