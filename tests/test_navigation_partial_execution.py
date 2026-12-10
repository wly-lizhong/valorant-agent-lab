from dataclasses import replace
import pytest
from valorant_lab.navigation.realtime import factual_actions
from valorant_lab.navigation.observation import EXECUTION_VERSION,NOOP,public_from_response
from valorant_lab.navigation.scoring import NavigationScore
from valorant_lab.sequence.realtime_client import IncompleteExecutionHistory,previous_executed_action
from test_navigation_contract import response


def partial_frame():
    moving=[1,0,0,6,4,0,0,0]
    rows=[dict(tick=i,action=moving if i==21 else list(NOOP),
        action_id=7 if i==21 else 0,disposition=['executed','expired_slot','noop'][i-21],
        target_start=21,target_end=24,first=i==21,
        cancelled_action_id=7 if i==22 else 0,
        cancellation='deadline_after_partial_execution' if i==22 else '')for i in range(21,24)]
    return {'tick':24,'history_complete':True,'history':rows}


def test_partial_ticks_remain_explicit_not_a_last_tick_noop():
    frame=partial_frame()
    with pytest.raises(IncompleteExecutionHistory):previous_executed_action(frame)
    canonical,ticks=factual_actions(frame)
    assert canonical is None and ticks[0][0]==1 and ticks[1:]==(NOOP,NOOP)
    obs=replace(public_from_response(response()),previous_action=canonical,
                execution_actions=ticks,execution_version=EXECUTION_VERSION)
    assert obs.previous_action is None
    with pytest.raises(ValueError):replace(obs,execution_actions=())


def test_missing_history_or_invented_cancellation_still_rejected():
    frame=partial_frame();frame['history'].pop()
    with pytest.raises(IncompleteExecutionHistory):factual_actions(frame)
    frame=partial_frame();frame['history'][1]['cancelled_action_id']=999
    with pytest.raises(IncompleteExecutionHistory):factual_actions(frame)


def test_partial_movement_never_certifies_parking():
    canonical,ticks=factual_actions(partial_frame());score=NavigationScore([0,0,0])
    info={'position':[0,0,0],'yaw':0,'speed':0,'simulation_time':0}
    for _ in range(10):score.add(info,canonical,'parking',execution_actions=ticks)
    assert score.stationary==0 and not score.result(True,'arrived')['strict_success']
    for _ in range(10):score.add(info,NOOP,'parking')
    assert score.result(True,'arrived')['strict_success']
