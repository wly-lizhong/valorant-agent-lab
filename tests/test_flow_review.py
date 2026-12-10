import pytest
from valorant_lab.sequence.flow_review import FlowLimits,review_flow_pairs

def row(**kw):
    r=dict(id='same',strict_success=True,first_hit_seconds=3.,longest_stopped_seconds=2.,turn_direction_changes=20,kill_to_motion_seconds=.5,shots_without_live_target=0)
    r.update(kw);return r

def test_success_alone_cannot_hide_a_long_hit_or_many_reversals():
    r=review_flow_pairs([row()],[row(first_hit_seconds=42.,turn_direction_changes=309)],FlowLimits())
    assert not r['passed'] and set(r['cases'][0]['reasons'])=={'first_hit_regression','reversal_regression'}

def test_failed_or_missing_hits_remain_in_comparison():
    r=review_flow_pairs([row()],[row(strict_success=False,first_hit_seconds=None,kill_to_motion_seconds=None)],FlowLimits())
    assert not r['passed'] and len(r['cases'])==1
    assert 'first_hit_missing' in r['cases'][0]['reasons'] and 'postkill_motion_missing' in r['cases'][0]['reasons']

def test_false_fire_and_stopping_are_independent_gates():
    r=review_flow_pairs([row()],[row(shots_without_live_target=1,longest_stopped_seconds=10)],FlowLimits())
    assert set(r['cases'][0]['reasons'])=={'false_fire_regression','stopped_regression'}

def test_matching_ids_and_measured_metrics_required():
    for candidate in [[],[row(id='other')],[row(),row()],[row(first_hit_seconds=float('nan'))],[row(turn_direction_changes=None)]]:
        with pytest.raises(ValueError):review_flow_pairs([row()],candidate,FlowLimits())

def test_no_enemy_episode_does_not_invent_missing_hit_failure():
    a=row(first_hit_seconds=None,kill_to_motion_seconds=None)
    assert review_flow_pairs([a],[a],FlowLimits())['passed']
    with pytest.raises(ValueError):FlowLimits(first_hit_slack_seconds=float('inf'))
