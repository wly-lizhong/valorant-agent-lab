from valorant_lab.sequence.coverage_metrics import rollout_metrics
from valorant_lab.sequence.contract import NOOP

def test_killing_shot_is_not_false_fire_and_later_shots_are():
    initial=dict(position=[0,0,0],enemies_spawned=1,kills=0,hits=0,shots=0)
    kill=dict(initial,shots=1,hits=1,kills=1,action_applied=list(NOOP))
    extra=dict(kill,shots=3)
    moved=dict(extra,position=[0,0,-.6],is_success=True,termination_reason="success")
    report=rollout_metrics(initial,[{"info":x} for x in (kill,extra,moved)])
    assert report["shots_without_live_target"]==2
    assert report["first_hit_seconds"]==.05
    assert report["moved_after_kill"] and report["strict_success"]
    assert abs(report['kill_to_motion_seconds']-.1)<1e-9
    assert report['longest_stopped_seconds']==.1

def test_probe_budget_is_not_complete_and_turning_is_not_noop():
    initial=dict(position=[0,0,0],enemies_spawned=0,kills=0,shots=0)
    action=list(NOOP);action[3]=5
    row=dict(initial,action_applied=action,is_success=False,termination_reason=None)
    result=rollout_metrics(initial,[row]*20)
    assert not result["strict_success"] and result["longest_noop_seconds"]==0
    assert result["first_action_seconds"]==.05
    assert result['longest_stopped_seconds']==1 and result['kill_to_motion_seconds'] is None

