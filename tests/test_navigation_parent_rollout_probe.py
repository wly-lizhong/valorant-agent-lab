import importlib.util
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'scripts/navigation_parent_rollout_probe.py'
spec=importlib.util.spec_from_file_location('parent_probe',path)
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def row(action, prediction, valid=True):
    return dict(valid=valid,frame=0,actual=action,predictions={
        'parent':dict(action=action,p_forward=[.1,.8,.1]),
        'candidate':dict(action=prediction,p_forward=[.8,.1,.1])})


def test_terminal_override_is_not_an_autonomous_prediction_error():
    go=[1,0,0,4,4,0,0,0];stop=[0,0,0,4,4,0,0,0]
    metrics=probe.agreement([row(go,go),row(stop,go)],'candidate')
    assert metrics['frames']==1 and metrics['different_frames']==0


def test_noop_divergence_is_counted_without_expert_labels():
    go=[1,0,0,4,4,0,0,0];stop=[0,0,0,4,4,0,0,0]
    metrics=probe.agreement([row(go,stop),row(stop,stop)],'candidate')
    assert metrics['forward_to_noop']==1 and metrics['different_frames']==1
    assert metrics['mean_forward_kl']>0


def test_success_alone_does_not_qualify_retention_context():
    result=dict(strict_success=True,false_arrival=False,recovery_interventions=0,
                longest_no_progress_seconds=3.1,total_absolute_turn_degrees=100.)
    assert not probe.qualifies(result,[dict(valid=True)])
    result['longest_no_progress_seconds']=2.
    assert probe.qualifies(result,[dict(valid=True)])
    assert not probe.qualifies(result,[dict(valid=False)])
