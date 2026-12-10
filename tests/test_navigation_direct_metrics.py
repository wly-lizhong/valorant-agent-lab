import pytest
from valorant_lab.navigation.direct_metrics import DIRECT_SELECTION_VERSION,selection_score,confirmation_gate


def result(stall):
    return dict(status='complete',completed=1,success=1,false_arrivals=0,
        selection_version=DIRECT_SELECTION_VERSION,
        episodes=[dict(trace_schema='direct-goal-trace-v2',longest_no_progress_seconds=0.,
                       whole_episode={'longest_no_progress_seconds':stall})])


def test_goal_replacement_cannot_hide_a_prior_long_stall():
    old=result(10.);better=result(2.)
    assert selection_score(better)>selection_score(old)
    assert not confirmation_gate(old,total=1,minimum_success=1)
    assert confirmation_gate(better,total=1,minimum_success=1)


def test_historical_tail_only_results_are_not_silently_promoted():
    old=result(0.);old['episodes'][0].pop('trace_schema')
    with pytest.raises(ValueError,match='historical'):selection_score(old)


def test_false_arrival_and_incomplete_review_cannot_pass():
    bad=result(0.);bad['false_arrivals']=1
    assert not confirmation_gate(bad,total=1,minimum_success=1)
    bad=result(0.);bad['completed']=2
    with pytest.raises(ValueError,match='Incomplete'):selection_score(bad)
