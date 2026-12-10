import numpy as np
import pytest
from valorant_lab.navigation.observation import NOOP
from valorant_lab.navigation.history_context import TrainHistoryContext


def source():
    a=np.tile(NOOP,(8,1));a[:5,0]=1;a[2,3]=8
    d=dict(actions=a,previous_actions=np.vstack([NOOP,a[:-1]]),valid=np.ones(8,bool),goal_revision=np.ones(8,int))
    e=dict(id='train-1',sha256='source',split='train',approved=True,source='verified_rule_A')
    return e,d


def test_actual_prefix_then_neutral_then_release_without_repeated_turn():
    e,d=source();original=d['actions'].copy();p=TrainHistoryContext(e,d,5,40)
    assert p.forced_action(2)[3]==8 and p.forced_action(3)[3]==4
    assert all(p.forced_action(i)==NOOP for i in range(5,45))
    assert p.forced_action(45) is None and p.resume_step==45
    assert p.receipt()['controlled_frames_expert'] is False
    assert p.receipt()['model_independent_whole_episode'] is False
    np.testing.assert_array_equal(d['actions'],original)


def test_nontrain_or_wrong_previous_or_unbounded_wait_rejected():
    e,d=source();e['split']='dev'
    with pytest.raises(ValueError,match='train'):TrainHistoryContext(e,d,5,20)
    e,d=source();d['previous_actions'][3,0]=0
    with pytest.raises(ValueError,match='misaligned'):TrainHistoryContext(e,d,5,20)
    e,d=source()
    with pytest.raises(ValueError,match='Bounded'):TrainHistoryContext(e,d,5,41)
