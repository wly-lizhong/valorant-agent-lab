import copy
import numpy as np
import pytest
from valorant_lab.navigation.failure_prefix import TrainFailurePrefix
from valorant_lab.navigation.observation import NOOP


def fixture():
    actions = np.tile(NOOP, (6, 1))
    actions[:4, 0] = 2
    previous = np.vstack([NOOP, actions[:-1]])
    data = dict(actions=actions, previous_actions=previous, expert=np.array([0,0,0,0,1,1], bool),
                phase=np.array([0,0,0,0,2,2]), valid=np.ones(6, bool), dt=np.full(6,.05), goal_revision=np.ones(6))
    entry = dict(split='train', approved=True, source='verified_rule_A', quality=dict(replay_verified=True),
                 automatic_prefix_frames=4, id='test', sha256='a'*64, source_model_sha256='b'*64)
    return entry, data, [{}]*4


def test_no_neutral_or_expert_action_forced_at_boundary():
    c = TrainFailurePrefix(*fixture())
    assert c.forced_action(3)[0] == 2
    assert c.forced_action(4) is None and c.forced_action(5) is None
    assert c.resume_step == 4 and c.receipt()['neutral_windows'] == 0
    assert not c.receipt()['controlled_frames_expert']


@pytest.mark.parametrize('split', ['dev','validation','test'])
def test_nontrain_rejected(split):
    e,d,t = fixture();e['split']=split
    with pytest.raises(ValueError):TrainFailurePrefix(e,d,t)


@pytest.mark.parametrize('change', ['expert','phase','previous','dt','goal','truth'])
def test_bad_boundary_or_history_rejected(change):
    e,d,t = fixture()
    if change == 'expert':d['expert'][3]=True
    elif change == 'phase':d['phase'][4]=1
    elif change == 'previous':d['previous_actions'][4]=NOOP
    elif change == 'dt':d['dt'][2]=.1
    elif change == 'goal':d['goal_revision'][3]=2
    else:t=t[:3]
    with pytest.raises(ValueError):TrainFailurePrefix(e,d,t)
