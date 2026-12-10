import numpy as np
import pytest
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.visual_combat_probe import VisibleTarget
from valorant_lab.sequence.aim_stability import TwoObservationAim,transport_point
from valorant_lab.sequence.combat_handoff import CombatHandoff
FRAME=np.zeros((144,256,3),np.uint8)
def t(x,y=72.):return VisibleTarget((120,64,138,110),(x,y),40)

def test_actual_rotation_moves_previous_point_in_correct_screen_direction():
    a=list(NOOP);a[3]=6;a[4]=6
    p=transport_point((128,72),(144,256),a)
    assert p[0]<128 and p[1]>72
    assert transport_point((128,72),(144,256),NOOP)==(128,72)
    with pytest.raises(ValueError):transport_point((128,72),(144,256),[99]*8)

def test_only_two_raw_observations_no_infinite_tail_or_missing_target_reuse():
    f=TwoObservationAim();assert f.update((144,256),t(124),None).aim==(124,72.)
    assert f.update((144,256),t(128),NOOP).aim==(126,72.)
    assert f.update((144,256),t(130),NOOP).aim==(129,72.)
    assert f.update((144,256),None,NOOP) is None
    assert f.update((144,256),t(130),NOOP).aim==(130,72.)

def test_move_fire_or_new_support_reacquires_raw_current():
    for head in (0,1,2,5,6,7):
        f=TwoObservationAim();f.update((144,256),t(124),None);a=list(NOOP);a[head]=1
        assert f.update((144,256),t(130),a).aim==(130,72.) and not f.last['used']
    f=TwoObservationAim();f.update((144,256),t(124),None)
    other=VisibleTarget((20,20,30,50),(25,24),30)
    assert f.update((144,256),other,NOOP)==other

def test_interaction_requires_actual_ack_and_current_raw_alignment_to_fire():
    c=CombatHandoff(feedback_response='delayed-damped-associated-v1',aim_stability='actual-motion-two-observation-v1')
    for i in range(12):
        a=c.act(FRAME,t(126 if i%2 else 130),NOOP)
        assert a[6]==0
        with pytest.raises(ValueError):c.act(FRAME,t(128),NOOP)
        c.acknowledge(NOOP)
    for _ in range(4):
        a=c.act(FRAME,None,NOOP);assert a[6]==0;c.acknowledge(NOOP)
    assert c.aim_filter.previous is None

def test_skipped_observation_drops_point_history_without_fabricated_actions():
    c=CombatHandoff(feedback_response='delayed-damped-associated-v1',aim_stability='actual-motion-two-observation-v1')
    c.act(FRAME,t(124),NOOP)
    with pytest.raises(ValueError):c.acknowledge(NOOP,observation_windows=0)
    c.acknowledge(NOOP,observation_windows=2)
    c.act(FRAME,t(130),NOOP)
    assert c.last['feedback']['aim']==[130,72.] and not c.last['aim_stability']['used']
    c.acknowledge(NOOP)
