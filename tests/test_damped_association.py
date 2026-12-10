import numpy as np
import pytest
from valorant_lab.sequence.combat_handoff import CombatHandoff,BatchedCombatActor
from valorant_lab.sequence.visual_combat_probe import VisibleTarget
from valorant_lab.sequence.contract import NOOP

FRAME=np.zeros((144,256,3),np.uint8)
TARGET=VisibleTarget((124,69,132,95),(128.,72.),40)
NAV=[1,0,0,4,4,0,1,0]


def test_named_combination_uses_current_point_and_keeps_weak_fire_forbidden():
    c=CombatHandoff(feedback_response='delayed-damped-associated-v1')
    for _ in range(5):c.act(FRAME,TARGET,NAV)
    moved=VisibleTarget(TARGET.box,(130.,72.),40)
    a=c.act(FRAME,None,NAV,current_candidates=[moved])
    assert a[3]==5 and a[6]==0 and c.last['feedback']['aim']==[130.,72.]
    assert c.last['feedback']['response']=='delayed-damped-v1'
    assert c.act(FRAME,None,NAV,current_candidates=[TARGET])[6]==0
    assert c.act(FRAME,None,NAV,current_candidates=[TARGET])==list(NOOP)
    assert c.act(FRAME,None,NAV,current_candidates=[TARGET])==list(NOOP)
    assert c.act(FRAME,None,NAV,current_candidates=[TARGET])==[1,0,0,4,4,0,0,0]
    with pytest.raises(ValueError):CombatHandoff(current_image_association=True,feedback_response='delayed-damped-associated-v1')


def test_actor_named_combination_retains_current_candidates_and_resets_state():
    class Navigation:
        def reset(self,s):pass
        def act(self,slots,frames):return np.asarray([NAV]),[]
        def acknowledge(self,s,a):self.actual=list(a)
    class Detector:
        last=[{}];current_candidates=[[TARGET]];confirmed=TARGET
        def predict_batch(self,frames):return [self.confirmed]
    nav=Navigation();det=Detector();actor=BatchedCombatActor(nav,det,feedback_response='delayed-damped-associated-v1')
    actor.reset(0);assert det.retain_current_candidates
    actor.act([0],[FRAME]);det.confirmed=None;actor.act([0],[FRAME])
    assert actor.last[0]['mode']=='visual_tracking_no_fire'
    actor.acknowledge(0,NOOP);assert nav.actual==list(NOOP)
    actor.reset(0);actor.act([0],[FRAME]);assert actor.last[0]['mode']=='navigation'
