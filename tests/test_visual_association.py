import numpy as np
from valorant_lab.sequence.visual_association import CurrentImageAssociation
from valorant_lab.sequence.visual_combat_probe import VisibleTarget
from valorant_lab.sequence.combat_handoff import CombatHandoff, BatchedCombatActor
from valorant_lab.sequence.contract import NOOP

FRAME=np.zeros((144,256,3),np.uint8)
TARGET=VisibleTarget((125,69,131,94),(128.,72.),40)
NAV=[1,0,0,4,4,0,1,0]


def test_current_image_only_bounded_steering_and_no_revival_after_gap():
    h=CurrentImageAssociation()
    assert h.select(None,[TARGET]) is None
    assert h.select(TARGET,[])==TARGET
    moved=VisibleTarget((126,69,132,94),(130.,71.),40)
    assert h.select(None,[moved])==moved  # actual current aim, never stored point
    assert h.select(None,[moved])==moved
    assert h.select(None,[moved]) is None
    assert h.select(None,[TARGET]) is None
    h.select(TARGET,[])
    assert h.select(None,[]) is None
    assert h.select(None,[TARGET]) is None
    h.select(TARGET,[])
    distant=VisibleTarget((20,20,26,45),(23.,23.),40)
    assert h.select(None,[distant]) is None


def test_weak_evidence_never_fires_or_extends_total_missing_grace():
    h=CombatHandoff(current_image_association=True)
    for _ in range(5):h.act(FRAME,TARGET,NAV)
    for _ in range(2):
        action=h.act(FRAME,None,NAV,current_candidates=[TARGET])
        assert action==list(NOOP) and h.last['mode']=='visual_tracking_no_fire'
        assert not h.last['visible_target'] and not h.last['association']['fire_evidence']
        assert h.last['feedback']['decision_reason']=='no_current_fire_evidence'
    assert h.probe._cooldown==0  # hypothetical weak fire did not consume a shot
    for _ in range(2):assert h.act(FRAME,None,NAV,current_candidates=[TARGET])==list(NOOP)
    assert h.act(FRAME,None,NAV,current_candidates=[TARGET])==[1,0,0,4,4,0,0,0]


def test_strong_reconfirmation_can_fire_but_cannot_move_and_tracking_does_not_fire():
    h=CombatHandoff(current_image_association=True)
    for _ in range(5):h.act(FRAME,TARGET,NAV)
    h.act(FRAME,None,NAV,current_candidates=[TARGET])
    a=h.act(FRAME,TARGET,NAV)
    assert a[:3]==[0,0,0] and a[6]==1
    off=VisibleTarget((126,69,132,94),(132.,72.),40)
    a=h.act(FRAME,None,NAV,current_candidates=[off])
    assert a[3]!=4 and a[6]==0


def test_batch_slots_reset_and_acknowledgment_remain_actual():
    class Nav:
        def __init__(self):self.ack=[]
        def reset(self,s):pass
        def act(self,slots,frames):return np.asarray([NAV for s in slots]),[]
        def acknowledge(self,s,a):self.ack.append((s,list(a)))
    class Detector:
        last=[{},{}];first=True
        def predict_batch(self,frames):
            self.current_candidates=[[TARGET],[TARGET]]
            targets=[TARGET,None] if self.first else [None,None];self.first=False
            return targets
    nav=Nav();d=Detector();a=BatchedCombatActor(nav,d,current_image_association=True)
    a.reset(0);a.reset(1);a.act([0,1],[FRAME,FRAME])
    actions,_=a.act([0,1],[FRAME,FRAME])
    assert a.last[0]['mode']=='visual_tracking_no_fire' and a.last[1]['mode']=='navigation'
    a.acknowledge(0,NOOP);assert nav.ack[-1]==(0,list(NOOP))
    a.reset(0);a.act([0,1],[FRAME,FRAME]);assert a.last[0]['mode']=='navigation'
