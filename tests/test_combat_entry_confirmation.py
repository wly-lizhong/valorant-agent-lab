import numpy as np
import pytest
from valorant_lab.sequence.combat_handoff import CombatHandoff, BatchedCombatActor
from valorant_lab.sequence.visual_combat_probe import VisibleTarget
from valorant_lab.sequence.contract import NOOP

FRAME=np.zeros((144,256,3),np.uint8)
NAV=[1,0,0,4,4,0,1,0]
OFFCENTER=VisibleTarget((140,65,150,91),(145.,70.),40)

def handoff():
    return CombatHandoff(feedback_response='delayed-damped-associated-v1',entry_confirmation=2)

def test_single_frame_false_target_stops_without_turn_and_loss_cancels_immediately():
    h=handoff()
    assert h.act(FRAME,OFFCENTER,NAV)==list(NOOP)
    assert h.last['mode']=='entry_confirmation'
    # Current weak proposal cannot turn, fire, or count as a second confirmation.
    assert h.act(FRAME,None,NAV,current_candidates=[OFFCENTER])==[1,0,0,4,4,0,0,0]
    assert h.last['mode']=='navigation'
    assert h.act(FRAME,OFFCENTER,NAV)==list(NOOP)

def test_same_current_box_confirms_and_existing_fire_settle_rule_stays_intact():
    h=handoff();target=VisibleTarget((125,69,131,94),(128.,72.),40)
    actions=[h.act(FRAME,target,NAV) for _ in range(7)]
    assert all(x[:3]==[0,0,0] for x in actions)
    assert all(x[6]==0 for x in actions[:6]) and actions[6][6]==1
    assert h.last['entry_confirmation']['confirmed']
    assert h.act(FRAME,None,NAV,current_candidates=[target])[6]==0

def test_unrelated_current_box_and_gap_cannot_confirm_prior_target():
    h=handoff();other=VisibleTarget((90,60,100,89),(95.,70.),40)
    for target in [OFFCENTER,other,OFFCENTER]:assert h.act(FRAME,target,NAV)==list(NOOP)
    action=h.act(FRAME,OFFCENTER,NAV)
    assert action[3]!=4 and action[6]==0 and h.last['mode']=='combat'

def test_pending_is_per_environment_reset_and_feedback_uses_actual_action():
    class Nav:
        def __init__(self):self.acks=[];self.calls=0
        def reset(self,slot):pass
        def act(self,slots,frames):self.calls+=1;return np.asarray([NAV]*len(slots)),[]
        def acknowledge(self,slot,actual):self.acks.append((slot,list(actual)))
    class Detector:
        last=[{},{}];current_candidates=[[OFFCENTER],[OFFCENTER]]
        def predict_batch(self,frames):return [OFFCENTER]*len(frames)
    n=Nav();a=BatchedCombatActor(n,Detector(),feedback_response='delayed-damped-associated-v1',entry_confirmation=2)
    a.reset(0);a.reset(1)
    acts,_=a.act([0,1],[FRAME,FRAME]);assert acts.tolist()==[list(NOOP)]*2
    for slot in [0,1]:a.acknowledge(slot,NOOP)
    a.reset(0);acts,_=a.act([0,1],[FRAME,FRAME])
    assert acts[0].tolist()==list(NOOP) and acts[1,3]!=4
    assert n.calls==2 and n.acks==[(0,list(NOOP)),(1,list(NOOP))]

@pytest.mark.parametrize('value',[0,3,True,2.0])
def test_only_registered_entry_contracts(value):
    with pytest.raises(ValueError):CombatHandoff(entry_confirmation=value)
