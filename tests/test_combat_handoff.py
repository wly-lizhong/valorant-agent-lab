import numpy as np
import pytest
from valorant_lab.sequence.combat_handoff import CombatHandoff,BatchedCombatActor
from valorant_lab.sequence.visual_combat_probe import VisibleTarget
from valorant_lab.sequence.contract import NOOP

FRAME=np.zeros((144,256,3),np.uint8)
TARGET=VisibleTarget((125,69,131,94),(128,72),40)
NAV=[1,0,0,4,4,0,1,0]


def test_enemy_entry_releases_movement_and_requires_new_stop_interval():
    h=CombatHandoff()
    for _ in range(20):assert h.act(FRAME,None,NAV)==[1,0,0,4,4,0,0,0]
    actions=[h.act(FRAME,TARGET,NAV) for _ in range(6)]
    assert all(a[0:3]==[0,0,0] for a in actions)
    assert all(a[6]==0 for a in actions[:5]) and actions[5][6]==1
    assert NAV[6]==1  # caller's navigation prediction wasn't rewritten


def test_lost_target_releases_fire_holds_then_returns_navigation_without_claiming_kill():
    h=CombatHandoff()
    for _ in range(6):h.act(FRAME,TARGET,NAV)
    for _ in range(4):
        assert h.act(FRAME,None,NAV)==list(NOOP)
        assert h.last['mode']=='observation_hold' and not h.last['kill_inferred']
    assert h.act(FRAME,None,NAV)==[1,0,0,4,4,0,0,0]
    assert h.last['mode']=='navigation'
    assert all(h.act(FRAME,TARGET,NAV)[6]==0 for _ in range(5))


def test_separate_slots_keep_continuous_navigation_and_acknowledge_executed_overrides():
    class Navigation:
        def __init__(self):self.resets=[];self.acks=[];self.calls=0
        def reset(self,s):self.resets.append(s)
        def act(self,slots,frames):self.calls+=1;return np.asarray([NAV for _ in slots]),[]
        def acknowledge(self,s,a):self.acks.append((s,list(a)))
    class Detector:
        last=[{},{}]
        def predict_batch(self,frames):return [TARGET,None]
    nav=Navigation();actor=BatchedCombatActor(nav,Detector())
    actor.reset(0);actor.reset(1)
    for _ in range(7):
        actions,_=actor.act([0,1],[FRAME,FRAME]);actor.acknowledge(0,actions[0]);actor.acknowledge(1,actions[1])
    assert nav.resets==[0,1] and nav.calls==7
    assert nav.acks[0][1][0]==0 and nav.acks[1][1][0]==1
    assert nav.acks[0][1]!=NAV  # actual stop, not hypothetical W/fire
    actor.reset(0)
    assert actor.controllers[0].mode=='navigation' and actor.controllers[1].mode=='navigation'


def test_no_world_state_interface_or_invalid_navigation_action():
    h=CombatHandoff()
    with pytest.raises(TypeError):h.act(FRAME,TARGET,NAV,enemy_dead=True)
    with pytest.raises(ValueError):h.act(FRAME,TARGET,[99]*8)
