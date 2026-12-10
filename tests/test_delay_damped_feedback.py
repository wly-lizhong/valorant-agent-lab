import math
import numpy as np
import pytest
from valorant_lab.sequence.visual_combat_probe import VisualCombatProbe,VisibleTarget
from valorant_lab.sequence.contract import TURN_BINS,NOOP
from valorant_lab.sequence.combat_handoff import CombatHandoff

FRAME=np.zeros((144,256,3),np.uint8)


def target(x=128.,y=72.):return VisibleTarget((124,69,132,95),(x,y),40)


def test_small_errors_outside_tolerance_are_not_a_new_dead_zone():
    p=VisualCombatProbe(response='delayed-damped-v1')
    assert p.act_from_visible_target(FRAME,target(x=129.3))[3]==5
    assert p.act_from_visible_target(FRAME,target(x=126.7))[3]==3
    assert p.act_from_visible_target(FRAME,target(x=128.5,y=78))[3]==4
    assert p.act_from_visible_target(FRAME,None)==list(NOOP)


def test_existing_fire_evidence_stop_and_alignment_requirements_still_apply():
    p=VisualCombatProbe(response='delayed-damped-v1')
    assert all(p.act_from_visible_target(FRAME,target())[6]==0 for _ in range(5))
    assert p.act_from_visible_target(FRAME,target())[6]==1
    p.reset()
    assert all(p.act_from_visible_target(FRAME,target(),fire_evidence=False)[6]==0 for _ in range(12))


def test_no_silent_composition_with_old_failed_interventions():
    with pytest.raises(ValueError):VisualCombatProbe(response='auto')
    with pytest.raises(ValueError):CombatHandoff(current_image_association=True,feedback_response='delayed-damped-v1')
    p=VisualCombatProbe(response='delayed-damped-v1')
    with pytest.raises(ValueError):p.act_from_visible_target(FRAME,target(),queued_look=(.25,0.))


def test_delayed_static_image_fixture_reduces_oscillation_without_removing_delay():
    fx=128/math.tan(math.radians(103)/2)
    def run(mode):
        p=VisualCombatProbe(response=mode);error=8.;queued=0.;signs=[];errors=[]
        for _ in range(80):
            a=p.act_from_visible_target(FRAME,target(x=128+fx*math.tan(math.radians(error))))
            applied=queued;queued=TURN_BINS[a[3]];error-=applied;errors.append(error)
            if applied:signs.append(int(np.sign(applied)))
        return sum(a!=b for a,b in zip(signs,signs[1:])),max(abs(x) for x in errors[-10:])
    before=run('legacy');after=run('delayed-damped-v1')
    assert after[0]<before[0] and after[1]<.7
