import math
import numpy as np
import pytest

from valorant_lab.sequence.visual_combat_probe import VisualCombatProbe, VisibleTarget


def test_accepted_pending_turn_is_not_requested_twice():
    rgb=np.zeros((144,256,3),np.uint8)
    target=VisibleTarget((126,68,132,84),(130.,72.),20)
    plain=VisualCombatProbe();predictive=VisualCombatProbe()
    a=plain.act_from_visible_target(rgb,target)
    b=predictive.act_from_visible_target(rgb,target,queued_look=(1.,0.))
    assert a[3]==6 and b[3]==4
    assert a[6]==b[6]==0
    assert predictive.last['queued_look_is_estimate']


def test_current_alignment_does_not_fire_into_a_pending_turn():
    rgb=np.zeros((144,256,3),np.uint8)
    target=VisibleTarget((126,68,130,84),(128.,72.),20)
    p=VisualCombatProbe()
    for _ in range(12):
        action=p.act_from_visible_target(rgb,target,queued_look=(1.,0.))
        assert action[6]==0 and action[3]==2
    assert p.last['current_aligned'] and not p.last['aligned']


def test_no_pending_plan_preserves_existing_control_sequence():
    rgb=np.zeros((144,256,3),np.uint8);a=VisualCombatProbe();b=VisualCombatProbe()
    for i in range(30):
        target=(None if i in (7,8) else VisibleTarget((126,68,130,84),(128.+(i%5-2),72.+(i%3-1)),20))
        assert a.act_from_visible_target(rgb,target)==b.act_from_visible_target(rgb,target,queued_look=(0.,0.))
    with pytest.raises(ValueError):b.act_from_visible_target(rgb,None,queued_look=(math.nan,0.))
    with pytest.raises(ValueError):b.act_from_visible_target(rgb,None,queued_look=(13.,0.))
