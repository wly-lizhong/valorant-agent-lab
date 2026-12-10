import pytest
from valorant_lab.sequence.candidate_annotations import projected_heads,weak_label
from valorant_lab.sequence.visual_combat_probe import VisibleTarget


def state():
    return dict(grounded=True,crouching=False,position=[0,0,0],view_yaw=0,view_pitch=0,enemies_spawned=1,
                enemy_states=[dict(exists=True,dead=False,hp=100,position=[0,0,-10])])


def test_projection_is_offline_diagnostic_and_uses_actual_view_angles():
    info=state();assert projected_heads(info,144,256)==[[128.,72.]]
    info['view_yaw']=90;assert projected_heads(info,144,256)==[]
    info['crouching']=True;assert projected_heads(info,144,256) is None


def test_live_head_hand_and_dead_weak_labels_are_distinct():
    info=state();head=VisibleTarget((120,68,136,95),(128,72),20)
    hand=VisibleTarget((142,114,145,120),(145,114.72),4)
    assert weak_label(info,head,144,256)[0]=='positive'
    assert weak_label(info,hand,144,256)[0]=='off_target'
    info['enemy_states'][0]['dead']=True
    assert weak_label(info,head,144,256)[0]=='dead'
    info['enemies_spawned']=0;info['enemy_states']=[]
    assert weak_label(info,hand,144,256)[0]=='empty'
