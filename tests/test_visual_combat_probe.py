import numpy as np
import pytest
from valorant_lab.sequence.visual_combat_probe import VisualCombatProbe, detect_red_mannequin
from valorant_lab.sequence.contract import NOOP


def picture(x=128, top=69):
    rgb=np.zeros((144,256,3),np.uint8)
    rgb[top:top+26,x-3:x+4]=[220,20,20]
    return rgb


def test_empty_and_hud_do_not_create_a_target_or_infer_a_kill():
    frame=np.zeros((144,256,3),np.uint8);frame[130:143,90:100]=[255,0,0]
    probe=VisualCombatProbe()
    assert probe.act(frame)==list(NOOP)
    assert probe.last==dict(visible_target=False,kill_inferred=False,
                           decision_reason='no_current_visible_target')


def test_horizontal_weapon_like_component_is_rejected():
    frame=np.zeros((144,256,3),np.uint8);frame[90:95,160:210]=[255,0,0]
    assert detect_red_mannequin(frame) is None


def test_feedback_turns_towards_pixels_and_does_not_move_or_fire_while_off_target():
    for x,sign in ((100,-1),(155,1)):
        p=VisualCombatProbe();a=p.act(picture(x,60))
        assert int(np.sign(a[3]-4))==sign
        assert a[:3]==[0,0,0] and a[6]==0
        assert a[4]>4  # target above the crosshair -> positive pitch


def test_settle_fire_pulse_cooldown_and_immediate_loss_of_target_release():
    p=VisualCombatProbe();frame=picture()
    actions=[p.act(frame) for _ in range(12)]
    assert [i for i,a in enumerate(actions) if a[6]]==[5,10]
    assert all(a[:6]==[0,0,0,4,4,0] for a in actions)
    assert p.act(np.zeros_like(frame))==list(NOOP)
    assert p.last['kill_inferred'] is False
    p.reset()
    assert all(p.act(frame)[6]==0 for _ in range(5))


def test_no_state_argument_or_ground_truth_interface():
    with pytest.raises(TypeError):VisualCombatProbe().act(picture(),enemy_position=[1,2,3])
    with pytest.raises(ValueError):detect_red_mannequin(picture().astype(float))


def test_rejected_learned_proposal_releases_input_without_color_fallback():
    probe=VisualCombatProbe()
    assert probe.act_from_visible_target(picture(155),None)==list(NOOP)
    assert probe.last['visible_target'] is False
    with pytest.raises(TypeError):probe.act_from_visible_target(picture(),{'position':[1,2,3]})


def test_crop_cannot_turn_foreground_hand_into_a_complete_target():
    frame=picture(x=144,top=108)
    assert detect_red_mannequin(frame) is not None  # preserved v1 failure
    assert detect_red_mannequin(frame,reject_roi_boundary=True) is None
    assert detect_red_mannequin(picture(),reject_roi_boundary=True) is not None


def test_observation_dwell_does_not_shoot_again_at_short_lived_animation():
    probe=VisualCombatProbe(reject_roi_boundary=True,shot_interval_frames=10)
    frame=picture();empty=np.zeros_like(frame)
    shots=[probe.act(frame if step<14 else empty)[6] for step in range(21)]
    assert sum(shots)==1
    assert probe.last['kill_inferred'] is False
    # A persistent, still-visible target can be engaged again; no kill latch.
    probe.reset()
    assert [step for step in range(21) if probe.act(frame)[6]]==[5,15]
