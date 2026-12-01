import json
import math
import numpy as np
import pytest
import gymnasium as gym
from valorant_lab.view_recovery import CameraQuality, RecoveryReward, measured_pitch


def test_navigation_success_does_not_prove_recovery():
    camera = CameraQuality()
    for _ in range(300):
        camera.add({'view_pitch': 60.})
    result = camera.summary(goal_success=True)
    assert result['available'] and result['first_near_level_step'] is None
    assert result['sustained_near_level'] is False
    assert result['goal_and_sustained_level_finish'] is False


def test_hold_uses_contiguous_samples_and_reports_return_to_sky():
    camera = CameraQuality()
    for pitch in [60]+[0]*19+[11]+[0]*20+[60]:
        camera.add({'view_pitch': pitch})
    result = camera.summary(goal_success=True)
    assert result['first_sustained_step'] == 41
    assert result['longest_near_level_seconds'] == 1.
    assert result['sustained_near_level'] is True
    assert result['goal_and_sustained_level_finish'] is False
    assert measured_pitch({'view_pitch': 60, 'pitch':0}) == 60


def test_missing_angles_never_silently_pass():
    camera = CameraQuality()
    for _ in range(20): camera.add({'view_pitch':0})
    camera.add({})
    result = camera.summary(goal_success=True)
    assert result['available'] is False and result['missing_steps'] == 1
    assert result['sustained_near_level'] is None
    assert measured_pitch({'view_pitch': float('nan')}) is None


class Fake(gym.Env):
    config = dict(id='lotus-recovery-v1', action_repeat=3, physics_hz=60)
    observation_space = gym.spaces.Box(0,255,(2,2,3),dtype=np.uint8)
    action_space = gym.spaces.Discrete(2)
    def __init__(self):
        self.frame = np.zeros((2,2,3),np.uint8)
        self.pitch = 60
    def reset(self, *, seed=42, **unused):
        return self.frame, dict(seed=seed, view_pitch=60)
    def step(self, action):
        self.action = action
        self.info = dict(view_pitch=self.pitch, is_success=True, reward_terms={'completion':5})
        return self.frame, 5., True if self.pitch==9 else False, False, self.info


def test_reward_no_oracle_input_no_success_rewrite_and_no_oscillation_farming():
    base=Fake(); env=RecoveryReward(base)
    obs,_=env.reset(); assert obs is base.frame
    total_progress=0
    for angle in [40,60,40,60,20,60,20,9]:
        base.pitch=angle
        obs,reward,done,truncated,info=env.step(1)
        details=info['training_camera_reward']
        total_progress += details['progress']
        assert obs is base.frame and base.action==1
        assert info['is_success'] and info['reward_terms']==base.info['reward_terms']
        assert 'training_camera_reward' not in base.info
        assert reward==5+details['progress']+details['off_level'] and not truncated
    assert total_progress==pytest.approx(1.) and done
    with pytest.raises(RuntimeError): env.step(1)
    env.reset(); base.pitch=40
    assert env.step(0)[4]['training_camera_reward']['total_progress']==pytest.approx(.4)


@pytest.mark.parametrize('seed',[100000,200144,300000,-1])
def test_reward_refuses_nontrain_seed(seed):
    with pytest.raises(ValueError,match='never run'): RecoveryReward(Fake()).reset(seed=seed)


def test_zero_weights_exact_control_and_time_normalization():
    base=Fake(); env=RecoveryReward(base,progress_scale=0.,off_level_cost=0.)
    env.reset(); assert env.step(0)[1]==5.
    base.config={**base.config,'action_repeat':6}
    env=RecoveryReward(base,progress_scale=0.,off_level_cost=.02)
    env.reset(); assert env.step(0)[1]==pytest.approx(4.96)
    with pytest.raises(ValueError): RecoveryReward(Fake(),progress_scale=math.nan)
