"""Camera-quality diagnostics and an opt-in, train-only reward experiment.

Angles are diagnostics/reward targets only. They never enter observations,
select actions, change termination, or replace the engine's success counter.
"""
from __future__ import annotations

import math
import gymnasium as gym


def measured_pitch(info):
    # Older traces used pitch; the current bridge emits view_pitch.
    value = info.get('view_pitch', info.get('pitch'))
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 90:
        return None
    return float(value)


class CameraQuality:
    def __init__(self, *, step_seconds=.05, tolerance=10., hold_seconds=1.):
        if any(not math.isfinite(x) or x <= 0 for x in (step_seconds, tolerance, hold_seconds)):
            raise ValueError('Camera metric parameters must be finite and positive')
        self.dt, self.tolerance = step_seconds, tolerance
        self.required_steps = math.ceil(hold_seconds / step_seconds)
        self.steps = self.valid = self.near_steps = self.run = self.longest = 0
        self.first = self.first_hold = self.final = self.minimum = self.maximum = None

    def add(self, info):
        self.steps += 1
        pitch = measured_pitch(info)
        self.final = pitch
        if pitch is None:
            self.run = 0
            return
        self.valid += 1
        angle = abs(pitch)
        self.minimum = angle if self.minimum is None else min(self.minimum, angle)
        self.maximum = angle if self.maximum is None else max(self.maximum, angle)
        near = angle < self.tolerance
        self.near_steps += int(near)
        self.run = self.run + 1 if near else 0
        self.longest = max(self.longest, self.run)
        if near and self.first is None:
            self.first = self.steps
        if self.run >= self.required_steps and self.first_hold is None:
            self.first_hold = self.steps

    def summary(self, *, goal_success=False):
        complete = self.steps > 0 and self.valid == self.steps
        sustained = self.first_hold is not None if complete else None
        finish_near = abs(self.final) < self.tolerance if self.final is not None else None
        return dict(available=complete, measured_steps=self.valid, missing_steps=self.steps-self.valid,
            tolerance_degrees=self.tolerance, required_hold_steps=self.required_steps,
            first_near_level_step=self.first, first_sustained_step=self.first_hold,
            first_sustained_seconds=self.first_hold*self.dt if self.first_hold is not None else None,
            near_level_steps=self.near_steps, longest_near_level_seconds=self.longest*self.dt,
            sustained_near_level=sustained, final_pitch=self.final, final_near_level=finish_near,
            min_abs_pitch=self.minimum, max_abs_pitch=self.maximum,
            goal_and_sustained_level_finish=(bool(goal_success and sustained and finish_near) if complete else None))


class RecoveryReward(gym.Wrapper):
    """Only the recovery course, only train seeds. No positive idle reward.

    Best-so-far progress pays at most progress_scale per episode, so looking
    up/down cannot repeatedly collect it. The penalty is time-normalized.
    Success and all engine reward terms are retained separately for audit.
    """
    def __init__(self, env, *, progress_scale=1., off_level_cost=.02):
        super().__init__(env)
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
               for v in (progress_scale, off_level_cost)):
            raise ValueError('Recovery reward weights must be finite and nonnegative')
        config = env.unwrapped.config
        if config['id'] != 'lotus-recovery-v1':
            raise ValueError('Recovery reward only applies to the recovery training course')
        self.progress_scale, self.off_level_cost = progress_scale, off_level_cost
        self.time_scale = config['action_repeat'] / config['physics_hz'] / .05
        self.best_error = None
        self.total_bonus = self.total_cost = 0.

    @staticmethod
    def error(info):
        pitch = measured_pitch(info)
        if pitch is None:
            raise ValueError('Recovery reward requires measured view_pitch')
        return min(1., max(0., (abs(pitch)-10.)/50.))

    def reset(self, **kwargs):
        self.best_error = None
        observation, info = self.env.reset(**kwargs)
        seed = info.get('seed')
        if type(seed) is not int or not 0 <= seed < 100000:
            raise ValueError('Recovery reward must never run on validation/dev/test seeds')
        self.best_error = self.error(info)
        self.total_bonus = self.total_cost = 0.
        return observation, info

    def step(self, action):
        if self.best_error is None:
            raise RuntimeError('Reset recovery reward before stepping')
        observation, reward, terminated, truncated, info = self.env.step(action)
        error = self.error(info)
        progress = self.progress_scale * max(0., self.best_error-error)
        cost = -self.off_level_cost * error * self.time_scale
        self.best_error = min(self.best_error, error)
        self.total_bonus += progress
        self.total_cost += cost
        info = {**info, 'training_camera_reward': dict(engine_reward=reward,
            progress=progress, off_level=cost, total_progress=self.total_bonus,
            total_off_level=self.total_cost)}
        if terminated or truncated:
            self.best_error = None
        return observation, reward+progress+cost, terminated, truncated, info
