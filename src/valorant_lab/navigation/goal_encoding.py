"""Versioned, player-visible goal representation; never an action controller.

Input remains direct-goal-features-v1. Relative geometry is derived exclusively
from its public goal and pixel localization. No route, waypoint, success flag,
engine state, or action label is accepted. RGB/minimap still enter the policy.
"""
import math
import torch

RELATIVE_VERSION='relative-multiscale-v1'


def relative_feedback_features(goals):
    if goals.shape[-1]!=16:raise ValueError('Expected public direct-goal-features-v1')
    forward=goals[...,0]*25
    right=goals[...,1]*25
    distance=goals[...,2]*25
    # Smooth distances at three explicit metre scales, not a hard stop/move
    # override. The learned decoder retains all legal classes, including NOOP.
    near=distance/(distance+.5)
    values=(torch.tanh(forward/2),torch.tanh(right/2),torch.log1p(distance)/math.log(26),
        goals[...,3],goals[...,4],torch.tanh(forward/.5),torch.tanh(right/.5),
        near,distance/(distance+2),distance/(distance+8),near*goals[...,4],
        goals[...,11],goals[...,12],goals[...,13],goals[...,14],goals[...,15])
    return torch.stack(values,-1)
