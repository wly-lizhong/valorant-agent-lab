"""Training-only event weights over complete, actual demonstration histories.

Never infer events from a minibatch cut or supply these labels to the actor.
The first expert action after an unsupervised prefix is an event; later events
compare the target with the *actually executed* previous action.
"""
import numpy as np


def expert_action_events(actions, previous, expert, valid):
    actions=np.asarray(actions);previous=np.asarray(previous)
    expert=np.asarray(expert,dtype=bool);valid=np.asarray(valid,dtype=bool)
    if (actions.ndim!=2 or actions.shape[1]!=8 or previous.shape!=actions.shape
            or expert.shape!=(len(actions),) or valid.shape!=expert.shape):
        raise ValueError('Whole aligned navigation trajectory required')
    supervised=expert&valid
    prior=np.concatenate((np.zeros(1,dtype=bool),supervised[:-1])) if len(supervised) else supervised
    changed=(actions[:,:4]!=previous[:,:4]).any(axis=1)
    return supervised&(changed|~prior)


def event_multipliers(actions,previous,expert,valid,factor=1.):
    if not np.isfinite(factor) or not 1<=factor<=8:raise ValueError('Event weight must be in [1,8]')
    events=expert_action_events(actions,previous,expert,valid)
    return np.where(events,np.float32(factor),np.float32(1.))
