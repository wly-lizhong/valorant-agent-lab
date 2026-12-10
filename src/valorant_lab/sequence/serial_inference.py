"""Parallel environment adapter retaining exact single-image policy calls."""
import numpy as np


class SerialInferenceActor:
    def __init__(self,actor):self.actor=actor

    @property
    def last(self):return getattr(self.actor,'last',{})

    def reset(self,slot,**kwargs):self.actor.reset(slot,**kwargs)

    def act(self,slots,frames):
        if not slots or len(set(slots))!=len(slots) or len(slots)!=len(frames):
            raise ValueError('Unique aligned environment requests required')
        actions=[];probabilities=[]
        for slot,frame in zip(slots,frames):
            a,p=self.actor.act([slot],[frame])
            if len(a)!=1 or len(p)!=1:raise ValueError('Single-image actor contract')
            actions.append(a[0].copy());probabilities.append(p[0])
        return np.stack(actions),probabilities

    def acknowledge(self,slot,actual_action):self.actor.acknowledge(slot,actual_action)
