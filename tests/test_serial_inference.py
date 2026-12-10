import numpy as np
import pytest
from valorant_lab.sequence.serial_inference import SerialInferenceActor


class PerSlot:
    def __init__(self):self.states={};self.pending=set();self.calls=[];self.last={}
    def reset(self,s):self.states[s]=0;self.pending.discard(s)
    def act(self,slots,frames):
        assert len(slots)==1
        s=slots[0];assert s not in self.pending
        self.calls.append(s);self.pending.add(s);self.last[s]=dict(counter=self.states[s])
        return np.full((1,8),self.states[s],np.int64),[[float(self.states[s])]]
    def acknowledge(self,s,a):self.states[s]+=int(a[0]);self.pending.remove(s)


def test_parallel_env_adapter_never_changes_model_batch_or_acknowledges_unexecuted_actions():
    base=PerSlot();actor=SerialInferenceActor(base)
    for s in [5,2]:actor.reset(s)
    a,p=actor.act([5,2],[None,None])
    assert base.calls==[5,2] and base.pending=={5,2} and a.shape==(2,8)
    actor.acknowledge(2,[3]*8);actor.acknowledge(5,[1]*8)
    a,p=actor.act([2,5],[None,None])
    assert a[:,0].tolist()==[3,1] and p==[[3.],[1.]]
    assert actor.last[2]['counter']==3


def test_rejects_duplicate_slots_before_partial_prediction():
    base=PerSlot();actor=SerialInferenceActor(base);actor.reset(0)
    with pytest.raises(ValueError):actor.act([0,0],[None,None])
    assert base.calls==[] and base.pending==set()
