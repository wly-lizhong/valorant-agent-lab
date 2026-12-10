from types import SimpleNamespace
import numpy as np
import pytest
import torch
from valorant_lab.sequence.diagnostic_batch import BatchedSequenceActor
from valorant_lab.sequence.contract import ACTION_SIZES


class TinyPolicy(torch.nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def encode(self,rgb):
        self.calls+=1
        return rgb.float().mean((1,2,3))[:,None,None,None].expand(-1,112,10,18)
    def forward(self,frames,previous,*,state,encoded=False):
        x=frames[:,0] if encoded else self.encode(frames[:,0])
        after=tuple(t+x.mean((1,2,3))[:,None,None,None] for t in state)
        actions=previous.clone()
        logits=[torch.zeros(len(x),1,n) for n in ACTION_SIZES]
        return SimpleNamespace(actions=actions,logits=logits,state=after)


def test_current_frame_feature_reuse_preserves_memory_and_invalidates_at_ack_and_reset():
    rgb=np.full((144,256,3),17,np.uint8)
    original=BatchedSequenceActor(TinyPolicy(),'cpu')
    shared=BatchedSequenceActor(TinyPolicy(),'cpu',share_visual=True)
    for actor in (original,shared):actor.reset(4)
    a,p=original.act([4],[rgb]);b,q=shared.act([4],[rgb])
    assert np.array_equal(a,b) and p==q
    assert all(torch.equal(x,y) for x,y in zip(original.states[4],shared.states[4]))
    pixels,spatial=shared.visual_context([4]);assert pixels.shape==(1,3,144,256) and spatial.shape==(1,112,10,18)
    assert shared.model.calls==1
    with pytest.raises(ValueError):shared.visual_context([5])
    shared.acknowledge(4,b[0])
    with pytest.raises(ValueError):shared.visual_context([4])
    shared.act([4],[rgb]);shared.reset(4)
    with pytest.raises(ValueError):shared.visual_context([4])


def test_shared_vision_rejects_other_decoding_contracts():
    with pytest.raises(ValueError):BatchedSequenceActor(TinyPolicy(),'cpu',share_visual=True,look_active_first=True)
