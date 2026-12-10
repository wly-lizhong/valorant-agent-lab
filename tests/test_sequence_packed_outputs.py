"""Execution-only packing must retain conditional actions, RNG and memory."""
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from test_sequence_policy import model
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.diagnostic_batch import BatchedSequenceActor


@pytest.mark.parametrize('seed',[None,713])
@pytest.mark.parametrize('shared',[False,True])
def test_packed_outputs_preserve_actions_probabilities_state_and_reset(model, seed, shared):
    args=dict(forward_sampling_seed=seed,share_visual=shared)
    a=BatchedSequenceActor(model,'cpu',**args)
    # Both paths use the exact same frozen weights/layout, as in runtime.
    # h/c, previous actions and RNG remain independently owned by each actor.
    b=BatchedSequenceActor(model,'cpu',packed_outputs=True,**args)
    frames=[np.full((150,280,3),v,np.uint8) for v in [17,33]]
    slots=[0] if shared else [0,1]
    for actor in [a,b]:
        for slot in slots:actor.reset(slot,sampling_key=41+slot)
    first=None
    for _ in range(3):
        aa,ap=a.act(slots,frames[:len(slots)]);ba,bp=b.act(slots,frames[:len(slots)])
        assert aa.dtype==ba.dtype==np.int64
        np.testing.assert_array_equal(aa,ba);assert ap==bp
        if first is None:first=ba[0].copy()
        for slot in slots:
            assert all(torch.equal(x,y) for x,y in zip(a.states[slot],b.states[slot]))
            # Actual execution can differ from the proposal in either actor.
            a.acknowledge(slot,NOOP);b.acknowledge(slot,NOOP)
    b.reset(0,sampling_key=41);again,_=b.act([0],[frames[0]])
    np.testing.assert_array_equal(again[0],first)
