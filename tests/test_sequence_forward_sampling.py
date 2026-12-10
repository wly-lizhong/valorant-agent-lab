"""Forward probability decoding is opt-in, causal and episode-local."""
import copy
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from test_sequence_policy import model
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.diagnostic_batch import BatchedSequenceActor
from valorant_lab.sequence.combat_handoff import BatchedCombatActor


def test_exact_categorical_boundaries_and_downstream_condition():
    d=ActionDecoder(32).eval()
    with torch.no_grad():
        for p in d.parameters():p.zero_()
        d.heads[0].bias.copy_(torch.tensor([.25,.5,.25]).log())
        d.current[0].weight[:,0]=torch.arange(3)
        d.heads[1].weight[1,128]=1.
    memory=torch.zeros(4,2,4,4);prior=torch.tensor(NOOP).repeat(4,1);goal=torch.zeros(4,dtype=torch.long)
    before=torch.get_rng_state().clone()
    logits,a=d(memory,prior,goal,forward_uniforms=torch.tensor([0.,.25,.749,.999]))
    assert a[:,0].tolist()==[0,1,1,2]
    assert logits[1][:,1].tolist()==[0.,1.,1.,2.]
    assert torch.equal(before,torch.get_rng_state())
    plain,greedy=d(memory,prior,goal)
    explicit,off=d(memory,prior,goal,forward_uniforms=None)
    assert torch.equal(greedy,off) and all(torch.equal(x,y) for x,y in zip(plain,explicit))


def test_no_expert_labels_invalid_draws_or_mixed_experiments():
    d=ActionDecoder(32).eval();x=torch.zeros(1,2,4,4);p=torch.tensor(NOOP)[None];g=torch.zeros(1,dtype=torch.long)
    for draw in [torch.tensor([1.]),torch.tensor([-.1]),torch.tensor([float('nan')]),torch.tensor([0]),torch.zeros(1,1)]:
        with pytest.raises(ValueError):d(x,p,g,forward_uniforms=draw)
    for kwargs in [dict(labels=p),dict(look_uniforms=torch.zeros(1,2)),dict(look_active_first=True)]:
        with pytest.raises(ValueError):d(x,p,g,forward_uniforms=torch.zeros(1),**kwargs)


def test_episode_rng_reset_order_and_actual_acknowledgment(model):
    frame=np.zeros((150,280,3),np.uint8)
    a=BatchedSequenceActor(model,'cpu',forward_sampling_seed=12077)
    b=BatchedSequenceActor(copy.deepcopy(model),'cpu',forward_sampling_seed=12077)
    for actor in [a,b]:
        actor.reset(1,sampling_key=41);actor.reset(2,sampling_key=42)
    before=torch.get_rng_state().clone();first=None
    for t in range(3):
        aa,_=a.act([1,2],[frame,frame]);bb,_=b.act([2,1],[frame,frame]);np.testing.assert_array_equal(aa,bb[::-1])
        if first is None:first=aa[0].copy()
        with pytest.raises(ValueError):a.act([1],[frame])
        # The simulator may execute a combat override, not this proposal.
        for slot in [1,2]:
            a.acknowledge(slot,np.array(NOOP));b.acknowledge(slot,np.array(NOOP))
        assert np.array_equal(a.previous[1],NOOP)
    a.reset(1,sampling_key=41);again,_=a.act([1],[frame]);np.testing.assert_array_equal(again[0],first)
    assert torch.equal(before,torch.get_rng_state())


def test_shared_visual_and_combat_reset_preserve_sampling_key(model):
    frame=np.full((150,280,3),17,np.uint8)
    nav=BatchedSequenceActor(model,'cpu',forward_sampling_seed=12077,share_visual=True)
    class Detector:
        last=[{}]
        policy=model
        def predict_with_features(self,*args):return [None]
    # Reset forwarding is part of the hybrid wrapper, before any detector call.
    actor=BatchedCombatActor(nav,Detector());actor.reset(7,sampling_key=41)
    normal=BatchedSequenceActor(copy.deepcopy(model),'cpu',forward_sampling_seed=12077);normal.reset(7,sampling_key=41)
    sampled,probs=nav.act([7],[frame]);a,q=normal.act([7],[frame]);np.testing.assert_array_equal(sampled,a);assert probs==q
    pixels,spatial=nav.visual_context([7]);assert pixels.shape[0]==spatial.shape[0]==1
    nav.acknowledge(7,np.array(NOOP))
    with pytest.raises(ValueError):nav.visual_context([7])
    for kwargs in [dict(forward_sampling_seed=True),dict(forward_sampling_seed=-1),dict(forward_sampling_seed=1,look_sampling_seed=1)]:
        with pytest.raises(ValueError):BatchedSequenceActor(model,'cpu',**kwargs)
