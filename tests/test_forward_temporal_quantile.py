from types import SimpleNamespace
import numpy as np
import pytest
import torch
from valorant_lab.sequence.diagnostic_batch import BatchedSequenceActor
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.combat_handoff import CombatHandoff
from valorant_lab.sequence.visual_combat_probe import VisibleTarget

def actor(period):
    m=SimpleNamespace();m.to=lambda device:m;m.eval=lambda:m
    return BatchedSequenceActor(m,'cpu',forward_sampling_seed=12077,forward_sampling_period=period)

def test_period_one_preserves_exact_rng_and_period_three_reuses_quantile_only():
    a=actor(1);b=actor(3);a.reset(0,sampling_key=41);b.reset(0,sampling_key=41)
    ref=np.random.default_rng(np.random.SeedSequence([12077,41]));expected=[ref.random() for _ in range(3)]
    assert [a._forward_uniform(0) for _ in range(3)]==expected
    assert [b._forward_uniform(0) for _ in range(9)]==[x for x in expected for _ in range(3)]
    b.reset(0,sampling_key=41);assert b._forward_uniform(0)==expected[0]
    b.reset(1,sampling_key=42);one=b._forward_uniform(1)
    b._forward_uniform(0);assert b._forward_uniform(1)==one
    with pytest.raises(ValueError):actor(2)

def test_unchanged_quantile_reacts_to_new_probability_and_conditions_other_heads():
    d=ActionDecoder(32).eval()
    with torch.no_grad():
        for p in d.parameters():p.zero_()
        d.current[0].weight[:,0]=torch.arange(3)
        d.heads[1].weight[1,128]=1.
        memory=torch.zeros(1,2,4,4);prior=torch.tensor(NOOP)[None];goal=torch.zeros(1,dtype=torch.long);u=torch.tensor([.5])
        d.heads[0].bias.copy_(torch.tensor([.1,.8,.1]).log())
        logits,go=d(memory,prior,goal,forward_uniforms=u)
        assert go[0,0]==1 and logits[1][0,1]==1
        d.heads[0].bias.copy_(torch.tensor([.8,.1,.1]).log())
        logits,stop=d(memory,prior,goal,forward_uniforms=u)
        assert stop[0,0]==0 and logits[1][0,1]==0

def test_visual_combat_can_interrupt_forward_on_next_observation():
    c=CombatHandoff(feedback_response='delayed-damped-associated-v1');nav=[1,0,0,4,4,0,0,0]
    rgb=np.zeros((144,256,3),np.uint8);target=VisibleTarget((122,65,134,90),(128,72),40)
    assert c.act(rgb,None,nav)[0]==1
    assert c.act(rgb,target,nav)[0]==0
