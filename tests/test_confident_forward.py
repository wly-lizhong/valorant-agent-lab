"""The optional forward confidence rule preserves uncertainty and action coupling."""
import pytest
torch=pytest.importorskip('torch')
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.contract import NOOP

def decoder(probabilities):
    result=ActionDecoder(4).eval()
    with torch.no_grad():
        for p in result.parameters():p.zero_()
        result.heads[0].bias.copy_(torch.tensor(probabilities).log())
        result.current[0].weight[:,0]=torch.arange(3)
        result.heads[1].weight[1,128]=1.
    return result

def call(d,draw,**kwargs):
    return d(torch.zeros(1,1,2,2),torch.tensor(NOOP)[None],torch.zeros(1,dtype=torch.long),
             forward_uniforms=torch.tensor([draw],dtype=torch.float64),**kwargs)

def test_high_confidence_uses_selected_forward_for_later_heads_without_rng():
    d=decoder([.05,.94,.01]);before=torch.get_rng_state().clone()
    old,a=call(d,.01);new,b=call(d,.01,forward_confidence=.9)
    assert a[0,0]==0 and b[0,0]==1
    assert old[1][0,1]==0 and new[1][0,1]==1
    assert torch.equal(old[0],new[0]) and torch.equal(before,torch.get_rng_state())

@pytest.mark.parametrize('probabilities,draw',[
    ([.10,.89,.01],.01),([.10,.89,.01],.999),([.99,.009,.001],.995)
])
def test_uncertain_or_rare_start_still_follows_original_sample(probabilities,draw):
    d=decoder(probabilities);a,x=call(d,draw);b,y=call(d,draw,forward_confidence=.9)
    assert torch.equal(x,y) and all(torch.equal(i,j) for i,j in zip(a,b))

def test_default_off_is_identical_and_invalid_combination_rejected():
    d=decoder([.05,.94,.01]);a,x=call(d,.01);b,y=call(d,.01,forward_confidence=None)
    assert torch.equal(x,y) and all(torch.equal(i,j) for i,j in zip(a,b))
    for value in [True,.5,.95,float('nan')]:
        with pytest.raises(ValueError):call(d,.01,forward_confidence=value)
    with pytest.raises(ValueError):
        d(torch.zeros(1,1,2,2),torch.tensor(NOOP)[None],torch.zeros(1,dtype=torch.long),forward_confidence=.9)

