import math
import pytest
import torch
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.decoder_search import exact_joint_diagnostic
from valorant_lab.sequence.contract import NOOP,ACTION_SIZES

def example(related=True):
    d=ActionDecoder(4,related=related).eval()
    with torch.no_grad():
        for p in d.parameters():p.zero_()
        d.heads[0].bias.copy_(torch.tensor([.60,.39,.01]).log())
        for i in range(2,8):d.heads[i].bias[NOOP[i]]=7.
        if related:
            d.current[0].weight[1,0]=1.
            d.heads[1].weight[0,128]=4.6
    return d,torch.zeros(1,1,2,2),torch.tensor([NOOP]),torch.zeros(1,dtype=torch.long)

def test_exact_search_can_reveal_greedy_dependency_failure_without_forcing_activity():
    d,m,p,g=example();r=exact_joint_diagnostic(d,m,p,g)
    assert len(r['actions'])==math.prod(ACTION_SIZES)
    assert r['greedy_action'][0]==0 and r['best_action'][0]==1
    assert r['best_log_probability']>r['greedy_log_probability']+.5
    assert abs(float(r['allowed_log_mass']))<1e-5
    with torch.inference_mode():
        logits,_=d(m,p,g,labels=r['best_action'][None])
        independent=sum(v.log_softmax(-1)[0,r['best_action'][i]] for i,v in enumerate(logits))
    torch.testing.assert_close(independent,r['best_log_probability'])

def test_independent_heads_need_no_changed_action_and_fire_constraint_keeps_mass():
    d,m,p,g=example(False)
    with torch.no_grad():d.heads[6].bias.copy_(torch.tensor([.2,.8]).log())
    full=exact_joint_diagnostic(d,m,p,g)
    assert torch.equal(full['best_action'],full['greedy_action'])
    limited=exact_joint_diagnostic(d,m,p,g,fire_zero=True)
    assert len(limited['actions'])==math.prod(ACTION_SIZES)//2
    assert (limited['actions'][:,6]==0).all()
    assert abs(float(limited['allowed_log_mass'])-math.log(.2))<1e-5
    # Scoring a prohibited greedy action is only a diagnostic, not permission.
    assert limited['greedy_action'][6]==1

def test_rejects_training_or_invalid_history_without_changing_weights():
    d,m,p,g=example();before={k:v.clone() for k,v in d.state_dict().items()}
    exact_joint_diagnostic(d,m,p,g)
    for k,v in d.state_dict().items():assert torch.equal(v,before[k])
    with pytest.raises(ValueError):exact_joint_diagnostic(d.train(),m,p,g)
    d.eval()
    with pytest.raises(ValueError):exact_joint_diagnostic(d,m.repeat(2,1,1,1),p,g)
    with pytest.raises(ValueError):exact_joint_diagnostic(d,m,p,g+1)
    with pytest.raises(ValueError):exact_joint_diagnostic(d,m,p*0-1,g)
