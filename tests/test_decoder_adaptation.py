import numpy as np
import pytest
import torch
from torch import nn
from valorant_lab.sequence.policy import ActionDecoder
from valorant_lab.sequence.contract import ACTION_SIZES,NOOP
from valorant_lab.sequence.decoder_adaptation import (
    NAVIGATION_HEADS,transition_window_mask,freeze_navigation_heads,
    frozen_decoder_context,decode_context,anchored_navigation_loss,
)


def fixture():
    torch.manual_seed(123)
    model=nn.Module();model.decoder=ActionDecoder(4).eval();model.untouched=nn.Linear(2,2)
    memory=torch.randn(5,1,2,2);previous=torch.tensor([NOOP]*5)
    return model.eval(),memory,previous


def test_frozen_context_matches_original_teacher_and_free_decode():
    model,m,p=fixture();context=frozen_decoder_context(model.decoder,m,p)
    labels=torch.stack([torch.randint(n,(5,)) for n in ACTION_SIZES],1)
    for a in [None,labels]:
        original,oa=model.decoder(m,p,torch.zeros(5,dtype=torch.long),labels=a)
        cached,ca=decode_context(model.decoder,context,labels=a)
        assert torch.equal(oa,ca)
        for x,y in zip(original,cached):torch.testing.assert_close(x,y,rtol=0,atol=0)
    with pytest.raises(ValueError):frozen_decoder_context(model.decoder.train(),m,p)


def test_transition_mask_keeps_context_nonexpert_and_stop_events():
    a=np.array([NOOP]*12);a[2:4,0]=1;a[6:9,0]=1
    expert=np.ones(12,dtype=bool);expert[:5]=False
    valid=np.ones(12,dtype=bool);valid[-1]=False
    before=a.copy();mask=transition_window_mask(a,expert,valid,radius=1)
    assert np.array_equal(np.flatnonzero(mask),[5,6,7,8,9,10])
    assert np.array_equal(before,a) and not mask[:5].any()
    assert transition_window_mask(a,expert,valid,radius=0)[9]  # release is a real label
    with pytest.raises(ValueError):transition_window_mask(a,expert.astype(int),valid)


def test_only_final_navigation_layers_update_and_teacher_has_no_gradient():
    model,m,p=fixture();context=frozen_decoder_context(model.decoder,m,p)
    teacher_logits,teacher_actions=decode_context(model.decoder,context)
    teacher_logits=[v.detach().clone().requires_grad_(True) for v in teacher_logits]
    parameters=freeze_navigation_heads(model)
    original={k:v.clone() for k,v in model.state_dict().items()}
    actions=teacher_actions.clone();actions[:,0]=(actions[:,0]+1)%3
    expert=torch.tensor([False,True,True,True,False]);valid=torch.ones(5,dtype=torch.bool)
    loss,parts=anchored_navigation_loss(model.decoder,context,actions,expert,valid,context,teacher_actions,teacher_logits)
    assert abs(float(parts['anchor_kl']))<1e-6
    opt=torch.optim.SGD(parameters,lr=.1);opt.zero_grad();loss.backward();opt.step()
    assert all(v.grad is None for v in teacher_logits)
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v,original[k])]
    assert changed and all(any(k.startswith(f'decoder.heads.{h}.') for h in NAVIGATION_HEADS) for k in changed)
    # Altering only masked expert labels must not affect the loss.
    altered=actions.clone();altered[~expert,0]=(altered[~expert,0]+1)%3
    first=anchored_navigation_loss(model.decoder,context,actions,expert,valid,context,teacher_actions,teacher_logits)[0]
    second=anchored_navigation_loss(model.decoder,context,altered,expert,valid,context,teacher_actions,teacher_logits)[0]
    torch.testing.assert_close(first,second,rtol=0,atol=0)


def test_anchor_penalizes_changed_conditional_policy_and_rejects_missing_expert():
    model,m,p=fixture();context=frozen_decoder_context(model.decoder,m,p)
    values,actions=decode_context(model.decoder,context);teacher=[x.detach().clone() for x in values]
    with torch.no_grad():model.decoder.heads[0].bias[0]+=2
    mask=torch.ones(5,dtype=torch.bool)
    _,parts=anchored_navigation_loss(model.decoder,context,actions,mask,mask,context,actions,teacher)
    assert parts['anchor_kl']>.01
    with pytest.raises(ValueError):anchored_navigation_loss(model.decoder,context,actions,~mask,mask,context,actions,teacher)
