from types import SimpleNamespace
import pytest
import torch
from valorant_lab.navigation.retention import retained_correction_loss


def inputs():
    torch.manual_seed(7)
    logits=[torch.randn(4,3,n,requires_grad=True) for n in (3,3,3,9)]
    teacher=[torch.randn_like(x,requires_grad=True) for x in logits]
    actions=torch.zeros((4,3,8),dtype=torch.long);actions[:,:,3:5]=4
    expert=torch.tensor([[False,True,True]]*4);valid=torch.ones_like(expert)
    weights=torch.ones((4,3));old=torch.tensor([True,True,True,False]);normalizers=((6.,6.),(2.,2.))
    return SimpleNamespace(logits=logits),SimpleNamespace(logits=teacher),actions,expert,valid,weights,torch.ones(9),old,normalizers


def test_anchor_only_old_valid_expert_and_never_updates_reference():
    x=list(inputs());loss,terms=retained_correction_loss(*x,anchor=1.)
    terms['kl'].backward()
    for student,ref in zip(x[0].logits,x[1].logits):
        assert torch.count_nonzero(student.grad[:3,1:])>0
        assert torch.count_nonzero(student.grad[:,0])==0
        assert torch.count_nonzero(student.grad[3])==0
        assert ref.grad is None


def test_same_reference_has_zero_anchor_and_ce_ignores_context():
    x=list(inputs());x[1]=SimpleNamespace(logits=[v.detach().clone() for v in x[0].logits])
    loss,terms=retained_correction_loss(*x,anchor=1.)
    assert abs(float(terms['kl']))<1e-7
    loss.backward()
    for v in x[0].logits:
        assert torch.count_nonzero(v.grad[:,0])==0
        assert torch.count_nonzero(v.grad[3,1:])>0


def test_fixed_frame_denominator_keeps_short_tail_proportional():
    x=list(inputs());base,_=retained_correction_loss(*x,anchor=0.)
    e=x[3].clone();x[3]=e;e[:,2]=False
    partial,_=retained_correction_loss(*x,anchor=0.)
    e[:]=False;e[:,2]=True
    rest,_=retained_correction_loss(*x,anchor=0.)
    torch.testing.assert_close(partial+rest,base)


def test_anchor_requires_reference_and_registered_strength():
    x=list(inputs());x[1]=None
    with pytest.raises(ValueError):retained_correction_loss(*x,anchor=1.)
    with pytest.raises(ValueError):retained_correction_loss(*x,anchor=2.)


def test_selective_anchor_preserves_expert_ce_and_only_removes_known_wrong_head_kl():
    x=list(inputs())
    for i,ref in enumerate(x[1].logits):
        with torch.no_grad():
            ref.fill_(-3);ref.scatter_(-1,x[2][:,:,i,None],3)
            ref[:,1].fill_(-3)
            wrong=(x[2][:,1,i]+1)%ref.shape[-1]
            ref[:,1].scatter_(-1,wrong[:,None],3)
    _,original=retained_correction_loss(*x,anchor=1.)
    _,selective=retained_correction_loss(*x,anchor=1.,anchor_mask='reference-correct-expert-heads-v1')
    torch.testing.assert_close(original['supervised'],selective['supervised'],rtol=0,atol=0)
    selective['kl'].backward(retain_graph=True)
    for student,ref in zip(x[0].logits,x[1].logits):
        assert torch.count_nonzero(student.grad[:3,2])>0
        assert torch.count_nonzero(student.grad[:3,1])==0
        assert torch.count_nonzero(student.grad[:,0])==0
        assert torch.count_nonzero(student.grad[3])==0
        assert ref.grad is None
        student.grad=None
    selective['supervised'].backward()
    assert all(torch.count_nonzero(v.grad[:3,1])>0 for v in x[0].logits)


def test_selective_anchor_all_correct_is_original_and_no_correct_is_finite_zero():
    x=list(inputs())
    for i,ref in enumerate(x[1].logits):
        with torch.no_grad():ref.fill_(-3);ref.scatter_(-1,x[2][:,:,i,None],3)
    full,original=retained_correction_loss(*x,anchor=1.)
    chosen,selective=retained_correction_loss(*x,anchor=1.,anchor_mask='reference-correct-expert-heads-v1')
    torch.testing.assert_close(full,chosen,rtol=0,atol=0)
    for i,ref in enumerate(x[1].logits):
        with torch.no_grad():ref.fill_(-3);ref.scatter_(-1,((x[2][:,:,i]+1)%ref.shape[-1])[...,None],3)
    loss,terms=retained_correction_loss(*x,anchor=1.,anchor_mask='reference-correct-expert-heads-v1')
    assert torch.isfinite(loss) and float(terms['kl'].detach())==0
    assert torch.count_nonzero(torch.autograd.grad(terms['supervised'],x[0].logits[0])[0])>0
    with pytest.raises(ValueError):retained_correction_loss(*x,anchor=1.,anchor_mask='implicit')


def test_variable_batches_keep_epoch_objective_and_gradient_mass():
    x=list(inputs())
    for j in (0,1):x[j]=SimpleNamespace(logits=[torch.cat((v,v[3:]),0) for v in x[j].logits])
    for j in (2,3,4,5):x[j]=torch.cat((x[j],x[j][3:]),0)
    x[7]=torch.tensor([True,True,True,False,False]);x[8]=((6.,6.),(4.,4.))
    full,_=retained_correction_loss(*x,anchor=1.,anchor_mask='reference-correct-expert-heads-v1')
    parts=[]
    for rows in ([0,1,3],[2,4]):
        y=list(x)
        for j in (0,1):y[j]=SimpleNamespace(logits=[v[rows] for v in x[j].logits])
        for j in (2,3,4,5,7):y[j]=x[j][rows]
        y[8]=((3.,3.),(2.,2.))
        parts.append(retained_correction_loss(*y,anchor=1.,anchor_mask='reference-correct-expert-heads-v1')[0])
    partitioned=sum(parts)/2
    torch.testing.assert_close(partitioned,full)
    a=torch.autograd.grad(full,x[0].logits,retain_graph=True)
    b=torch.autograd.grad(partitioned,x[0].logits)
    for first,second in zip(a,b):torch.testing.assert_close(first,second)
