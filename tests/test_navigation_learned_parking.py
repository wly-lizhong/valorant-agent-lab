import numpy as np
import pytest
import torch
from test_navigation_current_frame import fixture
from valorant_lab.navigation import policy
from valorant_lab.navigation.parking import LearnedParking,parking_labels,PARKING_LOGIT


def test_upgrade_freezes_parent_and_preserves_actions_memory_and_logits(monkeypatch):
    parent,args=fixture(monkeypatch);args[2][...,2].abs_()
    candidate,receipt=parent.with_parking(19);candidate.eval()
    assert receipt['new_parameters']==2 and candidate.schema=='navigation-direct-goal-v6'
    assert {n for n,p in candidate.named_parameters() if p.requires_grad}=={'parking.bias','parking.raw_slope'}
    a=parent(*args,encoded=True);b=candidate(*args,encoded=True)
    assert torch.equal(a.actions,b.actions)
    assert all(torch.equal(x,y) for x,y in zip(a.logits,b.logits))
    assert all(torch.equal(x,y) for x,y in zip(a.state,b.state))
    with pytest.raises(ValueError):candidate.with_parking(20)
    with pytest.raises(ValueError):candidate.with_current_frame(20)
    with pytest.raises(ValueError):candidate(*args,encoded=True,labels=args[3])
    with pytest.raises(ValueError):policy.masked_bc_loss(b,args[3],torch.ones((2,3),dtype=torch.bool),torch.ones((2,3),dtype=torch.bool))


def test_goal_change_releases_parking_without_memory_reset_and_future_is_causal(monkeypatch):
    parent,args=fixture(monkeypatch);candidate,_=parent.with_parking(19);candidate.eval()
    # A fixture coefficient, NOT a trained or default checkpoint.
    with torch.no_grad():candidate.parking.bias.fill_(10);candidate.parking.raw_slope.fill_(20)
    args[2][...,2]=torch.tensor([[.1,2.,.1],[.1,2.,.1]])/25
    a=parent(*args,encoded=True);b=candidate(*args,encoded=True)
    assert torch.equal(b.actions[:,0],torch.tensor(policy.NOOP).expand(2,8))
    assert torch.equal(b.actions[:,1],a.actions[:,1])
    assert all(torch.equal(x,y) for x,y in zip(a.state,b.state))
    changed=[v.clone() for v in args];changed[2][:,2,2]=3
    other=candidate(*changed,encoded=True)
    assert torch.equal(b.actions[:,:2],other.actions[:,:2])
    valid=torch.ones((2,3),dtype=torch.bool);valid[:,0]=False
    base=parent(*args,encoded=True,valid=valid);out=candidate(*args,encoded=True,valid=valid)
    assert torch.equal(base.actions[:,0],out.actions[:,0])


def test_only_valid_expert_labels_and_two_parameter_gradient():
    actions=np.tile([0,0,0,4,4,0,0,0],(4,1));actions[2,0]=1
    expert=np.array([False,True,True,True]);valid=np.array([True,False,True,True])
    labels,mask=parking_labels(actions,expert,valid,np.array([0,2,2,2]))
    assert mask.tolist()==[False,False,True,True] and labels.tolist()==[True,True,False,True]
    with pytest.raises(ValueError):parking_labels(actions,np.ones(4,dtype=bool),valid,np.array([0,2,2,2]))
    head=LearnedParking();distance=torch.tensor([0.,1.,2.,.1],requires_grad=True)
    logit=head(distance);loss=torch.nn.functional.binary_cross_entropy_with_logits(logit[mask],torch.tensor(labels[mask],dtype=torch.float32));loss.backward()
    assert distance.grad[:2].abs().sum()==0
    assert all(p.grad is not None for p in head.parameters())
    assert (head(torch.linspace(0,100,50)).diff()<0).all()
    assert (head(torch.linspace(0,100,50))<PARKING_LOGIT).all()


def test_loader_requires_explicit_v6_training_receipt(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION,HUD
    parent,args=fixture(monkeypatch);candidate,_=parent.with_parking(19)
    checkpoint=tmp_path/'small-fixture.pt'
    saved=dict(schema=candidate.schema,architecture=candidate.architecture,hud=HUD,observation=VERSION,
        input_channels=candidate.input_channels,seed=19,model=candidate.state_dict())
    torch.save(saved,checkpoint)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(checkpoint,policy.sha256(checkpoint),'cpu')
    saved['parking_training']=dict(head_gate_passed=True,parent_parameters_unchanged=True)
    torch.save(saved,checkpoint)
    loaded=load_direct_policy(checkpoint,policy.sha256(checkpoint),'cpu')
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in candidate.state_dict().items())
    saved['schema']='navigation-direct-goal-v1';torch.save(saved,checkpoint)
    with pytest.raises(ValueError,match='identity'):load_direct_policy(checkpoint,policy.sha256(checkpoint),'cpu')
