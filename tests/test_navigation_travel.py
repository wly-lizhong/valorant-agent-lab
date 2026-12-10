import pytest
import torch
from test_navigation_current_frame import fixture
from valorant_lab.navigation import policy
from valorant_lab.navigation.travel import action_supervision,frozen_digest,TRAINABLE,VERSION,FORWARD_VERSION


def test_migration_and_training_keep_parking_memory_and_causal_history(monkeypatch):
    original,args=fixture(monkeypatch);args[2][...,2]=1.
    parent,_=original.with_parking(21);model,receipt=parent.with_travel_conditioning(22)
    parent.eval();model.eval();old=parent(*args,encoded=True);new=model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v7' and receipt['parent_parameters_identical']
    assert torch.equal(old.actions,new.actions)
    assert all(torch.equal(x,y) for x,y in zip(old.logits,new.logits))
    assert all(torch.equal(x,y) for x,y in zip(old.state,new.state))
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={n for n,p in model.named_parameters() if n.startswith(TRAINABLE)}
    before=frozen_digest(model);model.train();labels=args[3].clone();labels[:,:,0]=1;labels[:,:,3]=7
    with pytest.raises(ValueError):model(*args,encoded=True,labels=labels)
    out=model(*args,encoded=True,labels=labels,travel_training=True)
    expert=torch.tensor([[False,True,True],[False,False,False]]);valid=torch.tensor([[True,True,False],[True,True,True]])
    for v in out.logits:v.retain_grad()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    policy.masked_bc_loss(out,labels,expert,valid).backward()
    assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
    for v in out.logits:assert not v.grad[~(expert&valid)].any()
    opt.step();assert frozen_digest(model)==before
    changed=[v.clone() for v in args];changed[2][:,2]+=10
    a=model(*args,encoded=True);b=model(*changed,encoded=True)
    assert torch.equal(a.actions[:,:2],b.actions[:,:2])
    with pytest.raises(ValueError):model.with_travel_conditioning(23)


def test_terminal_mask_keeps_stopped_turning_and_real_expert_boundaries():
    actions=torch.tensor(policy.NOOP).expand(1,6,8).clone()
    actions[0,1,3]=7;actions[0,2,0]=1
    expert=torch.tensor([[True,True,True,False,True,True]])
    valid=torch.tensor([[True,True,True,True,False,True]])
    goals=torch.zeros(1,6,16);goals[:,:,2]=.4/25
    all_mask=action_supervision(actions,expert,valid,goals,mode='all-expert')
    mask=action_supervision(actions,expert,valid,goals,mode='nonterminal-expert')
    assert all_mask.tolist()==[[True,True,True,False,False,True]]
    assert mask.tolist()==[[False,True,True,False,False,False]]
    goals[0,5,2]=2./25
    with pytest.raises(ValueError,match='Nonterminal'):action_supervision(actions,expert,valid,goals,mode='nonterminal-expert')


@pytest.mark.parametrize('scope',[VERSION,FORWARD_VERSION])
def test_travel_checkpoint_cannot_reuse_v6_proof(monkeypatch,tmp_path,scope):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    parent,_=fixture(monkeypatch);parent,_=parent.with_parking(21);model,_=parent.with_travel_conditioning(22,scope=scope)
    saved=dict(schema=model.schema,architecture=model.architecture,model=model.state_dict(),seed=22,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        parking_training=dict(head_gate_passed=True,parent_parameters_unchanged=True))
    path=tmp_path/'small-v7.pt';torch.save(saved,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,policy.sha256(path),'cpu')
    saved['travel_training']=dict(version=scope,mode='all-expert',frozen_parameters_unchanged=True,
        frozen_sha256=frozen_digest(model),parking_parent_verified=True)
    torch.save(saved,path);loaded=load_direct_policy(path,policy.sha256(path),'cpu')
    assert frozen_digest(loaded)==frozen_digest(model)
    saved['model']['parking.bias']+=1;torch.save(saved,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,policy.sha256(path),'cpu')


def test_forward_scope_changes_only_forward_parameters_and_preserves_parent_at_start(monkeypatch):
    from valorant_lab.navigation.travel import FORWARD_VERSION,validate_receipt
    original,args=fixture(monkeypatch);args[2][...,2]=1.
    parent,_=original.with_parking(21);model,receipt=parent.with_travel_conditioning(22,scope=FORWARD_VERSION)
    assert model.schema=='navigation-direct-goal-v8'
    assert receipt['trainable']==['heads.0.weight','heads.0.bias']
    parent.eval();model.eval();a=parent(*args,encoded=True);b=model(*args,encoded=True)
    assert torch.equal(a.actions,b.actions) and all(torch.equal(x,y) for x,y in zip(a.logits,b.logits))
    before={k:v.clone() for k,v in model.state_dict().items()};digest=frozen_digest(model)
    model.train();labels=args[3].clone();labels[:,:,0]=1
    out=model(*args,labels=labels,encoded=True,travel_training=True)
    mask=torch.ones(labels.shape[:2],dtype=torch.bool)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    policy.masked_bc_loss(out,labels,mask,mask).backward()
    assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
    opt.step()
    changed={k for k,v in model.state_dict().items() if not torch.equal(v,before[k])}
    assert changed and changed<= {'heads.0.weight','heads.0.bias'} and frozen_digest(model)==digest
    proof=dict(version=FORWARD_VERSION,mode='all-expert',frozen_parameters_unchanged=True,
               frozen_sha256=digest,parking_parent_verified=True)
    validate_receipt(model,proof)
    with pytest.raises(ValueError,match='Unverified'):validate_receipt(model,{**proof,'version':VERSION})
