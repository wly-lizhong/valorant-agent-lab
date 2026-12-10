import pytest
import torch
from test_navigation_current_frame import fixture
from valorant_lab.navigation.travel import initialize_output_candidate,frozen_digest,OUTPUT_VERSION


def test_output_scope_preserves_initial_state_and_only_updates_output_parameters(monkeypatch):
    original,args=fixture(monkeypatch);args[2][...,2]=1.
    parked,_=original.with_parking(21);parent,_=parked.with_travel_conditioning(22)
    model,receipt=initialize_output_candidate(parent);parent.eval();model.eval()
    a,b=parent(*args,encoded=True),model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v9' and receipt['initialized']==[]
    assert torch.equal(a.actions,b.actions)
    assert all(torch.equal(x,y) for x,y in zip(a.logits,b.logits))
    assert all(torch.equal(x,y) for x,y in zip(a.state,b.state))
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={n for n,p in model.named_parameters() if n.startswith('heads.')}
    before={n:v.clone() for n,v in model.state_dict().items()};parent_before={n:v.clone() for n,v in parent.state_dict().items()};digest=frozen_digest(model)
    model.train();labels=args[3].clone();labels[:,:,0]=2;labels[:,:,3]=0
    out=model(*args,encoded=True,labels=labels,travel_training=True)
    mask=torch.ones(labels.shape[:2],dtype=torch.bool)
    from valorant_lab.navigation.policy import masked_bc_loss
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    masked_bc_loss(out,labels,mask,mask).backward()
    assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
    opt.step()
    changed={n for n,v in model.state_dict().items() if not torch.equal(v,before[n])}
    assert changed and all(n.startswith('heads.') for n in changed)
    assert frozen_digest(model)==digest
    assert all(torch.equal(v,parent_before[n]) for n,v in parent.state_dict().items())


def test_output_receipt_roundtrip_cannot_hide_shared_parameter_change(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION,HUD
    from valorant_lab.navigation.policy import sha256
    original,_=fixture(monkeypatch);parked,_=original.with_parking(21);parent,_=parked.with_travel_conditioning(22)
    model,_=initialize_output_candidate(parent)
    saved=dict(schema=model.schema,architecture=model.architecture,model=model.state_dict(),seed=22,
        input_channels=model.input_channels,observation=VERSION,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_parameters_unchanged=True,
            frozen_sha256=frozen_digest(model),parking_parent_verified=True))
    p=tmp_path/'tiny-output.pt';torch.save(saved,p)
    loaded=load_direct_policy(p,sha256(p),'cpu');assert frozen_digest(loaded)==frozen_digest(model)
    saved['model']['fusion.0.bias']+=1;torch.save(saved,p)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(p,sha256(p),'cpu')


def test_output_scope_is_explicit_and_not_a_repeated_reset(monkeypatch):
    original,_=fixture(monkeypatch);parked,_=original.with_parking(21)
    with pytest.raises(ValueError):initialize_output_candidate(parked)
    parent,_=parked.with_travel_conditioning(22);child,_=initialize_output_candidate(parent)
    with pytest.raises(ValueError):initialize_output_candidate(child)
