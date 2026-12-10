import pytest
import torch
from test_navigation_unseen_backward import parent_fixture
from valorant_lab.navigation.travel import initialize_unseen_backward_candidate,frozen_digest,OUTPUT_VERSION
from valorant_lab.navigation.backward_constraint import enable_constraint,BackwardRowConstraint,VERSION


def candidate(monkeypatch):
    parent,args=parent_fixture(monkeypatch)
    with torch.no_grad():
        parent.heads[0].weight[:2].zero_()
        parent.heads[0].bias[:2].copy_(torch.tensor([0.,1.]))
    model,receipt=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    model,receipt=enable_constraint(model,receipt)
    return parent,model,receipt,args


def test_learning_changes_only_backward_despite_adamw_decay(monkeypatch):
    parent,model,receipt,args=candidate(monkeypatch)
    before={n:v.clone() for n,v in model.state_dict().items()};digest=frozen_digest(model)
    constraint=BackwardRowConstraint(model)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.15,weight_decay=.4)
    features=torch.zeros(2,256);features[:,0]=torch.tensor([2.,-2.]);labels=torch.tensor([2,1])
    model.eval();state_before=model(*args,encoded=True).state
    for _ in range(24):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model.heads[0](features),labels).backward()
        constraint.mask_gradients()
        assert not model.heads[0].weight.grad[:2].count_nonzero()
        opt.step();constraint.restore_fixed_rows()
    assert model.heads[0](features).argmax(-1).tolist()==[2,1]
    assert frozen_digest(model)==digest
    assert not torch.equal(model.heads[0].weight[2],before['heads.0.weight'][2])
    for name,value in model.state_dict().items():
        if name in ('heads.0.weight','heads.0.bias'):assert torch.equal(value[:2],before[name][:2])
        else:assert torch.equal(value,before[name])
    assert all(torch.equal(a,b) for a,b in zip(state_before,model(*args,encoded=True).state))
    assert model.schema=='navigation-direct-goal-v11'
    assert receipt['trainable']==['heads.0.weight','heads.0.bias']
    assert torch.equal(parent.heads[0].bias[:2],model.heads[0].bias[:2])


def test_saved_constraint_validates_retained_rows_and_other_heads(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.policy import sha256
    _,model,transfer,_=candidate(monkeypatch)
    saved=dict(schema=model.schema,architecture=model.architecture,model=model.state_dict(),seed=22,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=transfer['backward_initialization'],backward_constraint=VERSION,
            retained_rows_restored_each_step=True))
    path=tmp_path/'tiny-row.pt';torch.save(saved,path)
    loaded=load_direct_policy(path,sha256(path),'cpu');assert loaded.schema==model.schema
    for name in ('heads.0.bias','heads.3.bias'):
        old=saved['model'][name].clone();saved['model'][name][0]+=1;torch.save(saved,path)
        with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,sha256(path),'cpu')
        saved['model'][name].copy_(old)
    saved['travel_training'].pop('retained_rows_restored_each_step');torch.save(saved,path)
    with pytest.raises(ValueError,match='isolated backward'):load_direct_policy(path,sha256(path),'cpu')
