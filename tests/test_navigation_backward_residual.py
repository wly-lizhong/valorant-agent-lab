import copy
import pytest
import torch
from test_navigation_unseen_backward import parent_fixture
from valorant_lab.navigation.travel import initialize_unseen_backward_candidate,frozen_digest,OUTPUT_VERSION
from valorant_lab.navigation.backward_constraint import enable_constraint
from valorant_lab.navigation.backward_residual import initialize_candidate,BackwardResidual,VERSION


def sources(monkeypatch):
    root,args=parent_fixture(monkeypatch)
    parent,initial=initialize_unseen_backward_candidate(root,old_backward_frames=0,new_backward_frames=9)
    parent,_=enable_constraint(parent,initial)
    return parent,initial,args


def test_zero_init_and_inactive_path_exact_with_unchanged_memory(monkeypatch):
    parent,_,args=sources(monkeypatch);model,receipt=initialize_candidate(parent,23)
    parent.eval();model.eval();a=parent(*args,encoded=True);b=model(*args,encoded=True)
    assert receipt['new_parameters']==3348 and model.schema=='navigation-direct-goal-v12'
    assert all(torch.equal(v,w) for v,w in zip(a.logits,b.logits))
    assert all(torch.equal(v,w) for v,w in zip(a.state,b.state))
    assert torch.equal(a.actions,b.actions)
    before=frozen_digest(model)
    with torch.no_grad():
        for p in model.backward_residual.parameters():p.uniform_(-10,10)
    # Both inactive current action categories, with different actual previous
    # actions, retain every logit and memory even after arbitrary adaptation.
    for category in (0,1):
        labels=torch.tensor([category,0,1,4,4,0,0,0]).expand(args[0].shape[0],args[0].shape[1],8)
        parent.train();model.train()
        left=parent(*args,encoded=True,labels=labels,travel_training=True)
        right=model(*args,encoded=True,labels=labels,travel_training=True)
        assert all(torch.equal(v,w) for v,w in zip(left.logits,right.logits))
        assert all(torch.equal(v,w) for v,w in zip(left.state,right.state))
    assert frozen_digest(model)==before
    assert all(n.startswith('backward_residual.') for n,p in model.named_parameters() if p.requires_grad)
    with pytest.raises(ValueError):initialize_candidate(model,23)


def test_residual_learns_state_dependent_actions_and_rejects_frozen_tamper(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.policy import sha256
    module=BackwardResidual();features=torch.zeros(2,280);features[:,0]=torch.tensor([2.,-2.])
    backward=torch.tensor([2,2]);labels=torch.tensor([0,8])
    opt=torch.optim.AdamW(module.parameters(),lr=.1)
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(module(3,features,backward),labels).backward();opt.step()
    assert module(3,features,backward).argmax(-1).tolist()==[0,8]
    assert not module(3,features,torch.tensor([0,1])).count_nonzero()
    parent,initial,_=sources(monkeypatch);model,_=initialize_candidate(parent,23)
    saved=dict(schema=model.schema,architecture=model.architecture,model=model.state_dict(),seed=23,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],backward_residual=VERSION,
            all_parent_tensors_unchanged=True))
    path=tmp_path/'tiny-residual.pt';torch.save(saved,path)
    assert load_direct_policy(path,sha256(path),'cpu').schema==model.schema
    old=saved['model']['heads.0.bias'].clone();saved['model']['heads.0.bias'][2]+=1;torch.save(saved,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,sha256(path),'cpu')
    saved['model']['heads.0.bias'].copy_(old);saved['travel_training'].pop('backward_residual');torch.save(saved,path)
    with pytest.raises(ValueError,match='backward residual'):load_direct_policy(path,sha256(path),'cpu')
