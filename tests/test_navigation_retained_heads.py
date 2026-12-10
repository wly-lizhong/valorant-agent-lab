import copy
import pytest
import torch
from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as residual_candidate,VERSION as RESIDUAL
from valorant_lab.navigation.retained_heads import initialize_candidate,VERSION
from valorant_lab.navigation.travel import frozen_digest,OUTPUT_VERSION


def test_retained_heads_preserve_all_initial_outputs_and_freeze_every_other_component(monkeypatch):
    base,_,args=sources(monkeypatch);parent,_=residual_candidate(base,23)
    with torch.no_grad():
        for p in parent.backward_residual.parameters():p.uniform_(-.2,.2)
    model,receipt=initialize_candidate(parent,23);parent.eval();model.eval()
    a=parent(*args,encoded=True);b=model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v13' and receipt['new_parameters']==0
    assert all(torch.equal(v,w) for v,w in zip(a.logits,b.logits))
    assert torch.equal(a.actions,b.actions) and all(torch.equal(v,w) for v,w in zip(a.state,b.state))
    assert all(n.startswith('heads.') for n,p in model.named_parameters() if p.requires_grad)
    frozen=frozen_digest(model);labels=torch.tensor([0,0,1,0,4,0,0,0]).expand(*args[0].shape[:2],8)
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    out=model(*args,encoded=True,labels=labels,travel_training=True)
    loss=sum(torch.nn.functional.cross_entropy(v.reshape(-1,v.shape[-1]),labels[:,:,i].reshape(-1)) for i,v in enumerate(out.logits))
    loss.backward();opt.step()
    assert frozen_digest(model)==frozen
    assert any(not torch.equal(v,parent.state_dict()[n]) for n,v in model.state_dict().items() if n.startswith('heads.'))
    with pytest.raises(ValueError):initialize_candidate(model,23)


def test_v13_receipt_is_explicit_and_rejects_frozen_residual_tamper(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.policy import sha256
    base,initial,_=sources(monkeypatch);parent,_=residual_candidate(base,23);model,_=initialize_candidate(parent,23)
    saved=dict(schema=model.schema,architecture=model.architecture,model=copy.deepcopy(model.state_dict()),seed=23,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],backward_residual=RESIDUAL,
            head_continuation=VERSION,non_head_parameters_unchanged=True,backward_residual_retained=True))
    path=tmp_path/'tiny-retained-heads.pt';torch.save(saved,path)
    assert load_direct_policy(path,sha256(path),'cpu').schema==model.schema
    changed=copy.deepcopy(saved);changed['model']['backward_residual.heads.3.bias'][0]+=1;torch.save(changed,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['travel_training'].pop('head_continuation');torch.save(changed,path)
    with pytest.raises(ValueError,match='head continuation'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['travel_training']['all_parent_tensors_unchanged']=True;torch.save(changed,path)
    with pytest.raises(ValueError,match='head continuation'):load_direct_policy(path,sha256(path),'cpu')
