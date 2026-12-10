import copy
import pytest
import torch
from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as residual_candidate,VERSION as RESIDUAL
from valorant_lab.navigation.retained_heads import VERSION as HEAD_VERSION
from valorant_lab.navigation.condition_adaptation import initialize_candidate,VERSION
from valorant_lab.navigation.travel import frozen_digest,OUTPUT_VERSION


def test_condition_scope_is_exact_parent_then_only_fusion_and_heads_change(monkeypatch):
    base,_,args=sources(monkeypatch);parent,_=residual_candidate(base,23)
    model,receipt=initialize_candidate(parent,23);parent.eval();model.eval()
    a=parent(*args,encoded=True);b=model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v14' and receipt['new_parameters']==0
    assert all(torch.equal(v,w) for v,w in zip(a.logits,b.logits))
    assert torch.equal(a.actions,b.actions) and all(torch.equal(v,w) for v,w in zip(a.state,b.state))
    assert all(n.startswith(('fusion.','heads.')) for n,p in model.named_parameters() if p.requires_grad)
    frozen=frozen_digest(model);labels=torch.tensor([0,0,1,0,4,0,0,0]).expand(*args[0].shape[:2],8)
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    out=model(*args,encoded=True,labels=labels,travel_training=True)
    loss=sum(torch.nn.functional.cross_entropy(v.reshape(-1,v.shape[-1]),labels[:,:,i].reshape(-1)) for i,v in enumerate(out.logits))
    loss.backward();opt.step()
    assert frozen_digest(model)==frozen
    for prefix in ('fusion.','heads.'):
        assert any(not torch.equal(v,parent.state_dict()[n]) for n,v in model.state_dict().items() if n.startswith(prefix))
    model.eval();after=model(*args,encoded=True)
    assert all(torch.equal(v,w) for v,w in zip(a.state,after.state))
    with pytest.raises(ValueError):initialize_candidate(model,23)


def test_condition_receipt_rejects_frozen_tamper_and_false_nonhead_claim(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.policy import sha256
    base,initial,_=sources(monkeypatch);parent,_=residual_candidate(base,23);model,_=initialize_candidate(parent,23)
    saved=dict(schema=model.schema,architecture=model.architecture,model=copy.deepcopy(model.state_dict()),seed=23,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],backward_residual=RESIDUAL,
            head_continuation=HEAD_VERSION,condition_adaptation=VERSION,
            unadapted_parameters_unchanged=True,backward_residual_retained=True))
    path=tmp_path/'tiny-condition.pt';torch.save(saved,path)
    assert load_direct_policy(path,sha256(path),'cpu').schema==model.schema
    for field in ('condition_adaptation','unadapted_parameters_unchanged'):
        changed=copy.deepcopy(saved);changed['travel_training'].pop(field);torch.save(changed,path)
        with pytest.raises(ValueError,match='condition adaptation'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['travel_training']['non_head_parameters_unchanged']=True;torch.save(changed,path)
    with pytest.raises(ValueError,match='condition adaptation'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['model']['goal_embedding.0.bias'][0]+=1;torch.save(changed,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,sha256(path),'cpu')
