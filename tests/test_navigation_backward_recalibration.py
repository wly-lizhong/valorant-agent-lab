import copy
import pytest
import torch
from test_navigation_backward_residual import sources
from valorant_lab.navigation.backward_residual import initialize_candidate as residual_candidate,VERSION as RESIDUAL
from valorant_lab.navigation.retained_heads import VERSION as HEAD_VERSION
from valorant_lab.navigation.condition_adaptation import initialize_candidate as condition_candidate,VERSION as CONDITION_VERSION
from valorant_lab.navigation.backward_recalibration import initialize_candidate,VERSION
from valorant_lab.navigation.travel import frozen_digest,OUTPUT_VERSION


def test_recalibration_exact_init_and_nonbackward_mapping_cannot_change(monkeypatch):
    base,_,args=sources(monkeypatch);p,_=residual_candidate(base,23);parent,_=condition_candidate(p,23)
    model,receipt=initialize_candidate(parent,23);parent.eval();model.eval()
    a=parent(*args,encoded=True);b=model(*args,encoded=True)
    assert model.schema=='navigation-direct-goal-v15' and receipt['new_parameters']==0
    assert receipt['trainable_parameters']==3348
    assert all(torch.equal(v,w) for v,w in zip(a.logits,b.logits))
    assert all(n.startswith('backward_residual.') for n,p in model.named_parameters() if p.requires_grad)
    frozen=frozen_digest(model)
    with torch.no_grad():
        for p in model.backward_residual.parameters():p.uniform_(-1,1)
    for category in (0,1):
        labels=torch.tensor([category,0,1,0,4,0,0,0]).expand(*args[0].shape[:2],8)
        parent.train();model.train();a=parent(*args,encoded=True,labels=labels,travel_training=True);b=model(*args,encoded=True,labels=labels,travel_training=True)
        assert all(torch.equal(v,w) for v,w in zip(a.logits,b.logits))
        assert all(torch.equal(v,w) for v,w in zip(a.state,b.state))
    assert frozen_digest(model)==frozen
    with pytest.raises(ValueError):initialize_candidate(model,23)


def test_recalibration_receipt_requires_current_scope_and_preserves_fusion(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.policy import sha256
    base,initial,_=sources(monkeypatch);p,_=residual_candidate(base,23);parent,_=condition_candidate(p,23);model,_=initialize_candidate(parent,23)
    saved=dict(schema=model.schema,architecture=model.architecture,model=copy.deepcopy(model.state_dict()),seed=23,
        input_channels=model.input_channels,observation=OBS,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_sha256=frozen_digest(model),
            frozen_parameters_unchanged=True,parking_parent_verified=True,
            backward_initialization=initial['backward_initialization'],backward_residual=RESIDUAL,
            head_continuation=HEAD_VERSION,condition_adaptation=CONDITION_VERSION,
            unadapted_parameters_unchanged=True,backward_recalibration=VERSION,
            all_non_residual_parameters_unchanged=True))
    path=tmp_path/'tiny-recalibration.pt';torch.save(saved,path)
    assert load_direct_policy(path,sha256(path),'cpu').schema==model.schema
    changed=copy.deepcopy(saved);changed['model']['fusion.0.bias'][0]+=1;torch.save(changed,path)
    with pytest.raises(ValueError,match='Unverified'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['travel_training']['backward_residual_retained']=True;torch.save(changed,path)
    with pytest.raises(ValueError,match='backward recalibration'):load_direct_policy(path,sha256(path),'cpu')
    changed=copy.deepcopy(saved);changed['travel_training'].pop('backward_recalibration');torch.save(changed,path)
    with pytest.raises(ValueError,match='backward recalibration'):load_direct_policy(path,sha256(path),'cpu')
