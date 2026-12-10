import copy
import pytest
import torch
from test_navigation_current_frame import fixture
from valorant_lab.navigation.travel import (
    BACKWARD_INITIALIZATION,OUTPUT_VERSION,frozen_digest,
    initialize_unseen_backward_candidate,
)


def parent_fixture(monkeypatch):
    original,arguments=fixture(monkeypatch)
    arguments[2][...,2]=1.
    parked,_=original.with_parking(21)
    parent,_=parked.with_travel_conditioning(22)
    with torch.no_grad():
        parent.heads[0].weight[2].zero_()
        parent.heads[0].bias[2].fill_(-50.)
    return parent,arguments


def test_initialization_preserves_choices_memory_and_retained_rows(monkeypatch):
    parent,arguments=parent_fixture(monkeypatch)
    before={name:value.clone() for name,value in parent.state_dict().items()}
    model,receipt=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    parent.eval();model.eval()
    expected=parent(*arguments,encoded=True);actual=model(*arguments,encoded=True)
    assert model.schema=='navigation-direct-goal-v10'
    assert receipt['parent_parameters_identical'] is False
    assert torch.equal(expected.actions,actual.actions)
    assert torch.equal(expected.logits[0][...,:2],actual.logits[0][...,:2])
    assert all(torch.equal(left,right) for left,right in zip(expected.logits[1:],actual.logits[1:]))
    assert all(torch.equal(left,right) for left,right in zip(expected.state,actual.state))
    margin=actual.logits[0][...,:2].max(-1).values-actual.logits[0][...,2]
    assert float(margin.min())>=.69
    assert not torch.equal(expected.logits[0][...,2],actual.logits[0][...,2])
    assert all(torch.equal(value,before[name]) for name,value in parent.state_dict().items())
    assert all(value.data_ptr()!=parent.state_dict()[name].data_ptr() for name,value in model.state_dict().items())
    reloaded=type(model)(copy.deepcopy(model.architecture),seed=23).eval()
    reloaded.load_state_dict(model.state_dict(),strict=True)
    assert torch.equal(actual.actions,reloaded(*arguments,encoded=True).actions)


def test_backward_row_remains_state_dependent_and_learnable(monkeypatch):
    parent,_=parent_fixture(monkeypatch)
    model,_=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    original_shared=frozen_digest(model)
    features=torch.zeros(2,256);features[0,0]=1.;features[1,0]=-1.
    head=model.heads[0];before=head(features).detach()
    optimizer=torch.optim.SGD(head.parameters(),lr=.5)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(head(features),torch.tensor([2,1])).backward()
        optimizer.step()
    after=head(features)
    assert after.argmax(-1).tolist()==[2,1]
    assert not torch.equal(after,before)
    assert frozen_digest(model)==original_shared
    assert {name for name,parameter in model.named_parameters() if parameter.requires_grad}=={
        name for name,_ in model.named_parameters() if name.startswith('heads.')}


def test_receipt_and_class_audit_cannot_be_omitted(monkeypatch,tmp_path):
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION,HUD
    from valorant_lab.navigation.policy import sha256
    parent,_=parent_fixture(monkeypatch)
    for old_count,new_count in ((1,9),(0,0),(False,9),(0,True)):
        with pytest.raises(ValueError):
            initialize_unseen_backward_candidate(parent,old_backward_frames=old_count,new_backward_frames=new_count)
    model,transfer=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    with pytest.raises(ValueError):
        initialize_unseen_backward_candidate(model,old_backward_frames=0,new_backward_frames=9)
    saved=dict(schema=model.schema,architecture=model.architecture,model=model.state_dict(),seed=22,
        input_channels=model.input_channels,observation=VERSION,hud=HUD,
        travel_training=dict(version=OUTPUT_VERSION,mode='all-expert',frozen_parameters_unchanged=True,
            frozen_sha256=frozen_digest(model),parking_parent_verified=True,
            backward_initialization=transfer['backward_initialization']))
    target=tmp_path/'tiny-backward.pt';torch.save(saved,target)
    loaded=load_direct_policy(target,sha256(target),'cpu')
    assert loaded.architecture['navigation_backward_initialization']==BACKWARD_INITIALIZATION
    saved['travel_training'].pop('backward_initialization');torch.save(saved,target)
    with pytest.raises(ValueError,match='backward initialization'):
        load_direct_policy(target,sha256(target),'cpu')
    wrong=copy.deepcopy(model.architecture);wrong['navigation_travel_conditioning']='frozen-memory-v1'
    with pytest.raises(ValueError):type(model)(wrong)


def test_fixed_row_restoration_is_exact_and_does_not_alias(monkeypatch):
    from valorant_lab.navigation.travel import restore_retained_forward_rows
    parent,arguments=parent_fixture(monkeypatch)
    trained,_=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    with torch.no_grad():
        trained.heads[0].weight.add_(.05)
        trained.heads[0].bias.add_(.1)
        trained.heads[3].weight.add_(.02)
    before={k:v.clone() for k,v in trained.state_dict().items()}
    original={k:v.clone() for k,v in parent.state_dict().items()}
    model,receipt=restore_retained_forward_rows(parent,trained)
    assert receipt['optimizer_updates']==0 and receipt['runtime_action_override'] is False
    for name,value in model.state_dict().items():
        if name in ('heads.0.weight','heads.0.bias'):
            assert torch.equal(value[:2],original[name][:2])
            assert torch.equal(value[2:],before[name][2:])
        else:assert torch.equal(value,before[name])
    parent.eval();trained.eval();model.eval()
    a=trained(*arguments,encoded=True);b=model(*arguments,encoded=True)
    assert all(torch.equal(left,right) for left,right in zip(a.state,b.state))
    assert frozen_digest(model)==frozen_digest(trained)
    assert all(torch.equal(v,before[k]) for k,v in trained.state_dict().items())
    assert all(torch.equal(v,original[k]) for k,v in parent.state_dict().items())
    broken=copy.deepcopy(trained)
    with torch.no_grad():next(broken.fusion.parameters()).add_(.01)
    with pytest.raises(ValueError,match='Shared parameters differ'):
        restore_retained_forward_rows(parent,broken)
