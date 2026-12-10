import torch
import pytest
import valorant_lab.navigation.policy as policy
from valorant_lab.navigation.goal_encoding import relative_feedback_features
from test_navigation_geometry_residual import Vision,Memory


def test_relative_encoding_no_absolute_coordinate_shortcut_and_finite_origin():
    g=torch.zeros(3,16);g[:,4]=1;g[:,11:14]=1;g[:,14]=.05;g[:,15]=1
    g[:,0]=torch.tensor([0,.02,.08]);g[:,2]=g[:,0]
    y=relative_feedback_features(g)
    other=g.clone();other[:,5:11]=torch.arange(6)+77
    assert torch.equal(y,relative_feedback_features(other))
    assert torch.isfinite(y).all() and (y[1]!=y[2]).any()
    # Direction still matters, even at the same distance.
    turned=g.clone();turned[:,3]=1;turned[:,4]=0
    assert not torch.equal(y,relative_feedback_features(turned))
    with pytest.raises(ValueError):relative_feedback_features(torch.zeros(2,12))


def test_paired_reset_and_schema_keep_parent_memory_actions(monkeypatch,tmp_path):
    monkeypatch.setattr(policy,'SpatialEncoder',Vision);monkeypatch.setattr(policy,'ConvLSTMCell',Memory)
    parent=policy.NavigationPolicy({'vision':{},'navigation_conditioning':'direct-goal-v1'},seed=43)
    before={k:v.clone() for k,v in parent.state_dict().items()}
    raw,a=parent.with_goal_representation('raw-reinitialized-v1',44)
    rel,b=parent.with_goal_representation('relative-multiscale-v1',44)
    assert raw.schema=='navigation-direct-goal-v1' and rel.schema=='navigation-direct-goal-v3'
    assert all(torch.equal(v,parent.state_dict()[k]) for k,v in before.items())
    assert all(torch.equal(v,rel.state_dict()[k]) for k,v in raw.state_dict().items())
    assert all(torch.equal(v,rel.state_dict()[k]) for k,v in before.items() if not k.startswith('goal_embedding.'))
    x=torch.randn(1,2,256,2,4);mini=torch.zeros(1,2,3,224,224,dtype=torch.uint8)
    g=torch.zeros(1,2,16);g[:,:,2]=.08;g[:,:,4]=1
    prev=torch.tensor(policy.NOOP).expand(1,2,8).clone();dt=torch.full((1,2,1),.05)
    oa=raw(x,mini,g,prev,dt,encoded=True);ob=rel(x,mini,g,prev,dt,encoded=True)
    assert all(torch.equal(h,c) for h,c in zip(oa.state,ob.state))
    ob.logits[0].sum().backward();assert rel.goal_embedding[0].weight.grad.abs().sum()>0
    assert torch.equal(ob.actions[:,:,4:],prev[:,:,4:])
    assert any(not torch.equal(h,c) for h,c in zip(oa.logits,ob.logits))
    p=tmp_path/'small.pt';torch.save({'architecture':rel.architecture,'model':rel.state_dict()},p)
    saved=torch.load(p,weights_only=True);restored=policy.NavigationPolicy(saved['architecture'],seed=44)
    restored.load_state_dict(saved['model'],strict=True)
    assert restored.goal_representation=='relative-multiscale-v1'
    with pytest.raises(ValueError):rel.with_goal_representation('relative-multiscale-v1',45)
