import torch
import pytest
import valorant_lab.navigation.policy as policy
from valorant_lab.navigation.spatial_goal import goal_pixel,goal_heatmap
from test_navigation_geometry_residual import Vision,Memory


def test_goal_projection_is_public_northup_and_translation_invariant():
    g=torch.zeros(3,16);g[1,7]=2/50;g[2,8]=-3/50;original=g.clone()
    p=goal_pixel(g)
    assert torch.allclose(p,torch.tensor([[112,112],[112+2*218/52,112],[112,112-3*218/52]]))
    shifted=g.clone();shifted[:,5:9]+=torch.tensor([2.,3.,2.,3.])
    assert torch.allclose(p,goal_pixel(shifted),atol=1e-4)
    h=goal_heatmap(g);assert h.shape==(3,1,224,224) and h[0,0,112,112]==1
    off=g.clone();off[:,7]=100/50;assert not goal_heatmap(off).any()
    assert torch.equal(g,original)
    with pytest.raises(ValueError):goal_pixel(torch.zeros(2,12))


def test_spatial_upgrade_preserves_initial_actions_memory_and_receives_gradient(monkeypatch):
    monkeypatch.setattr(policy,'SpatialEncoder',Vision);monkeypatch.setattr(policy,'ConvLSTMCell',Memory)
    parent=policy.NavigationPolicy({'vision':{},'navigation_conditioning':'direct-goal-v1'},seed=44).eval()
    candidate,receipt=parent.with_spatial_goal(45);candidate.eval()
    assert receipt['new_parameters']==400 and candidate.schema=='navigation-direct-goal-v4'
    x=torch.randn(1,3,256,2,4);mini=torch.randint(0,256,(1,3,3,224,224),dtype=torch.uint8)
    g=torch.zeros(1,3,16);g[:,:,7]=.04;g[:,:,2]=.08
    prev=torch.tensor(policy.NOOP).expand(1,3,8).clone();dt=torch.full((1,3,1),.05)
    a=parent(x,mini,g,prev,dt,encoded=True);b=candidate(x,mini,g,prev,dt,encoded=True)
    assert all(torch.equal(l,r) for l,r in zip(a.logits,b.logits))
    assert torch.equal(a.actions,b.actions) and all(torch.equal(l,r) for l,r in zip(a.state,b.state))
    b.logits[0].sum().backward();assert candidate.spatial_goal.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):candidate.with_spatial_goal(46)
