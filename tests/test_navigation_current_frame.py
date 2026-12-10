import torch
from torch import nn
import pytest
import valorant_lab.navigation.policy as policy
from test_navigation_geometry_residual import Vision


class Memory(nn.Module):
    def __init__(self):
        super().__init__();self.input_conv=nn.Conv2d(112,256,1)
    def forward(self,x,state):
        h=self.input_conv(x)+(0 if state is None else state[0]);return h,h


def fixture(monkeypatch):
    monkeypatch.setattr(policy,'SpatialEncoder',Vision);monkeypatch.setattr(policy,'ConvLSTMCell',Memory)
    parent=policy.NavigationPolicy({'vision':{},'navigation_conditioning':'direct-goal-v1'},seed=42).eval()
    x=torch.randn(2,3,112,2,4);mini=torch.randint(0,256,(2,3,3,224,224),dtype=torch.uint8)
    goals=torch.randn(2,3,16);previous=torch.tensor(policy.NOOP).expand(2,3,8).clone()
    return parent,(x,mini,goals,previous,torch.full((2,3,1),.05))


def test_zero_upgrade_preserves_logits_memory_masks_and_old_schema(monkeypatch):
    parent,args=fixture(monkeypatch);candidate,receipt=parent.with_current_frame(43);candidate.eval()
    assert parent.schema=='navigation-direct-goal-v1' and candidate.schema=='navigation-direct-goal-v5'
    assert receipt['new_parameters']==180864 and receipt['parent_parameters_identical']
    valid=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool);reset=torch.tensor([[0,0,0],[0,1,0]],dtype=torch.bool)
    a=parent(*args,encoded=True,valid=valid,reset=reset);b=candidate(*args,encoded=True,valid=valid,reset=reset)
    assert torch.equal(a.actions,b.actions)
    assert all(torch.equal(l,r) for l,r in zip(a.logits,b.logits))
    assert all(torch.equal(l,r) for l,r in zip(a.state,b.state))
    reloaded=policy.NavigationPolicy(candidate.architecture,seed=44).eval()
    reloaded.load_state_dict(candidate.state_dict(),strict=True)
    assert torch.equal(b.actions,reloaded(*args,encoded=True,valid=valid,reset=reset).actions)
    with pytest.raises(ValueError):candidate.with_current_frame(44)
    with pytest.raises(ValueError):parent.with_spatial_goal(44)[0].with_current_frame(45)


def test_only_valid_expert_frames_supervise_new_path_and_causality(monkeypatch):
    parent,args=fixture(monkeypatch);candidate,_=parent.with_current_frame(45);candidate.eval()
    valid=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    expert=torch.tensor([[0,1,1],[0,0,0]],dtype=torch.bool)
    labels=args[3].clone();labels[:,:,0]=1
    out=candidate(*args,encoded=True,valid=valid,labels=labels)
    for logit in out.logits:logit.retain_grad()
    policy.masked_bc_loss(out,labels,expert,valid).backward()
    assert candidate.current_frame[-1].weight.grad.abs().sum()>0
    assert not any(p.grad is not None for p in candidate.vision.parameters())
    for logit in out.logits:
        assert logit.grad[0,1].abs().sum()>0
        assert not logit.grad[~(expert&valid)].any()
    with torch.no_grad():candidate.current_frame[-1].weight.normal_(0,.01)
    changed=[x.clone() for x in args];changed[0][:,2]+=10
    a=candidate(*args,encoded=True);b=candidate(*changed,encoded=True)
    assert all(torch.equal(x[:,:2],y[:,:2]) for x,y in zip(a.logits,b.logits))
