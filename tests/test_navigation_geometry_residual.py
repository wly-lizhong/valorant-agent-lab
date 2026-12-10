"""Small policy fixture; actual parent tensor/gradient parity is checked on cloud."""
import torch
from torch import nn
import pytest
import valorant_lab.navigation.policy as policy


class Vision(nn.Module):
    def __init__(self,*a):super().__init__();self.anchor=nn.Parameter(torch.zeros(1))
    def forward(self,x):return x


class Memory(nn.Module):
    def __init__(self):super().__init__();self.gain=nn.Parameter(torch.tensor(1.))
    def forward(self,x,state):
        h=x*self.gain+(0 if state is None else state[0]);return h,h


def test_zero_residual_retains_parent_and_has_gradient(monkeypatch):
    monkeypatch.setattr(policy,'SpatialEncoder',Vision);monkeypatch.setattr(policy,'ConvLSTMCell',Memory)
    original=policy.NavigationPolicy({'vision':{},'navigation_conditioning':'direct-goal-v1'},seed=42).eval()
    candidate,receipt=original.with_geometry_residual(43);candidate.eval()
    assert receipt['new_parameters']==2258 and candidate.schema=='navigation-direct-goal-v2'
    x=torch.randn(1,2,256,2,4);mini=torch.zeros(1,2,3,224,224,dtype=torch.uint8);goals=torch.randn(1,2,16)
    prev=torch.tensor(policy.NOOP).expand(1,2,8).clone();dt=torch.full((1,2,1),.05)
    a=original(x,mini,goals,prev,dt,encoded=True);b=candidate(x,mini,goals,prev,dt,encoded=True)
    assert torch.equal(a.actions,b.actions)
    assert all(torch.equal(l,r) for l,r in zip(a.logits,b.logits))
    assert all(torch.equal(l,r) for l,r in zip(a.state,b.state))
    b.logits[0].sum().backward()
    assert candidate.geometry_residual[-1].weight.grad.abs().sum()>0
    with pytest.raises(ValueError):candidate.with_geometry_residual(44)
