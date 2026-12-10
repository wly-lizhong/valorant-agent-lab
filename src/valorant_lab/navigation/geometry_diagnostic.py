"""Restricted geometry-only diagnostic, not the full visual navigation policy.

Inputs are the SAME pixel-derived public features/history as the visual actor.
No graph, waypoints, engine pose, scripted move or arrival override is added.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .policy import NavigationOutput,NAV_SIZES
from .observation import ACTION_SIZES,NOOP


class GeometryDiagnostic(nn.Module):
    schema='navigation-geometry-diagnostic-v1'
    conditioning='direct-goal-v1'
    diagnostic_only=True
    controller_label='diagnostic-geometry-only'
    def __init__(self,seed=627305):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net=nn.Sequential(nn.Linear(16+sum(ACTION_SIZES),128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,sum(NAV_SIZES)))

    def forward(self,rgb,minimap,goals,previous,dt,*,state=None,**unused):
        if goals.shape[-1]!=16 or previous.shape!=(*goals.shape[:-1],8):raise ValueError('Public geometry/history dimensions required')
        prev=torch.cat([F.one_hot(previous[:,:,j],n) for j,n in enumerate(ACTION_SIZES)],-1).float()
        logits=list(self.net(torch.cat([goals,prev],-1)).split(NAV_SIZES,-1))
        actions=torch.tensor(NOOP,device=goals.device).expand(*goals.shape[:2],8).clone()
        actions[:,:,:4]=torch.stack([x.argmax(-1) for x in logits],-1)
        return NavigationOutput(logits,actions,None)
