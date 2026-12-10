"""Public goal aligned to the native north-up, player-centred minimap.

This is a separate conditioning tensor, not a rendered sensor or policy RGB.
Only an already permitted pixel pose and user goal enter the projection. There
is no route, obstacle oracle, intermediate waypoint, or action in this module.
"""
import torch
from .observation import HUD

VERSION='public-goal-minimap-gaussian-v1'
SUPPORTED_HUD='lotus-northup-centred-52m-224-v2'


def goal_pixel(goals):
    if HUD!=SUPPORTED_HUD or goals.shape[-1]!=16:
        raise ValueError('Spatial goal requires fixed native HUD and direct public features')
    # x/z and goal x/z are explicitly pixel-derived/public, scaled by 50 in v1.
    return 112+(goals[...,7:9]-goals[...,5:7])*50*(218/52)


def goal_heatmap(goals):
    centre=goal_pixel(goals)
    axis=torch.arange(224,device=goals.device,dtype=goals.dtype)
    dx=axis[None,:]-centre[...,0,None]
    dy=axis[None,:]-centre[...,1,None]
    gaussian=torch.exp(-(dy[..., :,None].square()+dx[...,None,:].square())/(2*4.**2))
    # Off-screen targets are not snapped to a misleading edge/waypoint. Their
    # normal continuous goal features still reach the unchanged scalar branch.
    visible=((centre>=3)&(centre<221)).all(-1)
    return (gaussian*visible[...,None,None]).unsqueeze(-3)
