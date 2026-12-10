"""Opt-in two-observation aim estimate; no stale fire or world state.

Transport uses acknowledged input, never a queued plan. Pure rotation is an
estimate; translation/recoil/large turns reset it. Current raw alignment is
also required for fire. Noise may improve while moving-target lag worsens.
"""
import math
import numpy as np
from .contract import ACTION_SIZES, TURN_BINS
from .visual_association import box_iou
from .visual_combat_probe import VisibleTarget


def transport_point(point, shape, actual_action, *, horizontal_fov=103.):
    a=np.asarray(actual_action)
    if a.shape!=(8,) or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>=ACTION_SIZES):
        raise ValueError('Canonical acknowledged action required')
    h,w=shape;fx=(w/2)/math.tan(math.radians(horizontal_fov)/2)
    yaw,pitch=(math.radians(TURN_BINS[int(a[i])]) for i in (3,4))
    x,y,z=(point[0]-w/2)/fx,-(point[1]-h/2)/fx,1.
    x,z=math.cos(yaw)*x-math.sin(yaw)*z,math.sin(yaw)*x+math.cos(yaw)*z
    y,z=math.cos(pitch)*y-math.sin(pitch)*z,math.sin(pitch)*y+math.cos(pitch)*z
    if z<=0:return None
    return (w/2+fx*x/z,h/2-fx*y/z)


class TwoObservationAim:
    def __init__(self):self.previous=None;self.last={}

    def update(self, shape, target, actual_action):
        old=self.previous
        if target is not None and not isinstance(target,VisibleTarget):raise TypeError('Current image target required')
        self.previous=target
        self.last=dict(version='actual-motion-two-observation-v1',used=False,raw_aim=None if target is None else list(target.aim))
        if target is None:return None
        if old is None or actual_action is None:
            self.last['reason']='new_current_target';return target
        a=np.asarray(actual_action);transported=transport_point(old.aim,shape,a)
        if any(a[i]!=0 for i in (0,1,2,5,6,7)) or any(abs(TURN_BINS[int(a[i])])>4 for i in (3,4)):
            self.last['reason']='nonrotational_or_large_motion';return target
        b=target.box
        if (box_iou(old.box,b)<.5 or transported is None or
                not (b[0]-2<=transported[0]<=b[2]+2 and b[1]-2<=transported[1]<=b[3]+2)):
            self.last['reason']='current_support_changed';return target
        point=tuple((x+y)/2 for x,y in zip(transported,target.aim))
        self.last.update(used=True,reason='two_observation_same_support',transported_previous=list(transported),filtered_aim=list(point),actual_previous_action=a.tolist())
        # RAW current point is next history: exactly two frames, no EMA tail.
        return VisibleTarget(target.box,point,target.red_pixels)


def raw_current_aligned(shape,target):
    if target is None:return False
    h,w=shape;tolerance=max(.45,min(1.2,(target.box[2]-target.box[0]+1)*.18))
    return abs(target.aim[0]-w/2)<=tolerance and abs(target.aim[1]-h/2)<=tolerance
