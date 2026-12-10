"""Versioned learned terminal output; no route, state truth or movement recovery."""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PARKING_VERSION='learned-distance-logit-v1'
PARKING_PROBABILITY=.9
PARKING_LOGIT=math.log(PARKING_PROBABILITY/(1-PARKING_PROBABILITY))


class LearnedParking(nn.Module):
    """Monotone structural prior; BOTH boundary coefficients come from labels.

    At initialization this output never changes an action for a nonnegative
    public distance. It cannot force movement, plan a route or latch a goal.
    """
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.tensor(-8.))
        self.raw_slope=nn.Parameter(torch.tensor(0.))

    def forward(self,distance_metres):
        return self.bias-F.softplus(self.raw_slope)*distance_metres

    def boundary(self):
        with torch.no_grad():
            return float((self.bias-PARKING_LOGIT)/F.softplus(self.raw_slope))


def parking_labels(actions,expert,valid,phase):
    """Only actual approved expert actions label the new output."""
    actions=np.asarray(actions);expert=np.asarray(expert);valid=np.asarray(valid);phase=np.asarray(phase)
    n=len(actions)
    if actions.shape!=(n,8) or any(a.shape!=(n,) for a in (expert,valid,phase)):
        raise ValueError('Parking label alignment mismatch')
    if expert.dtype!=bool or valid.dtype!=bool or np.any(expert&(phase!=2)):
        raise ValueError('Prefix/handoff cannot supervise parking')
    if np.any(actions[:,4:]!=[4,0,0,0]):raise ValueError('Pure navigation actions required')
    return np.all(actions==[0,0,0,4,4,0,0,0],axis=1),expert&valid


def parking_head_holdout(group_id):
    """Whole train-source groups only; not a final/general policy test split."""
    return int(hashlib.sha256(group_id.encode()).hexdigest()[:8],16)%5==0


def parking_metrics(head,distance,labels):
    with torch.no_grad():
        predicted=head(distance)>=PARKING_LOGIT
        truth=labels.bool();tp=int((predicted&truth).sum());fp=int((predicted&~truth).sum())
        fn=int((~predicted&truth).sum());tn=int((~predicted&~truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn))
