"""Train-only bounded event weighting; never drops frames or creates targets."""
import numpy as np
import torch
from torch.nn import functional as F
from .contract import ACTION_NAMES, ACTION_SIZES, NOOP


def count_expert_actions(dataset):
    counts=[np.zeros(n,np.int64) for n in ACTION_SIZES]
    transitions=np.zeros(8,np.int64); onsets=np.zeros(8,np.int64)
    for i,e in enumerate(dataset.episodes):
        if e["split"]!="train": raise ValueError("Loss weighting must use only train episodes")
        a=dataset.arrays(i); mask=a["expert"] & a["valid"]
        actions=a["actions"]; previous=np.concatenate([np.array([NOOP]),actions[:-1]])
        changed=(actions!=previous)&mask[:,None]
        transitions+=changed.sum(0); onsets+=(changed & (actions!=np.array(NOOP))).sum(0)
        for h,n in enumerate(ACTION_SIZES): counts[h]+=np.bincount(actions[mask,h],minlength=n)
    if not counts[0].sum():raise ValueError("No expert labels for objective")
    return {"action_names":list(ACTION_NAMES),"counts":[x.tolist() for x in counts],
            "transitions":transitions.tolist(),"nonneutral_onsets":onsets.tolist(),
            "expert_frames":int(counts[0].sum())}


class SequenceObjective:
    def __init__(self, statistics, *, mode="plain", max_class_ratio=12., transition_weight=4., device="cpu"):
        if mode not in ("plain","balanced_events") or not 1<=max_class_ratio<=16 or not 1<=transition_weight<=8:
            raise ValueError("Invalid bounded sequence objective")
        self.statistics=statistics;self.mode=mode;self.transition_weight=transition_weight
        self.weights=[]
        for n,values in zip(ACTION_SIZES,statistics["counts"]):
            count=torch.tensor(values,dtype=torch.float32,device=device)
            if len(count)!=n or count.sum()<=0:raise ValueError("Bad train action counts")
            # Dataset-normalized expected class weight is1. Rare class amplification
            # is clipped before normalization; unknown classes do not gain labels.
            weight=(count.max()/count.clamp_min(1)).sqrt().clamp(1,max_class_ratio)
            weight=weight*(count.sum()/(weight*count).sum())
            self.weights.append(weight if mode!="plain" else torch.ones_like(weight))
        self.description={"mode":mode,"counts":statistics,"class_weights":[v.cpu().tolist() for v in self.weights],
                          "max_class_ratio":max_class_ratio,"transition_weight":transition_weight,
                          "uses":"train expert labels and previous actually executed actions only"}

    def __call__(self, output, actions, expert, valid, previous):
        mask=expert.bool()&valid.bool()
        if not mask.any():raise ValueError("No expert loss")
        losses=[]
        for h,logits in enumerate(output.logits):
            target=actions[...,h][mask]
            weight=self.weights[h][target]
            if self.mode=="balanced_events":
                # Weight starts AND stops, including fire release. No future frames,
                # engine states, hidden enemies or prefix labels participate.
                changed=target!=previous[...,h][mask]
                rate=self.statistics["transitions"][h]/self.statistics["expert_frames"]
                weight=weight*torch.where(changed,self.transition_weight,1.)/(1+(self.transition_weight-1)*rate)
            losses.append((F.cross_entropy(logits[mask],target,reduction="none")*weight).mean())
        return torch.stack(losses).mean()
