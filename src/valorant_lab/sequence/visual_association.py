"""Bounded current-image steering continuity; weak evidence never permits fire.

This is an explicit experimental control layer, not an enemy tracker using
world state. A lost image proposal immediately invalidates the association.
"""
from .visual_combat_probe import VisibleTarget


def box_iou(a, b):
    width=max(0, min(a[2], b[2])-max(a[0], b[0])+1)
    height=max(0, min(a[3], b[3])-max(a[1], b[1])+1)
    intersection=width*height
    union=(a[2]-a[0]+1)*(a[3]-a[1]+1)+(b[2]-b[0]+1)*(b[3]-b[1]+1)-intersection
    return intersection/union if union>0 else 0.


class CurrentImageAssociation:
    """Fixed two-observation steering allowance; no tunable threshold search."""
    def __init__(self):
        self.box=None;self.weak_frames=0;self.last={}

    def select(self, confirmed, current_candidates):
        if confirmed is not None:
            if not isinstance(confirmed, VisibleTarget):raise TypeError('RGB target required')
            self.box=confirmed.box;self.weak_frames=0
            self.last=dict(reason='current_classifier_accept',weak_frames=0,fire_evidence=True)
            return confirmed
        if self.box is not None and self.weak_frames<2:
            matches=[(box_iou(self.box, target.box), target) for target in current_candidates]
            matches.sort(key=lambda item:item[0], reverse=True)
            if matches and matches[0][0]>=.5:
                overlap,target=matches[0];self.box=target.box;self.weak_frames+=1
                self.last=dict(reason='current_rgb_overlap_steering_only',weak_frames=self.weak_frames,
                               overlap=overlap,fire_evidence=False)
                return target
        reason='weak_observation_limit' if self.box is not None and self.weak_frames>=2 else 'no_current_matching_rgb'
        self.box=None
        self.last=dict(reason=reason,weak_frames=self.weak_frames,fire_evidence=False)
        return None
