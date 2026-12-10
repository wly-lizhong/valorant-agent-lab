"""Explicit, non-deployable visual-layer diagnostic; never expert supervision.

This module may see current rendered diagnostic labels. Normal actors must not
import it. It substitutes exactly one visual output to attribute a failure;
scores obtained with it are NOT model capability or promotable evaluations.
"""
import math
import threading
from types import MethodType
import numpy as np
from .candidate_geometry import visible_head_points
from .visual_combat_probe import VisibleTarget, visible_proposals


class CurrentFrameLabels:
    """Identity ownership, not image hash: identical frames can have new state."""
    def __init__(self):
        self._frames = {}
        self._lock = threading.Lock()

    def remember(self, owner, frame, view):
        with self._lock:
            self._frames[owner] = (frame, view)

    def points(self, frame):
        with self._lock:
            matches = [view for image, view in self._frames.values() if image is frame]
        if len(matches) != 1:
            raise ValueError('Exact current observation ownership required')
        h, w = frame.shape[:2]
        points = visible_head_points(matches[0], h, w)
        # LOS is not sufficient on its own. Require current red simulator pixels
        # around the visible projected head; never substitute a hidden target.
        accepted = []
        for x, y in points:
            patch = frame[max(0, int(y)-3):min(h, int(y)+4),
                          max(0, int(x)-3):min(w, int(x)+4)].astype(float)
            red = (patch[..., 0] > 90) & (patch[..., 0] > 1.6*patch[..., 1]) & (patch[..., 0] > 1.5*patch[..., 2])
            if np.count_nonzero(red) >= 3:
                accepted.append((x, y))
        return accepted


def matched_point(target, points):
    b = target.box
    inside = [p for p in points if b[0]-2 <= p[0] <= b[2]+2 and b[1]-2 <= p[1] <= b[3]+2]
    return min(inside, key=lambda p: math.dist(p, target.aim)) if inside else None


def attach_diagnostic_oracle(detector, labels, *, mode, diagnostic_only, train_eligible):
    if mode not in ('visible_aim_only', 'visible_validity_only') or diagnostic_only is not True or train_eligible is not False:
        raise ValueError('Explicit non-learning oracle diagnostic required')
    if detector.proposal_mode != 'all_components':
        raise ValueError('Frozen proposal identity required')
    original_predict = detector.predict_batch
    original_score = detector._score_vectors
    original_decode = detector._decode_target
    state = {}

    def predict(self, frames, **kwargs):
        if len(frames) != 1:
            raise ValueError('Serialized, one current frame per oracle operation required')
        points = labels.points(frames[0])
        proposals = visible_proposals(frames[0], mode=self.proposal_mode, backend=self.component_backend)
        state.update(points=points, proposals=proposals, replacements=0)
        result = original_predict(frames, **kwargs)
        if mode == 'visible_validity_only':
            self.current_candidates = [[t for t in group if matched_point(t, points) is not None]
                                       for group in self.current_candidates]
        for item in self.last:
            item['oracle_diagnostic'] = dict(mode=mode, diagnostic_only=True,
                train_eligible=False, promotable=False, visible_pixel_checked_points=len(points),
                replacements=state['replacements'])
        return result

    def score(self, vectors):
        values, auxiliary = original_score(vectors)
        if len(values) != len(state['proposals']):
            raise ValueError('Current candidate/vector order mismatch')
        if mode == 'visible_validity_only':
            # Preserve the original ranking among visibly associated proposals.
            # This is an oracle acceptance replacement, not a learned threshold.
            values = [.5+.5*p if matched_point(t, state['points']) is not None else 0.
                      for t, p in zip(state['proposals'], values)]
            state['replacements'] = len(values)
        return values, auxiliary

    def decode(self, target, auxiliary, index):
        learned = original_decode(target, auxiliary, index)
        point = matched_point(learned, state['points'])
        if mode == 'visible_aim_only' and point is not None:
            state['replacements'] += 1
            return VisibleTarget(learned.box, point, learned.red_pixels)
        return learned

    detector.predict_batch = MethodType(predict, detector)
    detector._score_vectors = MethodType(score, detector)
    detector._decode_target = MethodType(decode, detector)
    return detector
