"""Offline map recognition region, explicitly NOT a traversability mask.

The old visible mask reserves a body footprint and localization error around
walls. A real player can stop inside that reserve and still have an unambiguous
map position. This separate, opt-in mask admits only known zero-height ground
near the original surveyed mask. Goals and the teacher still use the old grid.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .planning import StaticAccessibility

VERSION = 'navigation-localization-region-v1'
CAPABILITY_VERSION = 'navigation-localization-region-v2'


def with_layer_capabilities(region, capabilities):
    """Attach immutable static interaction semantics, never live world state.

    A floor slab below an automatic ascender does not establish a single layer.
    This filter only declines localization; it never chooses a movement action.
    """
    _validate_capabilities(capabilities)
    if region.get('schema') != VERSION:
        raise ValueError('Capability extension requires the original region')
    encoded = json.dumps(capabilities, sort_keys=True, separators=(',', ':')).encode()
    return {**region, 'schema': CAPABILITY_VERSION,
            'static_capabilities': capabilities,
            'static_capabilities_sha256': hashlib.sha256(encoded).hexdigest()}


def _validate_capabilities(data):
    if data.get('schema') != 'navigation-static-layer-capabilities-v1' or data.get('layer') != 'a-ground':
        raise ValueError('Static capability schema/layer mismatch')
    regions = data.get('unsupported_regions')
    if not isinstance(regions, list) or not 1 <= len(regions) <= 16:
        raise ValueError('Unsupported static region list')
    for item in regions:
        center = np.asarray(item.get('center'), dtype=float)
        if (item.get('kind') != 'automatic_layer_transition' or center.shape != (2,)
                or not np.isfinite(center).all() or not 0 < item.get('radius', 0) <= 3
                or not 0 <= item.get('uncertainty_margin', -1) <= .3
                or not item.get('id')):
            raise ValueError('Invalid static layer transition')


def _spans(grid):
    rows = []
    for row in grid:
        changes = np.diff(np.r_[False, row, False].astype(int))
        rows.append([[int(a), int(b - 1)] for a, b in
                     zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))])
    return rows


def build_region(boxes, original, *, collision_sha256, original_sha256):
    """Geometry preprocessing only. No live actor or engine state is accepted."""
    import cv2
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 6 or not np.isfinite(boxes).all():
        raise ValueError('Invalid static collision boxes')
    if original.get('source_collision_sha256') != collision_sha256:
        raise ValueError('Collision does not match surveyed map')
    if original.get('layer') != 'a-ground' or original.get('body_half_width') != .34:
        raise ValueError('Only the audited zero-ground region is supported')
    grid = StaticAccessibility(original)
    spacing = grid.spacing
    if not .05 <= spacing <= .2:
        raise ValueError('Unsupported raster spacing')
    shape = grid.free.shape
    support = np.zeros(shape, bool)
    blocked = np.zeros(shape, bool)
    uncertainty = float(original['localization_allowance']) + spacing / 2

    def paint(mask, box, margin):
        lo = np.maximum(np.ceil((box[[0, 2]] - margin - grid.origin) / spacing).astype(int), 0)
        hi = np.minimum(np.floor((box[[3, 5]] + margin - grid.origin) / spacing).astype(int),
                        [shape[1] - 1, shape[0] - 1])
        if np.all(lo <= hi):
            mask[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] = True

    for box in boxes:
        if -.05 <= box[4] <= .05:
            paint(support, box, 0.)
        elif box[4] > .2 and box[1] < 2.:
            # High overlapping structures require observed ground continuity
            # at runtime; do not confuse a canopy with a body-height wall.
            paint(blocked, box, uncertainty)
    radius = int(np.ceil((float(original['body_half_width']) + spacing / 2) / spacing))
    support = cv2.erode(support.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    near_radius = int(np.ceil(float(original['body_half_width']) / spacing))
    near = cv2.dilate(grid.free.astype(np.uint8), np.ones((2 * near_radius + 1,) * 2, np.uint8)).astype(bool)
    added = support & ~blocked & near & ~grid.free
    free = grid.free | added
    return dict(schema=VERSION, layer='a-ground', origin=grid.origin.tolist(), spacing=spacing,
                width=shape[1], height=shape[0], free_rows=_spans(free),
                source_collision_sha256=collision_sha256, original_region_sha256=original_sha256,
                original_free_cells=int(grid.free.sum()), added_cells=int(added.sum()),
                center_uncertainty_margin=uncertainty, nearby_radius_cells=near_radius,
                new_cells_require_continuous_ground_history=True,
                scope='perception only; not goal admission, route planning, safe movement or expert qualification')


def load_region(path, expected_sha, *, graph):
    """Whitelist identity, layer, dimensions and original coverage at runtime."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('Recognition region SHA mismatch')
    data = json.loads(raw)
    if data.get('schema') not in (VERSION, CAPABILITY_VERSION) or data.get('layer') != graph.layer:
        raise ValueError('Recognition region protocol/layer mismatch')
    if data.get('original_region_sha256') != graph.data['visible_region']['sha256']:
        raise ValueError('Recognition region surveyed parent differs')
    result = StaticAccessibility({**data, 'schema': 'static-navigation-free-grid-v1'})
    original = graph.visible_region
    if (result.free.shape != original.free.shape or result.spacing != original.spacing or
            not np.array_equal(result.origin, original.origin) or np.any(original.free & ~result.free)):
        raise ValueError('Recognition region changed original coverage')
    if data.get('new_cells_require_continuous_ground_history') is not True:
        raise ValueError('Recognition region missing temporal floor admission')
    capabilities = None
    if data['schema'] == CAPABILITY_VERSION:
        capabilities = data.get('static_capabilities', {})
        _validate_capabilities(capabilities)
        encoded = json.dumps(capabilities, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(encoded).hexdigest() != data.get('static_capabilities_sha256'):
            raise ValueError('Static capability identity mismatch')
    return TrackedGroundRegion(result, original, capabilities=capabilities)


class TrackedGroundRegion:
    """Public observed layer continuity, not a movement controller.

    New episodes cannot initialize inside the added margin. They first need a
    confident observation in the original independently surveyed region. Only
    actual actions, public frames/times and pixel estimates are accepted.
    """
    def __init__(self, recognized, original, *, capabilities=None):
        self.recognized=recognized;self.original=original;self.previous=None
        self.free=recognized.free;self.spacing=recognized.spacing;self.origin=recognized.origin
        if capabilities is not None:
            _validate_capabilities(capabilities)
        self.exclusions = () if capabilities is None else tuple(capabilities['unsupported_regions'])
        self.episode = None
        self.layer_unknown = False
        self.last_rejection_reason = ''

    def contains(self, point):
        return self.recognized.contains(point)

    def recognizes(self, point, observation, *, confidence_valid):
        self.last_rejection_reason = ''
        if self.episode != observation.episode_id:
            self.episode = observation.episode_id
            self.layer_unknown = False
            self.previous = None
        if self.layer_unknown:
            self.last_rejection_reason = 'unsupported_layer_transition_requires_reset'
            return False
        if not confidence_valid:
            self.previous=None
            return False
        point=np.asarray(point,float);old=self.previous
        if any(np.linalg.norm(point - np.asarray(v['center'])) <= v['radius'] + v['uncertainty_margin']
               for v in self.exclusions):
            # Even an old mask cell can lie in the ascender footprint. After
            # entering it, XZ matching alone cannot prove a return to the floor.
            self.layer_unknown = True
            self.previous = None
            self.last_rejection_reason = 'unsupported_static_layer_transition'
            return False
        valid=self.original.contains(point)
        if not valid and self.recognized.contains(point) and old is not None:
            episode,frame,capture,prior=old;previous_action=observation.previous_action
            valid=(episode==observation.episode_id and observation.frame_id>frame
                   and 0<observation.capture_time-capture<.5 and 0<observation.dt<=.050001
                   and previous_action is not None and previous_action[5]==0
                   and float(np.linalg.norm(point-prior))<=6.*observation.dt+.3)
        self.previous=(observation.episode_id,observation.frame_id,observation.capture_time,point.copy()) if valid else None
        return bool(valid)
