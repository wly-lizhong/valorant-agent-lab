"""Versioned RGB-only projections, shared by learning and every actor path.

The legacy source crop remains byte-identical. Full-view candidates trade some
central resolution for the human-visible periphery; this is not source parity.
"""
import math
import numpy as np
from .source_runtime import projection

LEGACY_PROJECTION = 'source_projection_v1'
FULL_PROJECTION = 'full_viewport_letterbox_v1'
PROJECTIONS = (LEGACY_PROJECTION, FULL_PROJECTION)


def validate_projection(version):
    if not isinstance(version, str) or version not in PROJECTIONS:
        raise ValueError('Unknown observation projection version')
    return version


def checkpoint_projection(payload):
    """Old checkpoints mean the old crop; new representations must be explicit."""
    stored = validate_projection(payload.get('observation_projection', LEGACY_PROJECTION))
    configured = validate_projection(payload.get('config', {}).get('observation_projection', LEGACY_PROJECTION))
    if stored != configured:
        raise ValueError('Checkpoint/config observation projection mismatch')
    return stored


def project_observation(rgb, *, horizontal_fov=103., version=LEGACY_PROJECTION):
    validate_projection(version)
    if version == LEGACY_PROJECTION:
        return projection(rgb, horizontal_fov=horizontal_fov)
    from PIL import Image
    raw = np.asarray(rgb)
    if (raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype != np.uint8
            or raw.shape[1] < 640 or raw.shape[0] < 360):
        raise ValueError('Full raw viewport >=640x360 uint8 RGB required')
    if not math.isfinite(horizontal_fov) or not 1 < horizontal_fov < 179:
        raise ValueError('Invalid FOV')
    h, w = raw.shape[:2]
    scale = min(280/w, 150/h)
    cw, ch = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (280-cw)//2, (150-ch)//2
    result = np.zeros((150, 280, 3), dtype=np.uint8)
    result[top:top+ch, left:left+cw] = np.asarray(Image.fromarray(raw).resize(
        (cw, ch), Image.Resampling.BILINEAR))
    return result, dict(version=version, actual_horizontal_fov=horizontal_fov,
                        raw_size=[w, h], crop_box=[0, 0, w, h], content_size=[cw, ch],
                        padding=[left, top, 280-cw-left, 150-ch-top], output_size=[280, 150])
