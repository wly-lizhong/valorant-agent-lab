"""Optional train-only loss masks; original observations and labels stay intact."""
import numpy as np

from .contract import NOOP


def takeover_idle_ranges(dataset, maximum_frames):
    """Find short all-neutral human reaction delays after a real replay prefix.

    The entire chronological sequence remains context. This does not crop time,
    invent an earlier action, mask later stops, or change raw expert provenance.
    Only a contiguous, valid expert suffix after a nonexpert prefix is eligible.
    An overlong/all-idle suffix is left alone rather than partially relabeled.
    """
    if type(maximum_frames) is not int or not 0 <= maximum_frames <= 20:
        raise ValueError("Takeover reaction mask must be bounded to 0..20 frames")
    ranges = {}
    if maximum_frames == 0:
        return ranges
    for index, episode in enumerate(dataset.episodes):
        if episode["split"] != "train":
            raise ValueError("Takeover reaction mask is train-only")
        arrays = dataset.arrays(index)
        expert = np.asarray(arrays["expert"], dtype=bool)
        valid = np.asarray(arrays["valid"], dtype=bool)
        indices = np.flatnonzero(expert)
        if not len(indices) or not valid.all():
            continue
        start = int(indices[0])
        if start == 0 or not expert[start:].all():
            continue
        active = np.flatnonzero(np.any(arrays["actions"][start:] != np.asarray(NOOP), axis=1))
        if not len(active):
            continue
        length = int(active[0])
        if 0 < length <= maximum_frames:
            ranges[episode["id"]] = {"start": start, "end": start + length}
    return ranges


def apply_takeover_idle_mask(batch, items, ranges):
    """Return a loss-mask view without mutating original tensors or source data."""
    if not ranges:
        return batch, 0
    result = dict(batch)
    result["expert"] = batch["expert"].clone()
    excluded = 0
    for row, item in enumerate(items):
        span = None if item is None else ranges.get(item["episode_id"])
        if span is None:
            continue
        # end is the actual nonpadded boundary, not the configured chunk length.
        offset = item["start"]
        left = max(offset, span["start"]) - offset
        right = min(item["end"], span["end"]) - offset
        if right > left:
            selected = result["expert"][row, left:right] & result["valid"][row, left:right]
            excluded += int(selected.sum())
            result["expert"][row, left:right] = False
    return result, excluded
