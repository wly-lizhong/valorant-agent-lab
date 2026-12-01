"""Train-only reset examples; original frames, labels and full histories stay intact."""
from __future__ import annotations

import numpy as np

from .scenario import FRAME_STACK
from .dataset import expert_sample_mask, TAKEOVER_SCHEMA


def cap_idle_run_indices(actions, selected, episode_lengths, neutral, cap, eligible=None):
    """Bound repeated completely inactive labels, retaining raw histories and actions.

    Episode boundaries and gaps in the selected view break runs. For cap>=2 the
    first and last idle samples remain; all movement, aim, fire and reload labels
    remain. Eligibility is training metadata supplied by the caller, never a
    policy input. A zero cap preserves the legacy view exactly.
    """
    if isinstance(cap, (bool, np.bool_)) or not isinstance(cap, (int, np.integer)) or cap < 0:
        raise ValueError('Idle run cap must be a nonnegative integer')
    if cap == 0:
        return selected
    actions, selected, lengths, neutral = map(np.asarray, (actions, selected, episode_lengths, neutral))
    if (actions.ndim != 2 or actions.dtype.kind not in 'iu' or neutral.shape != (actions.shape[1],)
            or lengths.ndim != 1 or lengths.dtype.kind not in 'iu' or np.any(lengths <= 0)
            or int(lengths.sum()) != len(actions) or selected.ndim != 1
            or selected.dtype.kind not in 'iu' or not len(selected) or selected[0] < 0
            or selected[-1] >= len(actions) or np.any(selected[1:] <= selected[:-1])):
        raise ValueError('Idle cap requires valid episode lengths and sorted unique sample indices')
    allowed = np.ones(len(lengths), dtype=bool) if eligible is None else np.asarray(eligible)
    if allowed.shape != lengths.shape or allowed.dtype.kind != 'b':
        raise ValueError('Idle eligibility must contain one boolean per training episode')
    retained = np.ones(len(selected), dtype=bool)
    offset = 0
    for length, enabled in zip(lengths, allowed):
        end = offset + int(length)
        lo, hi = np.searchsorted(selected, [offset, end])
        if enabled:
            run = []
            def flush():
                if len(run) > cap:
                    retained[run] = False
                    keep = np.linspace(0, len(run) - 1, cap, dtype=np.int64)
                    retained[np.asarray(run)[keep]] = True
                run.clear()
            previous = None
            for position in range(lo, hi):
                index = int(selected[position])
                if previous is not None and index != previous + 1:
                    flush()
                if np.array_equal(actions[index], neutral):
                    run.append(position)
                else:
                    flush()
                previous = index
            flush()
        offset = end
    return selected[retained]


def reset_prefix_examples(episodes, selected):
    """Rebase the first active window to the same zero history used by env.reset.

    Skipping human reaction-time idles otherwise removes the only samples with
    incomplete histories. Each extra example retains its recorded action and
    the real frames since the first selected action; only older context is zero.
    The return columns are global sample index and number of retained frames.
    """
    if any(meta["split"] != "train" for _, meta in episodes):
        raise ValueError("Reset prefixes require training episodes only")
    selected = np.asarray(selected)
    counts = [int(expert_sample_mask(meta).sum()) for _, meta in episodes]
    total = sum(counts)
    if (selected.ndim != 1 or selected.dtype.kind not in "iu" or not len(selected)
            or selected[0] < 0 or selected[-1] >= total
            or np.any(selected[1:] <= selected[:-1])):
        raise ValueError("Selected samples must be sorted, unique training indices")
    rows, offset = [], 0
    for (_, meta), count in zip(episodes, counts):
        end = offset + count
        segment = selected[np.searchsorted(selected, offset):np.searchsorted(selected, end)]
        # A handoff is not env.reset: its recorded local prefix must remain in
        # every expert observation, never rebased to synthetic zero history.
        if meta.get("schema") == TAKEOVER_SCHEMA:
            offset = end
            continue
        if len(segment):
            first = int(segment[0])
            if not np.array_equal(segment, np.arange(first, end)):
                raise ValueError("Reset prefixes require a contiguous suffix after initial idle")
            # With no removed idle, these zero-padded samples already exist.
            if first > offset:
                rows.extend((int(index), j + 1) for j, index in enumerate(segment[:FRAME_STACK - 1]))
        offset = end
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def rehearsal_batch_indices(selected, prefixes, batch_size, fraction, seed, update):
    """Counter-based sampling, compatible with the original path at fraction=0."""
    if not np.isfinite(fraction) or not 0 <= fraction <= .5:
        raise ValueError("Reset-prefix fraction must be finite and between 0 and 0.5")
    rng = np.random.default_rng(np.random.SeedSequence([seed, update]))
    size = min(batch_size, len(selected))
    extra = min(int(size * fraction), len(prefixes))
    normal = rng.choice(selected, size=size - extra, replace=False)
    chosen = prefixes[rng.choice(len(prefixes), size=extra, replace=False)] if extra else prefixes[:0]
    return normal, chosen


def action_event_groups(actions, selected, *, head, neutral):
    """Group only selected labels; callers must supply the training cache."""
    actions, selected = np.asarray(actions), np.asarray(selected)
    if (actions.ndim != 2 or actions.dtype.kind not in 'iu' or not 0 <= head < actions.shape[1]
            or selected.ndim != 1 or selected.dtype.kind not in 'iu' or not len(selected)
            or selected.min() < 0 or selected.max() >= len(actions)
            or len(np.unique(selected)) != len(selected)):
        raise ValueError('Action groups require valid unique selected training indices')
    labels = actions[selected, head]
    return {int(label): selected[labels == label] for label in np.unique(labels) if label != neutral}


def event_rehearsal_indices(normal, groups, *, batch_size, fraction, seed, update):
    """Replace a bounded part of normal samples, balancing observed event bins.

    Rare classes may repeat; no new labels or artificial target values are made.
    Prefix examples are managed separately and never replaced here.
    """
    if not np.isfinite(fraction) or not 0 <= fraction <= .5:
        raise ValueError('Event fraction must be finite and between 0 and 0.5')
    count = int(batch_size * fraction)
    if not fraction:
        return normal
    if count < 1 or count > len(normal) or not groups or any(not len(v) for v in groups.values()):
        raise ValueError('Requested event sampling has no usable batch or event pool')
    rng = np.random.default_rng(np.random.SeedSequence([seed, update, 917]))
    classes = rng.permutation(sorted(groups))
    labels = np.resize(classes, count)
    sampled = np.array([rng.choice(groups[int(label)]) for label in labels], dtype=np.int64)
    return np.concatenate((normal[:-count], sampled))


def stationary_history_rows(count, fraction, seed, update):
    """Deterministic augmentation of non-prefix rows; inference is unchanged."""
    if not np.isfinite(fraction) or not 0 <= fraction <= .5:
        raise ValueError('Stationary-history fraction must be finite and between 0 and 0.5')
    rng = np.random.default_rng(np.random.SeedSequence([seed, update, 918]))
    return rng.choice(count, int(count * fraction), replace=False)
