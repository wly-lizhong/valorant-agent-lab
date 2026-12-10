"""Independent chronological streams, with explicit cursors and per-row warmup."""
import torch
import numpy as np


def initial_idle_limits(dataset, max_frames):
    """Only full expert episodes may crop initial NOOPs; replay context is sacred."""
    from .contract import NOOP
    limits=[]
    for index,episode in enumerate(dataset.episodes):
        if episode['split']!='train':
            raise ValueError('Initial idle augmentation is train-only')
        arrays=dataset.arrays(index)
        mask=np.asarray(arrays['valid']) & np.asarray(arrays['expert'])
        # Never crop a takeover warmup, invalid sample, or all-neutral episode.
        active=np.flatnonzero(np.any(np.asarray(arrays['actions'])!=np.asarray(NOOP),axis=1))
        limits.append(min(int(active[0]),max_frames) if mask.all() and len(active) else 0)
    return limits


def stream_items(dataset, progress, *, batch_size, length, idle_limits=None, seed=0, episode_order=None):
    """Assign whole episodes in the frozen order; never shuffle frames or mix state."""
    if 'streams' not in progress:
        progress['streams'] = [None] * batch_size
        progress['next_episode'] = 0
    if len(progress['streams']) != batch_size:
        raise ValueError('Resume stream count differs from frozen batch size')
    items = []
    for row, cursor in enumerate(progress['streams']):
        count = len(dataset.episodes) if episode_order is None else len(episode_order)
        if cursor is None and progress['next_episode'] < count:
            position = progress['next_episode']
            index = position if episode_order is None else episode_order[position]
            offset=0
            if idle_limits is not None:
                # Per-epoch/index generator is independent of model/dropout RNG
                # and is reconstructible after an interrupted optimizer update.
                offset=int(np.random.default_rng([seed,progress['epoch'],index]).integers(idle_limits[index]+1))
                progress['initial_idle_frames_skipped']=progress.get('initial_idle_frames_skipped',0)+offset
                progress['initial_idle_episodes_cropped']=progress.get('initial_idle_episodes_cropped',0)+int(offset>0)
            cursor = {'episode': index, 'offset': offset}
            if idle_limits is not None:cursor['start_offset']=offset
            progress['next_episode'] += 1
            progress['streams'][row] = cursor
        item=None if cursor is None else dataset.chunk(cursor['episode'], cursor['offset'], length)
        if item is not None and 'start_offset' in cursor and cursor['offset']==cursor['start_offset']:
            item['reset'][0]=True
        items.append(item)
    if not any(item is not None for item in items):
        raise ValueError('Empty active stream batch')
    return items


def advance_streams(dataset, progress, items, *, episode_count=None):
    for row, item in enumerate(items):
        if item is not None:
            if item['episode_end']:
                progress['streams'][row] = None
            else:
                progress['streams'][row]['offset'] = item['end']
    if all(c is None for c in progress['streams']):
        if progress['next_episode'] != (len(dataset.episodes) if episode_count is None else episode_count):
            return
        progress['epoch'] += 1
        progress['next_episode'] = 0


def tensor_batch(items, cache, device):
    from .training import tensor_chunk
    from .contract import NOOP
    exemplar = next(item for item in items if item is not None)
    first = tensor_chunk(exemplar, cache, device)
    rows = []
    for item in items:
        if item is None:
            row = {key: torch.zeros_like(value) for key, value in first.items()}
            for key in ('actions', 'previous_actions'):
                row[key][:] = torch.tensor(NOOP, device=device)
        else:
            row = first if item is exemplar else tensor_chunk(item, cache, device)
        rows.append(row)
    return {key: torch.cat([row[key] for row in rows], dim=0) for key in first}


def batched_sequence_chunk(model, data, state=None, *, encoded=False, supervision=True, objective=None):
    """Batch rows with equal warmup boundaries; prefix gradients remain absent.

    Different corrections can begin their expert suffix at different times.
    Grouping by that boundary permits actual B>1 model calls without allowing
    another row's expert loss to backpropagate through a replay-only prefix.
    """
    from .training import sequence_chunk
    b, t = data['valid'].shape
    active = data['expert'].bool() & data['valid'].bool()
    groups = {}
    for row in range(b):
        eligible = torch.nonzero(active[row]).flatten()
        warm = int(eligible[0]) if len(eligible) else t
        groups.setdefault(warm, []).append(row)
    states = [None] * b
    losses = []
    count = 0
    for rows in groups.values():
        indices = torch.tensor(rows, device=data['frames'].device)
        subset = {key: value.index_select(0, indices) for key, value in data.items()}
        prior = None if state is None else tuple(value.index_select(0, indices) for value in state)
        # The group has one common first-expert boundary. The single-stream
        # implementation handles a group when its explicit batch guard is off.
        loss, after, supervised = sequence_chunk(model, subset, prior, encoded=encoded,
            supervision=supervision, objective=objective, _same_boundary=True)
        for offset, row in enumerate(rows):
            states[row] = tuple(value[offset:offset+1] for value in after)
        if loss is not None:
            losses.append(loss * supervised)
            count += supervised
    combined = tuple(torch.cat([row[h] for row in states], dim=0) for h in range(2))
    return (sum(losses) / count if count else None), combined, count
