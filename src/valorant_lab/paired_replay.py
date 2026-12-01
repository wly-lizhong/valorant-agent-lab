"""Train-only paired renderer observations, preserving every human action label."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def validate_pairs(arrays, manifest, training_labels, observation_shape, action_sizes):
    """Verify bank identities against independently loaded TRAIN labels."""
    if manifest.get('schema') != 'valorant-paired-replay-v1' or manifest.get('split') != 'train':
        raise ValueError('Paired replay must be a versioned train-only bank')
    refs = manifest.get('samples', [])
    if not refs or set(arrays) != {'native', 'replayed', 'actions'}:
        raise ValueError('Incomplete paired replay bank')
    n = len(refs)
    for key in ('native', 'replayed'):
        if arrays[key].dtype != np.uint8 or arrays[key].shape != (n, *observation_shape):
            raise ValueError('Paired pixels violate the observation contract')
    actions = arrays['actions']
    if actions.dtype.kind not in 'iu' or actions.shape != (n, len(action_sizes)):
        raise ValueError('Paired actions violate the action contract')
    if np.any(actions < 0) or np.any(actions >= np.asarray(action_sizes)):
        raise ValueError('Invalid paired action label')
    seen = set()
    for i, ref in enumerate(refs):
        pair = (ref.get('episode_id'), ref.get('index'))
        if pair in seen or pair not in training_labels:
            raise ValueError('Unknown/duplicate/nontraining paired source')
        seen.add(pair)
        if not np.array_equal(actions[i], training_labels[pair]):
            raise ValueError('Paired replay changed the original human label')
        errors = [ref.get(k) for k in ('position_error', 'yaw_error', 'pitch_error')]
        if any(type(x) not in (float, int) or not np.isfinite(x) for x in errors):
            raise ValueError('Missing physical alignment evidence')
        if abs(errors[0]) > .01 or max(abs(errors[1]), abs(errors[2])) > .001:
            raise ValueError('Replay physical state differs from its source frame')
    return arrays


def load_pair_bank(directory, episodes, config):
    from .bc_checkpoint import dataset_fingerprint
    from .dataset import sha256, read_demonstration_chunk, TAKEOVER_SCHEMA
    from .scenario import action_sizes
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    train = [e for e in episodes if e[1]['split'] == 'train']
    if any(m.get('schema') == TAKEOVER_SCHEMA for _, m in train):
        raise ValueError('Takeover corrections require actual local history; legacy paired replay cannot relabel their prefix')
    if dataset_fingerprint(train) != manifest.get('dataset_fingerprint'):
        raise ValueError('Paired replay source data identity changed')
    artifact = directory/'pairs.npz'
    if sha256(artifact) != manifest.get('npz_sha256'):
        raise ValueError('Paired replay pixel bank hash changed')
    with np.load(artifact, allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in archive.files}
    labels = {}
    wanted = {r['episode_id'] for r in manifest['samples']}
    for path, meta in train:
        if meta['episode_id'] not in wanted:
            continue
        actions = np.concatenate([read_demonstration_chunk(path,meta,i)[1] for i in range(len(meta['chunks']))])
        labels.update({(meta['episode_id'], i):a for i,a in enumerate(actions)})
    validate_pairs(arrays, manifest, labels, (12, config['height'], config['width']), action_sizes(config))
    identity = dict(schema=manifest['schema'], manifest_sha256=sha256(directory/'manifest.json'),
        npz_sha256=manifest['npz_sha256'], samples=len(manifest['samples']), dataset_fingerprint=manifest['dataset_fingerprint'])
    return arrays, identity


def paired_rows(batch_size, samples, fraction, seed, update):
    if not np.isfinite(fraction) or not 0 <= fraction <= .5 or min(batch_size,samples) < 1:
        raise ValueError('Invalid paired replay fraction or population')
    rng = np.random.default_rng(np.random.SeedSequence([seed, update, 9817]))
    count = int(batch_size*fraction)
    # Random rows: never overwrite all reset-prefix examples at the batch tail.
    return rng.choice(batch_size, count, replace=False), rng.integers(0, samples, count)


def balanced_pair_indices(selected, groups, fraction, seed, update):
    """Replace a bounded fraction with uniformly chosen observed pitch bins."""
    if not np.isfinite(fraction) or not 0 <= fraction <= .5:
        raise ValueError('Invalid paired pitch-balance fraction')
    if not fraction or not len(selected):
        return selected
    if not groups or any(len(indices) == 0 for indices in groups.values()):
        raise ValueError('Pitch balancing needs observed nonempty groups')
    rng = np.random.default_rng(np.random.SeedSequence([seed, update, 9818]))
    output = selected.copy()
    bins = sorted(groups)
    for row in rng.choice(len(selected), int(len(selected)*fraction), replace=False):
        group = groups[bins[int(rng.integers(len(bins)))]]
        output[row] = group[int(rng.integers(len(group)))]
    return output


def mix_paired_batch(images, actions, bank, *, fraction, seed, update,
                     pitch_groups=None, pitch_balance_fraction=0.):
    import torch
    rows, selected = paired_rows(len(images), len(bank[0]), fraction, seed, update)
    selected = balanced_pair_indices(selected, pitch_groups, pitch_balance_fraction, seed, update)
    if not len(rows):
        return images, actions
    output, labels = images.clone(), actions.clone()
    target = torch.as_tensor(rows, device=images.device)
    index = torch.as_tensor(selected, device=bank[0].device)
    output[target] = bank[0][index].to(images.device)
    labels[target.to(actions.device)] = bank[1][index].to(actions.device)
    return output, labels
