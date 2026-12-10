"""Optional old-policy retention on disjoint approved train trajectories.

The frozen teacher supplies distributions, not new human action labels. Both
policies consume the same real previous actions and current expert head context;
their recurrent states are independent. Replay-only prefixes remain no-grad.
"""
from __future__ import annotations

import math
from pathlib import Path
import torch
from torch.nn import functional as F


def check_train_sources(corrections, retained):
    if any(e['split'] != 'train' for e in [*corrections, *retained]):
        raise ValueError('Only train trajectories may supply corrections or retention')
    new_ids = {x['id'] for x in corrections}
    new_sources = {x['source_fingerprint'] for x in corrections}
    if any(e['id'] in new_ids or e['source_fingerprint'] in new_sources for e in retained):
        raise ValueError('Old retention trajectories must be disjoint from correction trajectories')


def recurrent_retention_chunk(student, teacher, data, state=None, teacher_state=None, *, expert_weight=0.):
    """KL(teacher || student), with independent warmup for each batch row."""
    active = data['expert'].bool() & data['valid'].bool()
    groups = {}
    batch_size, length = active.shape
    for row in range(batch_size):
        indices = torch.nonzero(active[row]).flatten()
        warm = int(indices[0]) if len(indices) else length
        groups.setdefault(warm, []).append(row)
    student_states, teacher_states = [None] * batch_size, [None] * batch_size
    terms, count = [], 0
    for warm, rows in groups.items():
        idx = torch.tensor(rows, device=data['frames'].device)
        part = {key: value.index_select(0, idx) for key, value in data.items()}
        prior = None if state is None else tuple(x.index_select(0, idx) for x in state)
        teacher_prior = None if teacher_state is None else tuple(x.index_select(0, idx) for x in teacher_state)

        def forward(model, prior, start, end, labels):
            return model(part['frames'][:, start:end], part['previous_actions'][:, start:end],
                         state=prior, valid=part['valid'][:, start:end], reset=part['reset'][:, start:end],
                         encoded=True, labels=part['actions'][:, start:end] if labels else None)

        if warm:
            with torch.no_grad():
                prior = tuple(x.detach() for x in forward(student, prior, 0, warm, False).state)
                teacher_prior = tuple(x.detach() for x in forward(teacher, teacher_prior, 0, warm, False).state)
        if warm < length:
            out = forward(student, prior, warm, length, True)
            with torch.no_grad():
                target = forward(teacher, teacher_prior, warm, length, True)
            mask = part['expert'][:, warm:].bool() & part['valid'][:, warm:].bool()
            n = int(mask.sum())
            heads = [F.kl_div(F.log_softmax(logits[mask], -1), F.softmax(old[mask], -1),
                              reduction='none').sum(-1).mean()
                     for logits, old in zip(out.logits, target.logits)]
            term = torch.stack(heads).mean()
            if expert_weight:
                # Actual recorded human labels, never the teacher's argmax. Keep
                # ordinary CE here: no class/event rebalance or neutral-only mask.
                expert_heads = [F.cross_entropy(logits[mask], part['actions'][:, warm:, i][mask])
                                for i, logits in enumerate(out.logits)]
                term = term + expert_weight * torch.stack(expert_heads).mean()
            terms.append(term * n)
            count += n
            prior, teacher_prior = out.state, target.state
        for i, row in enumerate(rows):
            student_states[row] = tuple(x[i:i+1].detach() for x in prior)
            teacher_states[row] = tuple(x[i:i+1].detach() for x in teacher_prior)
    combine = lambda values: tuple(torch.cat([row[i] for row in values], 0) for i in range(2))
    return (sum(terms) / count if count else None), combine(student_states), combine(teacher_states), count


class RecurrentRetention:
    def __init__(self, options, correction_data, student, parent, parent_sha256, config, device):
        from .data import SequenceDataset
        from .cache import FeatureCache
        from .training import load_policy
        from ..dataset import sha256
        required = {'dataset', 'features', 'weight', 'batch_size'}
        if not required <= set(options) or set(options) - required - {'expert_weight'}:
            raise ValueError('Explicit retention dataset, features, weight and batch_size required')
        weight, batch = options['weight'], options['batch_size']
        expert_weight = options.get('expert_weight', 0.)
        if (isinstance(expert_weight, bool) or not isinstance(expert_weight, (int, float))
                or not math.isfinite(expert_weight) or not 0 <= expert_weight <= 1):
            raise ValueError('Old expert supervision weight must be finite in [0,1]')
        if isinstance(weight, bool) or not math.isfinite(weight) or not 0 < weight <= 4:
            raise ValueError('Bounded finite retention weight required')
        if type(batch) is not int or not 1 <= batch <= 8:
            raise ValueError('Retention streams must be bounded to1..8')
        if not parent or not config.freeze_visual or config.previous_action_dropout:
            raise ValueError('Retention needs a verified parent, frozen vision and unmasked actual context')
        self.data = SequenceDataset(options['dataset'], split='train')
        check_train_sources(correction_data.episodes, self.data.episodes)
        self.cache = FeatureCache(options['features'], self.data, student)
        if sha256(Path(parent)) != parent_sha256:
            raise ValueError('Frozen retention teacher identity mismatch')
        self.teacher, _ = load_policy(parent, device)
        self.teacher.eval().requires_grad_(False)
        self.weight, self.batch_size, self.length, self.device = weight, batch, config.chunk_length, device
        self.expert_weight = float(expert_weight)
        self.progress = dict(epoch=0, expert_context_frames=0, replay_context_frames=0, episodes={})
        self.state = self.teacher_state = None
        self.identity = dict(schema='recurrent-policy-retention-v1', teacher_sha256=parent_sha256,
                             dataset=self.data.manifest['identity_sha256'], features=self.cache.manifest['identity_sha256'],
                             weight=weight, batch_size=batch, chunk_length=self.length,
                             targets='frozen-policy distributions; not human labels', split='train',
                             conditioning='actual previous actions; matching recorded current-head context',
                             prefix='unsupervised independent warmup; never KL or expert labels')
        if self.expert_weight:
            self.identity.update(schema='recurrent-policy-retention-expert-v2',
                                 expert_weight=self.expert_weight,
                                 expert_targets='approved recorded human actions; unweighted CE on valid expert mask')
            self.progress['expert_labels_presented'] = 0

    def loss(self, student):
        from .batching import stream_items, tensor_batch, advance_streams
        # Entirely replay-only chunks advance state but never create loss targets.
        limit = sum((e['steps'] + self.length - 1) // self.length for e in self.data.episodes) + 1
        for _ in range(limit):
            items = stream_items(self.data, self.progress, batch_size=self.batch_size, length=self.length)
            batch = tensor_batch(items, self.cache, self.device)
            value, self.state, self.teacher_state, count = recurrent_retention_chunk(
                student, self.teacher, batch, self.state, self.teacher_state,
                expert_weight=self.expert_weight)
            masks = batch['expert'].bool() & batch['valid'].bool()
            self.progress['expert_context_frames'] += count
            if self.expert_weight:
                self.progress['expert_labels_presented'] += count
            self.progress['replay_context_frames'] += int((~batch['expert'].bool() & batch['valid'].bool()).sum())
            for item, frames in zip(items, masks.sum(1).tolist()):
                if item is not None:
                    key = item['episode_id'];self.progress['episodes'][key] = self.progress['episodes'].get(key, 0) + frames
            old_epoch = self.progress['epoch']
            advance_streams(self.data, self.progress, items)
            if self.progress['epoch'] != old_epoch:
                self.state = self.teacher_state = None
            if value is not None:
                return value
        raise ValueError('Retention data has no eligible expert-origin observations')

    def state_dict(self):
        return dict(identity=self.identity, progress=self.progress, state=self.state, teacher_state=self.teacher_state)

    def load_state_dict(self, value):
        if value['identity'] != self.identity:
            raise ValueError('Retention resume inputs changed')
        self.progress, self.state, self.teacher_state = value['progress'], value['state'], value['teacher_state']
