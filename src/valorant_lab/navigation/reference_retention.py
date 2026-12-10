"""Frozen actual-state policy consistency. These records are NOT experts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

VERSION = 'navigation-reference-states-v1'


def base_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not name.startswith('state_action_residual.'):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def decode(model, fusion, conditions=None):
    """No history is rebuilt here: only unchanged-base head features are legal."""
    chosen, embeddings, logits = [], [], []
    if fusion.ndim != 2 or fusion.shape[1] != 256:
        raise ValueError('Expected frozen full-history fusion features')
    for j, head in enumerate(model.heads):
        features = torch.cat([fusion, *embeddings], -1)
        value = head(features)
        if model.backward_residual is not None and j in (2, 3):
            value = value + model.backward_residual(j, features, chosen[0])
        if model.state_action_residual is not None:
            value = value + model.state_action_residual(j, features, forward_choice=chosen[0] if chosen else None)
        action = value.argmax(-1) if conditions is None else conditions[:, j]
        logits.append(value)
        chosen.append(action)
        embeddings.append(model.condition[j](action))
    return logits, torch.stack(chosen, -1)


def owned_mask(phase, owner_navigation, actual_matches, valid, parked):
    """Pause/takeover/release and invalid/terminal safety outputs are context."""
    return (phase == 2) & owner_navigation & actual_matches & valid & ~parked


def backward_reference_loss(output, reference, actions, expert, valid, old_rows):
    """Separate rare old backward contexts; never constrain new expert answers."""
    if reference is None or expert.shape != actions.shape[:2] or valid.shape != expert.shape or old_rows.shape != actions.shape[:1]:
        raise ValueError('Aligned approved old expert contexts required')
    eligible = expert.bool() & valid.bool() & old_rows[:, None] & (actions[..., 0] == 2)
    terms = []
    for j, (student, parent) in enumerate(zip(output.logits, reference.logits)):
        logp = F.log_softmax(parent.detach(), -1)
        use = eligible & (parent.detach().argmax(-1) == actions[..., j])
        divergence = (logp.exp() * (logp - F.log_softmax(student, -1))).sum(-1)
        terms.append((divergence * use).sum() / use.sum().clamp_min(1))
    return sum(terms) / 4, int(eligible.sum())


class ReferenceStates:
    def __init__(self, path, expected_sha):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError('Reference manifest identity mismatch')
        self.manifest = json.loads(path.read_text())
        m = self.manifest
        if (m['schema'] != VERSION or m['role'] != 'reference-consistency-only'
                or m['train_eligible'] is not False or m.get('admitted') is not True
                or not 1 <= len(m['episodes']) <= 32):
            raise ValueError('Explicit non-expert consistency manifest required')
        arrays = []
        for e in m['episodes']:
            if e['split'] != 'train' or not e['strict_success'] or e['false_arrival'] or e['max_stall'] > 3:
                raise ValueError('Only independently successful TRAIN reference episodes')
            file = (path.parent / e['file']).resolve()
            if not file.is_relative_to(path.parent.resolve()) or hashlib.sha256(file.read_bytes()).hexdigest() != e['sha256']:
                raise ValueError('Reference data path/identity mismatch')
            with np.load(file, allow_pickle=False) as raw:
                d = {k: raw[k] for k in raw.files}
            count = len(d['eligible'])
            if not 1 <= count <= 1200 or d['fusion'].shape != (count, 256) or d['condition'].shape != (count, 4):
                raise ValueError('Wrong frozen feature shape')
            if not np.issubdtype(d['condition'].dtype, np.integer) or any(
                    d[k].shape != (count,) or d[k].dtype != np.bool_
                    for k in ('eligible', 'expert', 'owner_navigation', 'actual_matches', 'valid', 'parked')):
                raise ValueError('Explicit boolean masks and integer conditions required')
            if d['phase'].shape != (count,):
                raise ValueError('Control phase shape mismatch')
            mask = owned_mask(d['phase'], d['owner_navigation'], d['actual_matches'], d['valid'], d['parked'])
            if d['expert'].any() or not np.array_equal(mask, d['eligible']):
                raise ValueError('Reference states are never expert/control-handoff labels')
            for j, size in enumerate((3, 3, 3, 9)):
                if d['logits_' + str(j)].shape != (count, size) or ((d['condition'][:, j] < 0) | (d['condition'][:, j] >= size)).any():
                    raise ValueError('Wrong reference action semantics')
            if any(not np.isfinite(d[k]).all() for k in ['fusion', 'logits_0', 'logits_1', 'logits_2', 'logits_3']):
                raise ValueError('Nonfinite reference')
            arrays.append({k: d[k][mask] for k in ['fusion', 'condition', 'logits_0', 'logits_1', 'logits_2', 'logits_3']})
        self.data = {k: np.concatenate([d[k] for d in arrays]) for k in arrays[0]}
        self.count = len(self.data['fusion'])
        if not 1 <= self.count <= 20000:
            raise ValueError('Empty/unbounded reference states')
        self.bound_model = None
        self._constraint_tensors = None

    def bind(self, model):
        if model.schema not in ('navigation-direct-goal-v16','navigation-direct-goal-v17') or base_digest(model) != self.manifest['base_sha256']:
            raise ValueError('Frozen feature cache does not match the complete base model')
        if any(p.requires_grad and not n.startswith('state_action_residual.') for n, p in model.named_parameters()):
            raise ValueError('Cached reference features require every inherited parameter frozen')
        self.bound_model = model
        self._constraint_tensors = None

    @torch.no_grad()
    def action_violations(self, device):
        """All eligible actual states, free head decoding, no expert labels."""
        if self.bound_model is None:
            raise ValueError('Bind and validate the frozen model first')
        if self._constraint_tensors is None:
            self._constraint_tensors = (
                torch.as_tensor(self.data['fusion'], device=device),
                torch.as_tensor(self.data['condition'], device=device).long())
        fusion, target = self._constraint_tensors
        if fusion.device != torch.device(device):
            # Unindexed CUDA means the currently selected CUDA device.
            if not (str(device) == 'cuda' and fusion.is_cuda):
                raise ValueError('Reference constraint device changed')
        changed = torch.zeros((), dtype=torch.long, device=fusion.device)
        for lo in range(0, self.count, 256):
            _, actual = decode(self.bound_model, fusion[lo:lo + 256])
            changed += (actual != target[lo:lo + 256]).sum()
        return int(changed)

    def loss(self, indices, device):
        if self.bound_model is None:
            raise ValueError('Bind and validate the frozen model first')
        q = np.asarray(indices)
        if q.ndim != 1 or not 1 <= len(q) <= 256 or q.min() < 0 or q.max() >= self.count:
            raise ValueError('Bounded reference indices required')
        values = {k: torch.as_tensor(v[q], device=device) for k, v in self.data.items()}
        logits, _ = decode(self.bound_model, values['fusion'], values['condition'].long())
        return sum(F.kl_div(F.log_softmax(value, -1), F.softmax(values['logits_' + str(j)], -1), reduction='batchmean')
                   for j, value in enumerate(logits)) / 4
