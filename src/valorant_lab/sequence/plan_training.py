"""Finite BC for source-plan-v2. RGB history is continuous; labels forecast one window.

This module does not import Torch until execution, so admission/config checks are
usable on a recorder machine. Technical v1 clips cannot become learning inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np

from ..dataset import sha256, write_json
from ..scenario import digest
from ..source_capture import frame_at
from .source_plan import LABEL_VERSION, SCHEMA, derive_plan, supervised_pair
from .plan_observation import LEGACY_PROJECTION,project_observation,validate_projection

DATASET_SCHEMA = 'source-plan-dataset-v2'
RUN_SCHEMA = 'source-plan-training-v2'


@dataclass(frozen=True)
class PlanTrainConfig:
    seed: int = 12042
    chunk_length: int = 16
    max_updates: int = 64
    max_epochs: int = 16
    max_seconds: float = 600.
    head_lr: float = 3e-5
    memory_lr: float = 1e-5
    auxiliary_lr: float = 3e-4
    grad_clip: float = 1.
    checkpoint_interval: int = 32
    validation_interval: int = 32
    budget_profile: str = 'technical_smoke'
    fire_positive_weight: float = 1.
    event_weight: float = 1.
    initial_idle_context: bool = False
    key_edge_weight: float = 1.
    turn_positive_weight: float = 1.
    observation_projection: str = LEGACY_PROJECTION
    handoff_idle_context: bool = False
    parallel_trajectories: int = 1
    feature_cache_mib: int = 0  # Opt-in; old training and inference retain their path.

    def validate(self):
        validate_projection(self.observation_projection)
        limits = {'technical_smoke': 128, 'bounded_bc': 4096}
        if self.budget_profile not in limits:
            raise ValueError('Unknown finite training budget profile')
        update_limit = limits[self.budget_profile]
        for name, low, high in (
                ('seed', 0, 2**32-1), ('chunk_length', 1, 32), ('parallel_trajectories', 1, 4),
                ('feature_cache_mib', 0, 4096),
                ('max_updates', 1, update_limit), ('max_epochs', 1, 128),
                ('checkpoint_interval', 1, update_limit), ('validation_interval', 1, update_limit)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'Invalid bounded {name}')
        if not math.isfinite(self.max_seconds) or not 1 <= self.max_seconds <= 1200:
            raise ValueError('This adaptation batch is limited to 1200 seconds')
        for name in ('head_lr', 'memory_lr', 'auxiliary_lr', 'grad_clip'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid finite {name}')
        if not math.isfinite(self.fire_positive_weight) or not 1. <= self.fire_positive_weight <= 8.:
            raise ValueError('Fire positive weight must be finite and between 1 and 8')
        if not math.isfinite(self.event_weight) or not 1. <= self.event_weight <= 8.:
            raise ValueError('Event weight must be finite and between 1 and 8')
        if type(self.initial_idle_context) is not bool:
            raise ValueError('Initial idle context must be an explicit boolean')
        if type(self.handoff_idle_context) is not bool:
            raise ValueError('Handoff idle context must be an explicit boolean')
        if not math.isfinite(self.key_edge_weight) or not 1. <= self.key_edge_weight <= 8.:
            raise ValueError('Key edge weight must be finite and between 1 and 8')
        if (type(self.turn_positive_weight) not in (int, float)
                or not math.isfinite(self.turn_positive_weight)
                or not 1. <= self.turn_positive_weight <= 8.):
            raise ValueError('Turn positive weight must be finite and between 1 and 8')


def targets_for_rows(rows):
    """The observation at i never consumes the image or state from i+1."""
    return [derive_plan(rows[i+1]) if i+1 < len(rows) and supervised_pair(row, rows[i+1])
            else None for i, row in enumerate(rows)]


def has_supervision(label):
    return bool(label is not None and (any(label['angle_mask']) or np.any(label['key_mask'])))


def initial_idle_labels(labels, *, enabled=False):
    """Optional train-only startup loss mask; never trim actual visual history.

    Only an uninterrupted, fully observed, exactly zero-input prefix before a
    real expert action is eligible. Tiny turns count as actions. Gaps, masked
    inputs, takeover context, and all-idle clips fail closed. Raw labels and
    middle-of-task stops are preserved. This is an experimental data recipe,
    not a claim that human startup waiting is necessarily erroneous.
    """
    effective = list(labels)
    if not enabled:
        return effective, 0
    previous = None
    for index, label in enumerate(labels):
        if (label is None or label.get('role') == 'replay_context'
                or not all(label['angle_mask'])
                or (previous is not None and label['target_window'] != previous+1)):
            return effective, 0
        valid = label['valid']
        if not any(valid) or any(not all(mask) for flag, mask in zip(valid, label['key_mask']) if flag):
            return effective, 0
        active = any(any(keys) for flag, keys in zip(valid, label['keys']) if flag)
        active |= any(value != 0. for value in label['requested_angles'])
        if active:
            effective[:index] = [None]*index
            return effective, index
        previous = label['target_window']
    return effective, 0


def handoff_idle_labels(rows, labels, *, enabled=False):
    """Keep takeover reaction frames as context, without teaching a stalled action.

    Only the uninterrupted, fully known zero-input start of a human correction
    following a replay prefix qualifies. We inspect native ticks, so cancelling
    mouse deltas still count as a real input. Later stops/releases are unchanged.
    Raw rows/labels and the full chronological observation sequence are retained.
    """
    original = list(labels)
    if len(rows) != len(labels):
        raise ValueError('Handoff rows/labels must align')
    if not enabled or not rows:
        return original, 0
    start = next((i for i, row in enumerate(rows) if row.get('role') == 'human_correction'), None)
    if start is None or start == 0:
        return original, 0
    episode = rows[start].get('episode'); generation = rows[start].get('control_generation')
    if (not episode or type(generation) is not int
            or rows[start-1].get('control_generation') != generation-1
            or any(r.get('role') != 'replay_context' or r.get('episode') != episode for r in rows[:start])
            or any(r.get('role') != 'human_correction' or r.get('episode') != episode
                   or r.get('control_generation') != generation for r in rows[start:])):
        return original, 0

    def activity(row):
        ticks = row.get('ticks')
        if not isinstance(ticks, list) or not ticks:
            return None
        active = False
        for tick in ticks:
            keys = tick.get('keys'); yaw = tick.get('requested_yaw'); pitch = tick.get('requested_pitch')
            if (not isinstance(keys, list) or len(keys) != 7 or any(type(k) is not bool for k in keys)
                    or type(yaw) not in (int, float) or type(pitch) not in (int, float)
                    or not math.isfinite(yaw) or not math.isfinite(pitch)):
                return None
            active |= any(keys) or yaw != 0. or pitch != 0.
        return active

    # The unpaired first handoff tick might already contain the first action.
    if activity(rows[start]) is not False:
        return original, 0
    pending = []
    for i in range(start, len(rows)-1):
        label = labels[i]
        if (label is None or label.get('role') != 'human_correction'
                or label.get('target_window') != rows[i+1].get('index')
                or rows[i+1].get('index') != rows[i].get('index', -2)+1
                or not all(label['angle_mask'])
                or not any(label['valid'])
                or any(not all(mask) for valid, mask in zip(label['valid'], label['key_mask']) if valid)):
            return original, 0
        active = activity(rows[i+1])
        if active is None:
            return original, 0
        if active:
            effective = list(original)
            for index in pending:
                effective[index] = None
            return effective, len(pending)
        pending.append(i)
    # No observed expert action: do not infer a reaction period.
    return original, 0


def event_weights(labels, weight=1.):
    """Train-only importance, without relabeling, dropping or reordering frames.

    A valid physical key edge or change of turning direction (>0.25 degrees)
    weights this expert window and the next continuous expert window. Unknown
    observations/control boundaries reset edge tracking; padding does not.
    Labels are supervision only, never features for the policy.
    """
    if not math.isfinite(weight) or not 1. <= weight <= 8.:
        raise ValueError('Event weight must be bounded')
    weights = [1.] * len(labels)
    if weight == 1.:
        return weights
    keys = [None]*7; angles = [None]*2; previous = None
    for i, label in enumerate(labels):
        if not has_supervision(label):
            keys = [None]*7; angles = [None]*2; previous = None
            continue
        window = label['target_window']
        if previous is None or window != previous+1:
            keys = [None]*7; angles = [None]*2
        event = False
        valid = label.get('valid', [any(row) for row in label['key_mask']])
        for slot, active in enumerate(valid):
            if not active:
                continue
            for k in range(7):
                if not label['key_mask'][slot][k]:
                    keys[k] = None
                    continue
                value = bool(label['keys'][slot][k])
                event |= value if keys[k] is None else value != keys[k]
                keys[k] = value
        for axis in range(2):
            if not label['angle_mask'][axis]:
                angles[axis] = None
                continue
            value = label['requested_angles'][axis]
            direction = int(value > .25)-int(value < -.25)
            event |= bool(direction) if angles[axis] is None else direction != angles[axis]
            angles[axis] = direction
        if event:
            weights[i] = float(weight)
            if i+1 < len(labels) and has_supervision(labels[i+1]) and labels[i+1]['target_window'] == window+1:
                weights[i+1] = float(weight)
        previous = window
    return weights


def key_edge_weights(labels, weight=1.):
    """Only known press/release ticks get extra expert cost; no label/input changes.

    Unknown keys, context and discontinuous target windows break edge tracking.
    A valid three-tick window keeps history through its unused fourth slot.
    """
    if not math.isfinite(weight) or not 1. <= weight <= 8.:
        raise ValueError('Key edge weight must be bounded')
    weights=np.ones((len(labels),4,7),dtype=float)
    if weight==1.:return weights.tolist()
    previous=None;keys=[None]*7
    for i,label in enumerate(labels):
        if not has_supervision(label):
            previous=None;keys=[None]*7
            continue
        window=label['target_window']
        if previous is None or window!=previous+1:keys=[None]*7
        for slot,valid in enumerate(label['valid']):
            if not valid:continue
            for k in range(7):
                if not label['key_mask'][slot][k]:
                    keys[k]=None
                    continue
                value=bool(label['keys'][slot][k])
                if keys[k] is not None and value!=keys[k]:weights[i,slot,k]=weight
                keys[k]=value
        previous=window
    return weights.tolist()


class PlanDataset:
    def __init__(self, manifest_path, *, observation_projection=LEGACY_PROJECTION):
        from ..plan_capture import load_plan_clip
        self.observation_projection=validate_projection(observation_projection)
        path = Path(manifest_path).resolve()
        spec = json.loads(path.read_text(encoding='utf-8-sig'))
        if set(spec) != {'schema', 'train', 'validation'} or spec['schema'] != DATASET_SCHEMA:
            raise ValueError('Explicit train/validation plan dataset required; dev/test are not admitted')
        if not isinstance(spec['train'], list) or not spec['train'] or not isinstance(spec['validation'], list):
            raise ValueError('At least one formal train clip is required')
        self.clips = {'train': [], 'validation': []}
        seen_ids, seen_facts, seen_scenes, seen_corrections = set(), set(), {}, set()
        for split in self.clips:
            for location in spec[split]:
                if not isinstance(location, str) or not location:
                    raise ValueError('Dataset entries must be explicit clip paths')
                directory = (path.parent / location).resolve()
                meta, rows = load_plan_clip(directory, require_accepted=True,
                                            for_learning=split == 'train', verify_frames=True)
                expected_purpose = 'supervised_demonstration' if split == 'train' else 'independent_validation'
                if meta['split'] != split or meta['purpose'] != expected_purpose:
                    raise ValueError('Dataset partition/purpose mismatch')
                identity = meta['clip_id']
                facts = meta['files']['steps.jsonl']
                scene = (meta['scenario_hash'], meta['engine_seed'])
                correction=meta.get('correction_case_id')
                own_origin=dict(clip_id=identity,capture_sha256=sha256(directory/'capture.json'))
                origin=meta.get('correction_origin',own_origin)
                prior=seen_scenes.get(scene,[])
                # Same train seed is intentional for actual off-trajectory
                # corrections, never permission for duplicate starters or any
                # split overlap. The loader has verified each parent binding.
                allowed_shared=bool(prior and split=='train' and all(
                    old['split']=='train' and old['origin']==origin and (correction or old['correction'])
                    for old in prior))
                if (identity in seen_ids or facts in seen_facts or correction and correction in seen_corrections
                        or prior and not allowed_shared):
                    raise ValueError('Duplicate clip, native facts, or scenario/seed across this dataset')
                seen_ids.add(identity); seen_facts.add(facts)
                if correction:seen_corrections.add(correction)
                seen_scenes.setdefault(scene,[]).append(dict(split=split,origin=origin,correction=correction))
                labels = targets_for_rows(rows)
                if not any(has_supervision(label) for label in labels):
                    raise ValueError('Clip has no causally paired expert labels')
                self.clips[split].append(dict(directory=directory, meta=meta, rows=rows, labels=labels))
        self.identity = {
            'schema': DATASET_SCHEMA, 'manifest_sha256': sha256(path),
            'clips': {split: [dict(clip_id=c['meta']['clip_id'], split=split,
                                 capture_sha256=sha256(c['directory']/'capture.json'),
                                 files=c['meta']['files'], scenario_hash=c['meta']['scenario_hash'],
                                 engine_seed=c['meta']['engine_seed'],
                                 request_sha256=c['meta'].get('request_sha256'),
                                 expert_windows=sum(has_supervision(v) for v in c['labels']),
                                 windows=len(c['rows'])) for c in clips]
                      for split, clips in self.clips.items()}}
        self.identity['sha256'] = digest(self.identity)

    def chunk(self, split, index, start, length):
        clip = self.clips[split][index]; meta = clip['meta']
        shape = (meta['scenario']['height'], meta['scenario']['width'], 3)
        frames, labels, roles = [], [], []
        for i in range(start, min(start+length, len(clip['rows']))):
            # Local, actual observation-before-action only. No cloud-image splice.
            name = f'frame-{i:06d}.rgb.gz'
            if sha256(clip['directory']/name) != meta['files'][name]:
                raise ValueError('Frozen local observation changed while learning')
            rgb, _ = project_observation(frame_at(clip['directory'], i, shape),
                                horizontal_fov=meta['horizontal_fov'],version=self.observation_projection)
            frames.append(rgb); labels.append(clip['labels'][i]); roles.append(clip['rows'][i]['role'])
        if not frames:
            raise ValueError('Empty temporal chunk')
        return dict(frames=np.stack(frames), labels=labels, roles=roles, reset=start == 0)


def detach(state):
    return None if state is None else tuple(value.detach() for value in state)


def training_loss(prediction, label, *, fire_positive_weight=1., key_weights=None,
                  turn_positive_weight=1.):
    """Optional train-only cost for rare expert fire; runtime probabilities are unchanged.

    Weight 1 follows the original loss exactly. All releases, masked context,
    invalid fourth ticks and other action heads retain their original gradients.
    Offline validation deliberately continues to report the unweighted loss.
    """
    import torch
    from .plan_model import plan_loss
    from .source_plan import KEY_COLUMNS
    base = plan_loss(prediction, label)
    if turn_positive_weight != 1.:
        probabilities = prediction['original'].clamp(1e-7, 1-1e-7)
        device, dtype = probabilities.device, probabilities.dtype
        classes = torch.as_tensor(label['classes'], device=device, dtype=torch.long).reshape(-1, 2)
        residuals = torch.as_tensor(label['residuals'], device=device, dtype=dtype).reshape(-1, 2)
        mask = torch.as_tensor(label['angle_mask'], device=device, dtype=dtype).reshape(-1, 2)
        requested = torch.as_tensor(label['requested_angles'], device=device, dtype=dtype).reshape(-1, 2)
        # A supervised turn >0.25 degrees has its own cost. Other axes, key
        # releases and replay context keep their original loss and labels.
        for axis, (lo, hi, start) in enumerate(((13, 36, 0), (36, 51, 23))):
            index = classes[:, axis:axis+1]
            categorical = -probabilities[:, lo:hi].gather(1, index).log().squeeze(1)
            predicted = prediction['residual'][:, start:start+hi-lo].gather(1, index).squeeze(1)
            cost = categorical + (predicted-residuals[:, axis]).square()
            active = (requested[:, axis].abs() > .25).to(dtype)
            extra = (cost*active*mask[:, axis]).sum()/mask[:, axis].sum().clamp_min(1)
            base = base + (turn_positive_weight-1.)*extra
    weighted_edges=False
    if key_weights is not None:
        edges=np.asarray(key_weights,float)
        if edges.shape!=(4,7) or not np.isfinite(edges).all() or (edges<1).any() or (edges>8).any():
            raise ValueError('Invalid per-key expert edge weights')
        weighted_edges=bool((edges!=1).any())
    if fire_positive_weight == 1. and not weighted_edges:
        return base
    p = prediction['original'].clamp(1e-7, 1-1e-7)
    logits = torch.logit(p[:, KEY_COLUMNS[6]])[:, None] + prediction['key_offsets'][:, :, 6]
    keys = torch.as_tensor(label['keys'], device=p.device, dtype=p.dtype).reshape(-1, 4, 7)
    mask = torch.as_tensor(label['key_mask'], device=p.device, dtype=p.dtype).reshape(-1, 4, 7)
    positive = keys[:, :, 6] * mask[:, :, 6]
    cost = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction='none')
    result=base + (fire_positive_weight-1.) * (cost*positive).sum()/mask.sum().clamp_min(1)
    if weighted_edges:
        all_logits=torch.logit(p[:,list(KEY_COLUMNS)])[:,None,:]+prediction['key_offsets']
        all_cost=torch.nn.functional.binary_cross_entropy_with_logits(all_logits,keys,reduction='none')
        fire_factor=torch.ones_like(keys)
        fire_factor[:,:,6]=1.+(fire_positive_weight-1.)*keys[:,:,6]
        extra=torch.as_tensor(edges,device=p.device,dtype=p.dtype)[None]-1.
        result=result+(all_cost*fire_factor*extra*mask).sum()/mask.sum().clamp_min(1)
    return result


def sequence_chunk(model, item, state=None, *, device='cpu', fire_positive_weight=1.,
                   turn_positive_weight=1.):
    """Chronological TBPTT; context warms values but never carries a label gradient."""
    import torch
    cached = 'features' in item
    frames = (item['features'] if cached else
              torch.from_numpy(np.ascontiguousarray(item['frames'])).permute(0, 3, 1, 2).to(device))
    forward = model.forward_features if cached else model
    if len(frames) != len(item['labels']):
        raise ValueError('Observation/label length mismatch')
    if item['reset']:
        state = None
    total, count, weight_sum = None, 0, 0.
    weights = item.get('loss_weights', [1.]*len(item['labels']))
    key_weights=item.get('key_edge_weights',[None]*len(item['labels']))
    if len(key_weights)!=len(item['labels']):raise ValueError('Mismatched per-key weights')
    if len(weights) != len(item['labels']) or any(not math.isfinite(w) or not 1 <= w <= 8 for w in weights):
        raise ValueError('Invalid per-window supervised weights')
    for i, label in enumerate(item['labels']):
        if has_supervision(label):
            prediction, state = forward(frames[i:i+1], state)
            loss = training_loss(prediction, label, fire_positive_weight=fire_positive_weight,
                                 key_weights=key_weights[i],turn_positive_weight=turn_positive_weight)
            weighted = loss if weights[i] == 1. else loss*weights[i]
            total = weighted if total is None else total + weighted
            count += 1
            weight_sum += weights[i]
        else:
            with torch.no_grad():
                _, state = forward(frames[i:i+1], detach(state))
            state = detach(state)
    return (None if total is None else total/weight_sum), state, count


def trajectory_rounds(order, lengths, chunk_length, parallel_trajectories=1):
    """Interleave complete chronological clips, never arbitrary shuffled frames."""
    if (type(chunk_length) is not int or chunk_length < 1
            or type(parallel_trajectories) is not int or not 1 <= parallel_trajectories <= 4
            or len(set(order)) != len(order)
            or any(type(i) is not int or not 0 <= i < len(lengths) for i in order)
            or any(type(n) is not int or n < 1 for n in lengths)):
        raise ValueError('Invalid independent trajectory schedule')
    for offset in range(0, len(order), parallel_trajectories):
        group = order[offset:offset+parallel_trajectories]
        for start in range(0, max(lengths[i] for i in group), chunk_length):
            yield [(i, start) for i in group if start < lengths[i]]


def sequence_round(model, items, states, *, device='cpu', fire_positive_weight=1.,
                   turn_positive_weight=1.):
    """One optimizer round, separate h/c per trajectory, context never supervised.

    The caller detaches every returned state after its single optimizer step.
    A mixed round averages chunk losses by effective expert-window count;
    per-chunk event weighting remains unchanged. One item is exactly the old loss.
    """
    if not items or len({index for index, _ in items}) != len(items):
        raise ValueError('A round needs unique independent trajectories')
    following = dict(states); losses = []; count = 0
    for index, item in items:
        loss, state, experts = sequence_chunk(model, item, states.get(index), device=device,
            fire_positive_weight=fire_positive_weight, turn_positive_weight=turn_positive_weight)
        following[index] = state
        if loss is not None:
            losses.append((loss, experts)); count += experts
    if not losses:
        return None, following, 0
    total = losses[0][0] if len(losses) == 1 else sum(loss*n for loss, n in losses)/count
    return total, following, count


def offline_evaluate(model, data, *, device, chunk_length, deadline, feature_cache=None):
    """Validation actions only; these metrics are not game task success."""
    import torch
    from .plan_model import plan_loss
    from .source_plan import AXES, RADII, KEY_COLUMNS, LIMITS
    was_training = model.training; model.eval()
    result = dict(complete=False, expert_windows=0, loss_sum=0., angle_absolute_error_sum=[0., 0.],
                  angle_count=[0, 0], class_correct=[0, 0], fire_tp=0, fire_fp=0, fire_fn=0,
                  fire_tn=0, key_correct=0, key_count=0, closed_loop=False)
    try:
        with torch.no_grad():
            for index, clip in enumerate(data.clips['validation']):
                state = None
                for start in range(0, len(clip['rows']), chunk_length):
                    if time.monotonic() >= deadline:
                        return result
                    item = (feature_cache or data).chunk('validation', index, start, chunk_length)
                    frames = (item['features'] if feature_cache is not None else
                              torch.from_numpy(np.ascontiguousarray(item['frames'])).permute(0, 3, 1, 2).to(device))
                    forward = model.forward_features if feature_cache is not None else model
                    for i, label in enumerate(item['labels']):
                        if time.monotonic() >= deadline:
                            return result
                        prediction, state = forward(frames[i:i+1], state)
                        if not has_supervision(label):
                            continue
                        result['expert_windows'] += 1
                        result['loss_sum'] += float(plan_loss(prediction, label))
                        p = prediction['original'][0].cpu().numpy()
                        r = prediction['residual'][0].cpu().numpy()
                        for axis, (lo, hi, offset) in enumerate(((13, 36, 0), (36, 51, 23))):
                            if label['angle_mask'][axis]:
                                chosen = int(p[lo:hi].argmax())
                                value = float(np.clip(AXES[axis][chosen]+r[offset+chosen]*RADII[axis][chosen],
                                                      -LIMITS[axis], LIMITS[axis]))
                                result['angle_absolute_error_sum'][axis] += abs(value-label['requested_angles'][axis])
                                result['angle_count'][axis] += 1
                                result['class_correct'][axis] += int(chosen == label['classes'][axis])
                        q = np.clip(p[list(KEY_COLUMNS)], 1e-7, 1-1e-7)
                        logits = np.log(q/(1-q))[None, :] + prediction['key_offsets'][0].cpu().numpy()
                        chose = logits > 0  # Offline threshold diagnostic, not the stochastic runtime.
                        labels = np.asarray(label['keys'], bool); mask = np.asarray(label['key_mask'], bool)
                        result['key_correct'] += int(((chose == labels) & mask).sum())
                        result['key_count'] += int(mask.sum())
                        y, c, m = labels[:, 6], chose[:, 6], mask[:, 6]
                        for name, values in (('fire_tp', y & c), ('fire_fp', ~y & c),
                                             ('fire_fn', y & ~c), ('fire_tn', ~y & ~c)):
                            result[name] += int((values & m).sum())
        result['complete'] = True
        result['loss'] = result['loss_sum']/max(1, result['expert_windows'])
        result['angle_mae_degrees'] = [s/max(1, n) for s, n in zip(result['angle_absolute_error_sum'], result['angle_count'])]
        return result
    finally:
        model.train(was_training)


def _source_identity():
    project = Path(__file__).resolve().parents[3]
    files = list((project/'src'/'valorant_lab').rglob('*.py'))
    files += list((project/'engine'/'overlay').glob('*.cs'))
    files += [project/'scripts'/'train_source_plan.py']
    return {p.relative_to(project).as_posix(): sha256(p) for p in sorted(files) if p.is_file()}


def train(dataset, reference, output, config: PlanTrainConfig, *, device='cuda',
          initial_checkpoint=None, initial_checkpoint_sha256=None):
    """A fresh bounded candidate. Existing output/checkpoints are never overwritten.

    The outer experiment runner must impose its hard process timeout. This
    cooperative deadline prevents starting updates after the budget and reserves
    a small final checkpoint window; an external hard stop retains prior ones.
    """
    from .plan_initialization import checkpoint_request
    config.validate(); output = Path(output).resolve(); reference = Path(reference).resolve()
    parent = checkpoint_request(initial_checkpoint, initial_checkpoint_sha256)
    if output.exists():
        raise FileExistsError('Use a new candidate directory; preserve all prior model files')
    if output == reference or output.is_relative_to(reference):
        raise ValueError('Candidate output cannot be inside the immutable source reference')
    if parent is not None and output.is_relative_to(parent.parent):
        raise ValueError('Candidate output cannot be inside the immutable parent directory')
    output.mkdir(parents=True, exist_ok=False)
    lock = output/'RUNNING.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _train(dataset, reference, output, config, device=device,
                      initial_checkpoint=parent, initial_checkpoint_sha256=initial_checkpoint_sha256)
    except BaseException as error:
        if not (output/'first-error.json').exists():
            record = dict(status='failed', phase='admission_or_initialization', updates=0,
                          error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            write_json(output/'first-error.json', record); write_json(output/'status.json', record)
        raise
    finally:
        lock.unlink(missing_ok=True)


def _train(dataset, reference, output, config, *, device,
           initial_checkpoint=None, initial_checkpoint_sha256=None):
    import torch
    from .plan_model import CHECKPOINT_SCHEMA, load_plan
    from ..resources import preflight

    began = time.monotonic(); deadline = began+config.max_seconds
    data = PlanDataset(dataset, observation_projection=config.observation_projection)
    if time.monotonic() >= deadline:
        raise TimeoutError('Dataset admission consumed this candidate budget; no update started')
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True)
    if initial_checkpoint is None:
        model, receipt = load_plan(reference, device=device, observation_projection=config.observation_projection)
        initialization = dict(kind='full_source_zero_auxiliary', optimizer_resumed=False, recurrent_state_resumed=False)
    else:
        from .plan_initialization import load_verified_plan
        model, receipt, initialization = load_verified_plan(reference, initial_checkpoint,
            initial_checkpoint_sha256, device=device, observation_projection=config.observation_projection)
    model.train()
    feature_cache = None
    if config.feature_cache_mib:
        from .plan_feature_cache import FrozenPlanFeatures
        feature_cache = FrozenPlanFeatures(model, data, device=device, max_bytes=config.feature_cache_mib*1024**2)
    parameters = sum(p.numel()*p.element_size() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer_bytes = 2*sum(p.numel()*p.element_size() for p in trainable)+16*len(trainable)
    maximum_checkpoints = 2 + math.ceil(config.max_updates/config.checkpoint_interval)
    # Every retained snapshot includes Adam moments; also reserve one partial
    # serialization plus conservative metadata/zip overhead.
    disk_estimate = (parameters+optimizer_bytes)*(maximum_checkpoints+1)+64*1024**2
    storage = preflight(output, disk_estimate, temporary=False)
    updates = frames = 0; saved = {}; validations = []; checkpoints = []
    prepared = [initial_idle_labels(clip['labels'], enabled=config.initial_idle_context)
                for clip in data.clips['train']]
    handoffs = [handoff_idle_labels(clip['rows'], labels, enabled=config.handoff_idle_context)
                for clip, (labels, _) in zip(data.clips['train'], prepared)]
    effective_labels = [labels for labels, _ in handoffs]
    weights = [event_weights(labels, config.event_weight) for labels in effective_labels]
    edges = [key_edge_weights(labels, config.key_edge_weight) for labels in effective_labels]
    reason = 'not_started'; optimizer = None
    frozen = dict(schema=RUN_SCHEMA, protocol=SCHEMA, label_version=LABEL_VERSION,
                  config=asdict(config), data=data.identity, source=_source_identity(),
                  source_artifacts=receipt['artifacts'], reference_receipt_sha256=sha256(reference/'receipt.json'),
                  model=('full_source_52_plus_zero_residual_and_timing' if initial_checkpoint is None
                         else 'full_source_52_plus_parent_residual_and_timing'),
                  initialization=initialization, visual_frozen=True,
                  input='current_and_past_actual_rgb_only', target='next_window_native_expert_actions',
                  observation_projection=config.observation_projection,
                  context='chronological_no_grad_warmup_preserved_across_handoff', device=str(device),
                  started_unix=time.time(), hard_budget_seconds=config.max_seconds,
                  storage_preflight=storage,
                  resume_supported=False, automatic_promotion=False)
    frozen['supervision_weighting'] = dict(schema='native-event-weight-v1', event_weight=config.event_weight,
        transition_windows=2, turn_threshold_degrees=.25, normalized_within_chunk=True,
        clips=[dict(clip_id=c['meta']['clip_id'], weights_sha256=digest(w),
                    boosted_expert_windows=sum(v>1 for v in w)) for c,w in zip(data.clips['train'],weights)])
    frozen['supervision_context'] = dict(schema='initial-idle-context-v1', enabled=config.initial_idle_context,
        original_labels_preserved=True, all_observations_warm_memory=True, validation_unchanged=True,
        clips=[dict(clip_id=clip['meta']['clip_id'], initial_context_windows=end,
                    effective_expert_windows=sum(has_supervision(label) for label in labels),
                    supervision_mask_sha256=digest([has_supervision(label) for label in labels]))
               for clip, (labels, end) in zip(data.clips['train'], prepared)])
    frozen['key_edge_supervision']=dict(schema='native-key-edge-cost-v1',weight=config.key_edge_weight,
        target='known_press_and_release_tick_only',validation_unchanged=True,original_labels_preserved=True,
        clips=[dict(clip_id=c['meta']['clip_id'],weights_sha256=digest(w),
                    boosted_key_ticks=int((np.asarray(w)>1).sum())) for c,w in zip(data.clips['train'],edges)])
    frozen['handoff_supervision_context']=dict(schema='handoff-initial-idle-context-v1',
        enabled=config.handoff_idle_context,original_labels_preserved=True,
        all_observations_warm_memory=True,validation_unchanged=True,
        clips=[dict(clip_id=clip['meta']['clip_id'],excluded_idle_windows=count,
                    excluded_observations=[i for i,(before,after) in enumerate(zip(original,labels))
                                           if has_supervision(before) and not has_supervision(after)],
                    effective_expert_windows=sum(has_supervision(label) for label in labels),
                    supervision_mask_sha256=digest([has_supervision(label) for label in labels]))
               for clip,(original,_),(labels,count) in zip(data.clips['train'],prepared,handoffs)])
    frozen['turn_supervision']=dict(schema='native-turn-cost-v1',weight=config.turn_positive_weight,
        threshold_degrees=.25,target='supervised_axis_categorical_plus_residual',
        validation_unchanged=True,original_labels_preserved=True,context_excluded=True)
    frozen['trajectory_schedule']=dict(schema='independent-trajectory-rounds-v1',
        parallel_trajectories=config.parallel_trajectories, separate_state_per_clip=True,
        full_chronological_history=True, context_expert_count=0,
        round_reduction='expert_window_weighted_chunk_means',
        single_trajectory_uses_original_loss=True)
    frozen['identity_sha256'] = digest(frozen)

    def save_checkpoint():
        if updates in saved:
            return saved[updates]
        name = f'checkpoint-{updates:06d}.pt'; target = output/name
        if target.exists():
            raise FileExistsError('Checkpoint names cannot be reused')
        payload = dict(schema=CHECKPOINT_SCHEMA, protocol=SCHEMA, label_version=LABEL_VERSION,
                       observation_projection=config.observation_projection,
                       source_artifacts=receipt['artifacts'], frozen_identity=frozen['identity_sha256'],
                       model=model.state_dict(), updates=updates, expert_windows=frames,
                       config=asdict(config), optimizer=optimizer.state_dict() if optimizer else None,
                       state_boundary='weights_only_candidate_not_a_midtrajectory_resume',
                       selection_basis='fixed_update_snapshot_not_automatically_promoted')
        partial = target.with_suffix('.pt.partial')
        torch.save(payload, partial); partial.replace(target)
        saved[updates] = dict(path=name, sha256=sha256(target), updates=updates)
        checkpoints.append(saved[updates]); write_json(output/'last.json', saved[updates])
        return saved[updates]

    try:
        write_json(output/'frozen.json', frozen)
        optimizer = torch.optim.Adam([
            {'params': list(model.source.memory.parameters()), 'lr': config.memory_lr},
            {'params': list(model.source.heads.parameters()), 'lr': config.head_lr},
            {'params': list(model.residual.parameters())+list(model.timing.parameters()), 'lr': config.auxiliary_lr}],
            weight_decay=0.)
        save_checkpoint()  # Exact selected initialization; a fresh optimizer, no carried actor state.
        rng = random.Random(config.seed)
        reserve = min(20., config.max_seconds*.1)
        compute_deadline = deadline-reserve
        reason = 'epochs_limit'
        stop = False
        for epoch in range(config.max_epochs):
            order = list(range(len(data.clips['train']))); rng.shuffle(order)
            states = {}
            lengths = [len(clip['rows']) for clip in data.clips['train']]
            for positions in trajectory_rounds(order, lengths, config.chunk_length, config.parallel_trajectories):
                if updates >= config.max_updates:
                    reason = 'updates_limit'; stop = True; break
                if time.monotonic() >= compute_deadline:
                    reason = 'time_limit'; stop = True; break
                items = []
                for clip_index, start in positions:
                    item = (feature_cache or data).chunk('train', clip_index, start, config.chunk_length)
                    item['labels'] = effective_labels[clip_index][start:start+len(item['labels'])]
                    item['loss_weights'] = weights[clip_index][start:start+len(item['labels'])]
                    item['key_edge_weights'] = edges[clip_index][start:start+len(item['labels'])]
                    items.append((clip_index, item))
                optimizer.zero_grad(set_to_none=True)
                loss, states, expert_count = sequence_round(model, items, states, device=device,
                    fire_positive_weight=config.fire_positive_weight,
                    turn_positive_weight=config.turn_positive_weight)
                if loss is None:
                    continue
                if time.monotonic() >= compute_deadline:
                    states = {i: detach(state) for i, state in states.items()}
                    reason = 'time_limit'; stop = True; break
                if not torch.isfinite(loss):
                    raise FloatingPointError('First nonfinite training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.grad_clip,
                                                     error_if_nonfinite=True)
                optimizer.step(); states = {i: detach(state) for i, state in states.items()}
                updates += 1; frames += expert_count
                metrics = dict(status='running', updates=updates, expert_windows=frames, epoch=epoch,
                               clip_id=data.clips['train'][positions[-1][0]]['meta']['clip_id'],
                               observation_start=positions[-1][1],
                               trajectory_round=[dict(clip_id=data.clips['train'][i]['meta']['clip_id'], observation_start=start)
                                                 for i, start in positions],
                               loss=float(loss.detach()), gradient_norm=float(norm),
                               elapsed_seconds=time.monotonic()-began, frozen_identity=frozen['identity_sha256'],
                               feature_cache=feature_cache.stats() if feature_cache else None)
                write_json(output/'status.json', metrics)
                if updates % config.checkpoint_interval == 0:
                    save_checkpoint()
                if data.clips['validation'] and updates % config.validation_interval == 0:
                    evaluation = offline_evaluate(model, data, device=device, chunk_length=config.chunk_length,
                                                  deadline=compute_deadline, feature_cache=feature_cache)
                    validations.append(dict(updates=updates, **evaluation))
                    write_json(output/'validation.json', validations)
            if stop:
                break
        if initial_checkpoint is not None:
            if (sha256(initial_checkpoint)!=initial_checkpoint_sha256
                    or sha256(initial_checkpoint.parent/'frozen.json')!=initialization['frozen_sha256']):
                raise ValueError('Immutable parent changed during bounded adaptation')
        last = save_checkpoint()
        complete_validation = [v for v in validations if v['complete']]
        result = dict(status='completed', stop_reason=reason, updates=updates, expert_windows=frames,
                      elapsed_seconds=time.monotonic()-began, frozen_identity=frozen['identity_sha256'],
                      checkpoints=checkpoints, last=last, validation=validations,
                      selection=dict(selected=None, basis='fixed snapshots retained; require same-condition game evaluation',
                                     complete_validation_reports=len(complete_validation)),
                      closed_loop_evaluated=False, learned_gameplay=False,
                      feature_cache=feature_cache.stats() if feature_cache else None)
        write_json(output/'result.json', result); write_json(output/'status.json', result)
        return result
    except BaseException as error:
        record = dict(status='failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), updates=updates, expert_windows=frames,
                      elapsed_seconds=time.monotonic()-began, frozen_identity=frozen['identity_sha256'],
                      checkpoints=checkpoints)
        if not (output/'first-error.json').exists():
            write_json(output/'first-error.json', record)
        write_json(output/'status.json', record)
        raise
