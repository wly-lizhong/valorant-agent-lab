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
from .source_runtime import projection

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

    def validate(self):
        for name, low, high in (
                ('seed', 0, 2**32-1), ('chunk_length', 1, 32),
                ('max_updates', 1, 128), ('max_epochs', 1, 128),
                ('checkpoint_interval', 1, 128), ('validation_interval', 1, 128)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'Invalid bounded {name}')
        if not math.isfinite(self.max_seconds) or not 1 <= self.max_seconds <= 1200:
            raise ValueError('This adaptation batch is limited to 1200 seconds')
        for name in ('head_lr', 'memory_lr', 'auxiliary_lr', 'grad_clip'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid finite {name}')


def targets_for_rows(rows):
    """The observation at i never consumes the image or state from i+1."""
    return [derive_plan(rows[i+1]) if i+1 < len(rows) and supervised_pair(row, rows[i+1])
            else None for i, row in enumerate(rows)]


def has_supervision(label):
    return bool(label is not None and (any(label['angle_mask']) or np.any(label['key_mask'])))


class PlanDataset:
    def __init__(self, manifest_path):
        from ..plan_capture import load_plan_clip
        path = Path(manifest_path).resolve()
        spec = json.loads(path.read_text(encoding='utf-8-sig'))
        if set(spec) != {'schema', 'train', 'validation'} or spec['schema'] != DATASET_SCHEMA:
            raise ValueError('Explicit train/validation plan dataset required; dev/test are not admitted')
        if not isinstance(spec['train'], list) or not spec['train'] or not isinstance(spec['validation'], list):
            raise ValueError('At least one formal train clip is required')
        self.clips = {'train': [], 'validation': []}
        seen_ids, seen_facts, seen_scenes = set(), set(), set()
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
                if identity in seen_ids or facts in seen_facts or scene in seen_scenes:
                    raise ValueError('Duplicate clip, native facts, or scenario/seed across this dataset')
                seen_ids.add(identity); seen_facts.add(facts); seen_scenes.add(scene)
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
            rgb, _ = projection(frame_at(clip['directory'], i, shape),
                                horizontal_fov=meta['horizontal_fov'])
            frames.append(rgb); labels.append(clip['labels'][i]); roles.append(clip['rows'][i]['role'])
        if not frames:
            raise ValueError('Empty temporal chunk')
        return dict(frames=np.stack(frames), labels=labels, roles=roles, reset=start == 0)


def detach(state):
    return None if state is None else tuple(value.detach() for value in state)


def sequence_chunk(model, item, state=None, *, device='cpu'):
    """Chronological TBPTT; context warms values but never carries a label gradient."""
    import torch
    from .plan_model import plan_loss
    frames = torch.from_numpy(np.ascontiguousarray(item['frames'])).permute(0, 3, 1, 2).to(device)
    if item['reset']:
        state = None
    total, count = None, 0
    for i, label in enumerate(item['labels']):
        if has_supervision(label):
            prediction, state = model(frames[i:i+1], state)
            loss = plan_loss(prediction, label)
            total = loss if total is None else total + loss
            count += 1
        else:
            with torch.no_grad():
                _, state = model(frames[i:i+1], detach(state))
            state = detach(state)
    return (None if total is None else total/count), state, count


def offline_evaluate(model, data, *, device, chunk_length, deadline):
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
                    item = data.chunk('validation', index, start, chunk_length)
                    frames = torch.from_numpy(np.ascontiguousarray(item['frames'])).permute(0, 3, 1, 2).to(device)
                    for i, label in enumerate(item['labels']):
                        if time.monotonic() >= deadline:
                            return result
                        prediction, state = model(frames[i:i+1], state)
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


def train(dataset, reference, output, config: PlanTrainConfig, *, device='cuda'):
    """A fresh bounded candidate. Existing output/checkpoints are never overwritten.

    The outer experiment runner must impose its hard process timeout. This
    cooperative deadline prevents starting updates after the budget and reserves
    a small final checkpoint window; an external hard stop retains prior ones.
    """
    config.validate(); output = Path(output).resolve(); reference = Path(reference).resolve()
    if output.exists():
        raise FileExistsError('Use a new candidate directory; preserve all prior model files')
    if output == reference or output.is_relative_to(reference):
        raise ValueError('Candidate output cannot be inside the immutable source reference')
    output.mkdir(parents=True, exist_ok=False)
    lock = output/'RUNNING.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _train(dataset, reference, output, config, device=device)
    except BaseException as error:
        if not (output/'first-error.json').exists():
            record = dict(status='failed', phase='admission_or_initialization', updates=0,
                          error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            write_json(output/'first-error.json', record); write_json(output/'status.json', record)
        raise
    finally:
        lock.unlink(missing_ok=True)


def _train(dataset, reference, output, config, *, device):
    import torch
    from .plan_model import CHECKPOINT_SCHEMA, load_plan
    from ..resources import preflight

    began = time.monotonic(); deadline = began+config.max_seconds
    data = PlanDataset(dataset)
    if time.monotonic() >= deadline:
        raise TimeoutError('Dataset admission consumed this candidate budget; no update started')
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True)
    model, receipt = load_plan(reference, device=device)
    model.train()
    parameters = sum(p.numel()*p.element_size() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer_bytes = 2*sum(p.numel()*p.element_size() for p in trainable)+16*len(trainable)
    maximum_checkpoints = 2 + math.ceil(config.max_updates/config.checkpoint_interval)
    # Every retained snapshot includes Adam moments; also reserve one partial
    # serialization plus conservative metadata/zip overhead.
    disk_estimate = (parameters+optimizer_bytes)*(maximum_checkpoints+1)+64*1024**2
    storage = preflight(output, disk_estimate, temporary=False)
    updates = frames = 0; saved = {}; validations = []; checkpoints = []
    reason = 'not_started'; optimizer = None
    frozen = dict(schema=RUN_SCHEMA, protocol=SCHEMA, label_version=LABEL_VERSION,
                  config=asdict(config), data=data.identity, source=_source_identity(),
                  source_artifacts=receipt['artifacts'], reference_receipt_sha256=sha256(reference/'receipt.json'),
                  model='full_source_52_plus_zero_residual_and_timing', visual_frozen=True,
                  input='current_and_past_actual_rgb_only', target='next_window_native_expert_actions',
                  context='chronological_no_grad_warmup_preserved_across_handoff', device=str(device),
                  started_unix=time.time(), hard_budget_seconds=config.max_seconds,
                  storage_preflight=storage,
                  resume_supported=False, automatic_promotion=False)
    frozen['identity_sha256'] = digest(frozen)

    def save_checkpoint():
        if updates in saved:
            return saved[updates]
        name = f'checkpoint-{updates:06d}.pt'; target = output/name
        if target.exists():
            raise FileExistsError('Checkpoint names cannot be reused')
        payload = dict(schema=CHECKPOINT_SCHEMA, protocol=SCHEMA, label_version=LABEL_VERSION,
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
        save_checkpoint()  # Original source plus zero heads is the fixed candidate baseline.
        rng = random.Random(config.seed)
        reserve = min(20., config.max_seconds*.1)
        compute_deadline = deadline-reserve
        reason = 'epochs_limit'
        stop = False
        for epoch in range(config.max_epochs):
            order = list(range(len(data.clips['train']))); rng.shuffle(order)
            for clip_index in order:
                clip = data.clips['train'][clip_index]; state = None
                for start in range(0, len(clip['rows']), config.chunk_length):
                    if updates >= config.max_updates:
                        reason = 'updates_limit'; stop = True; break
                    if time.monotonic() >= compute_deadline:
                        reason = 'time_limit'; stop = True; break
                    item = data.chunk('train', clip_index, start, config.chunk_length)
                    optimizer.zero_grad(set_to_none=True)
                    loss, state, expert_count = sequence_chunk(model, item, state, device=device)
                    if loss is None:
                        continue
                    if time.monotonic() >= compute_deadline:
                        state = detach(state); reason = 'time_limit'; stop = True; break
                    if not torch.isfinite(loss):
                        raise FloatingPointError('First nonfinite training loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.grad_clip,
                                                         error_if_nonfinite=True)
                    optimizer.step(); state = detach(state); updates += 1; frames += expert_count
                    metrics = dict(status='running', updates=updates, expert_windows=frames, epoch=epoch,
                                   clip_id=clip['meta']['clip_id'], observation_start=start,
                                   loss=float(loss.detach()), gradient_norm=float(norm),
                                   elapsed_seconds=time.monotonic()-began, frozen_identity=frozen['identity_sha256'])
                    write_json(output/'status.json', metrics)
                    if updates % config.checkpoint_interval == 0:
                        save_checkpoint()
                    if data.clips['validation'] and updates % config.validation_interval == 0:
                        evaluation = offline_evaluate(model, data, device=device, chunk_length=config.chunk_length,
                                                      deadline=compute_deadline)
                        validations.append(dict(updates=updates, **evaluation))
                        write_json(output/'validation.json', validations)
                if stop:
                    break
            if stop:
                break
        last = save_checkpoint()
        complete_validation = [v for v in validations if v['complete']]
        result = dict(status='completed', stop_reason=reason, updates=updates, expert_windows=frames,
                      elapsed_seconds=time.monotonic()-began, frozen_identity=frozen['identity_sha256'],
                      checkpoints=checkpoints, last=last, validation=validations,
                      selection=dict(selected=None, basis='fixed snapshots retained; require same-condition game evaluation',
                                     complete_validation_reports=len(complete_validation)),
                      closed_loop_evaluated=False, learned_gameplay=False)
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
