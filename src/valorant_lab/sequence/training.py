"""Independent finite BC. Chronological TBPTT, no PPO/SB3 or legacy optimizer."""
from __future__ import annotations
import dataclasses
import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from ..dataset import sha256, write_json
from ..scenario import digest
from .data import SequenceDataset
from .cache import FeatureCache
from .initialization import initialized_policy
from .policy import ACTION_SIZES, expert_loss
from .contract import ACTION_NAMES, FIRE, NOOP


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    initialization: str = "imagenet"
    seed: int = 12042
    chunk_length: int = 64
    max_updates: int = 64
    max_epochs: int = 32
    max_expert_frames: int = 4096
    max_seconds: int = 1800
    head_lr: float = 3e-4
    memory_lr: float = 3e-5
    visual_lr: float = 1e-6
    freeze_visual: bool = True
    related: bool = True
    grad_clip: float = 1.
    checkpoint_interval: int = 16
    validation_interval: int = 16
    deterministic: bool = True
    objective: str = "plain"
    max_class_ratio: float = 12.
    transition_weight: float = 4.
    batch_size: int = 1
    lr_decay_start: int | None = None
    lr_final_multiplier: float = 1.
    checkpoint_visual: bool = False
    initial_idle_jitter: int = 0
    previous_action_dropout: float = 0.
    trajectory_repeats: dict[str, int] | None = None
    takeover_idle_mask_frames: int = 0
    min_expert_frames_per_update: int = 0

    def validate(self):
        if (type(self.min_expert_frames_per_update) is not int
                or not 0 <= self.min_expert_frames_per_update <= 2048):
            raise ValueError("Expert accumulation threshold must be bounded to 0..2048")
        from .sampling import validate_repeats
        validate_repeats(self.trajectory_repeats)
        if type(self.takeover_idle_mask_frames) is not int or not 0 <= self.takeover_idle_mask_frames <= 20:
            raise ValueError("Takeover reaction mask must be bounded to 0..20 frames")
        if self.takeover_idle_mask_frames and self.initial_idle_jitter:
            raise ValueError("Takeover loss masking must retain complete observation history")
        if self.trajectory_repeats is not None and self.initial_idle_jitter:
            raise ValueError("Whole-trajectory repetition must preserve all initial context")
        if (isinstance(self.previous_action_dropout, bool) or not isinstance(self.previous_action_dropout, (int, float))
                or not math.isfinite(self.previous_action_dropout) or not 0 <= self.previous_action_dropout <= 1):
            raise ValueError("Previous-action context dropout must be a finite probability")
        if type(self.initial_idle_jitter) is not int or not 0 <= self.initial_idle_jitter <= 20:
            raise ValueError("Initial expert idle crop must be bounded to0..20frames")
        if type(self.checkpoint_visual) is not bool or (self.checkpoint_visual and self.freeze_visual):
            raise ValueError("Visual checkpointing requires explicitly trainable vision")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 16:
            raise ValueError("Batch size must be a bounded number of independent streams")
        if (not math.isfinite(self.lr_final_multiplier) or not 0 < self.lr_final_multiplier <= 1
                or (self.lr_decay_start is None and self.lr_final_multiplier != 1)
                or (self.lr_decay_start is not None and
                    (type(self.lr_decay_start) is not int or not 0 <= self.lr_decay_start < self.max_updates))):
            raise ValueError("Learning-rate decay must have a frozen finite update boundary")
        if (self.initialization not in ("imagenet", "csgo") or not 1 <= self.chunk_length <= 128
                or not 1 <= self.max_updates <= 100000 or not 1 <= self.max_epochs <= 1000
                or not 1 <= self.max_expert_frames <= 100000000 or not 1 <= self.max_seconds <= 86400
                or min(self.head_lr, self.memory_lr, self.visual_lr, self.grad_clip) <= 0
                or not all(math.isfinite(x) for x in (self.head_lr,self.memory_lr,self.visual_lr,self.grad_clip))
                or min(self.checkpoint_interval, self.validation_interval) < 1):
            raise ValueError("Invalid or unbounded sequential training configuration")
        if self.objective not in ("plain","balanced_events") or not 1<=self.max_class_ratio<=16 or not 1<=self.transition_weight<=8:
            raise ValueError("Invalid objective or unbounded reweighting")


def detach(state):
    return None if state is None else tuple(x.detach() for x in state)


def learning_rate_multiplier(config, completed_updates):
    """Linear decay for the upcoming real update; independent of wall time/resume."""
    if config.lr_decay_start is None:
        return 1.
    fraction = min(1., max(0., (completed_updates + 1 - config.lr_decay_start) /
                                   (config.max_updates - config.lr_decay_start)))
    return 1. - (1. - config.lr_final_multiplier) * fraction


def tensor_chunk(item, cache, device):
    frames = cache.chunk(item) if cache else item["frames"].transpose(0, 3, 1, 2)
    result = {key: torch.as_tensor(item[key].copy(), device=device)[None]
              for key in ("actions", "previous_actions", "valid", "expert", "reset")}
    result["frames"] = torch.as_tensor(np.ascontiguousarray(frames), device=device)[None]
    return result


def sequence_chunk(model, data, state=None, *, encoded=False, supervision=True, objective=None, _same_boundary=False):
    """Only a contiguous expert suffix builds a backward graph.

    Prefix still consumes real local images and previous EXECUTED actions. Its
    inferred memory is detached at the human boundary. Padding holds the state.
    """
    if data["frames"].shape[0] > 1 and not _same_boundary:
        from .batching import batched_sequence_chunk
        return batched_sequence_chunk(model, data, state, encoded=encoded, supervision=supervision, objective=objective)
    active = data["expert"].bool() & data["valid"].bool()
    indices = torch.nonzero(active[0]).flatten()
    warm = int(indices[0]) if len(indices) else data["frames"].shape[1]
    if warm:
        with torch.no_grad():
            output = model(data["frames"][:, :warm], data["previous_actions"][:, :warm], state=state,
                           valid=data["valid"][:, :warm], reset=data["reset"][:, :warm], encoded=encoded)
            state = detach(output.state)
    if not len(indices): return None, state, 0
    output = model(data["frames"][:, warm:], data["previous_actions"][:, warm:], state=state,
                   valid=data["valid"][:, warm:], reset=data["reset"][:, warm:], encoded=encoded,
                   labels=data["actions"][:, warm:] if supervision else None)
    loss = (expert_loss(output, data["actions"][:, warm:], data["expert"][:, warm:], data["valid"][:, warm:])
            if objective is None else objective(output,data["actions"][:,warm:],data["expert"][:,warm:],
                                               data["valid"][:,warm:],data["previous_actions"][:,warm:]))
    return loss, output.state, int(active.sum())


@torch.no_grad()
def offline_evaluate(model, dataset, *, length=64, device="cpu", cache=None):
    was_training = model.training; model.eval()
    loss_sum = frames = context = 0
    correct = np.zeros(8, np.int64)
    transitions = np.zeros(8, np.int64); transition_correct = np.zeros(8, np.int64)
    starts=np.zeros(8,np.int64); starts_correct=np.zeros(8,np.int64)
    stops=np.zeros(8,np.int64); stops_correct=np.zeros(8,np.int64)
    active=np.zeros(8,np.int64); active_correct=np.zeros(8,np.int64)
    fire_tp=fire_fp=fire_fn=fire_tn=fire_starts=fire_starts_correct=0
    predictions = [np.zeros(n, np.int64) for n in ACTION_SIZES]
    labels = [np.zeros(n, np.int64) for n in ACTION_SIZES]
    for index, episode in enumerate(dataset.episodes):
        state = None
        for start in range(0, episode["steps"], length):
            item = dataset.chunk(index, start, length); data = tensor_chunk(item, cache, device)
            output = model(data["frames"], data["previous_actions"], state=state,
                           valid=data["valid"], reset=data["reset"], encoded=cache is not None)
            state = output.state
            mask = data["expert"] & data["valid"]; count = int(mask.sum())
            context += int((data["valid"] & ~data["expert"]).sum())
            if not count: continue
            loss_sum += float(expert_loss(output, data["actions"], data["expert"], data["valid"]))*count
            predicted = output.actions[mask].cpu().numpy(); target = data["actions"][mask].cpu().numpy()
            previous=data["previous_actions"][mask].cpu().numpy()
            changed = target != previous
            beginning=(previous==np.array(NOOP)) & (target!=np.array(NOOP))
            stopping=(previous!=np.array(NOOP)) & (target==np.array(NOOP))
            nonneutral=target!=np.array(NOOP)
            starts+=beginning.sum(0); starts_correct+=((predicted==target)&beginning).sum(0)
            stops+=stopping.sum(0); stops_correct+=((predicted==target)&stopping).sum(0)
            active+=nonneutral.sum(0); active_correct+=((predicted==target)&nonneutral).sum(0)
            yes=target[:,FIRE]==1; chose=predicted[:,FIRE]==1
            fire_tp+=int((yes & chose).sum()); fire_fp+=int((~yes & chose).sum())
            fire_fn+=int((yes & ~chose).sum()); fire_tn+=int((~yes & ~chose).sum())
            onsets=yes & changed[:,FIRE]
            fire_starts+=int(onsets.sum()); fire_starts_correct+=int((onsets & chose).sum())
            transitions += changed.sum(0); transition_correct += ((predicted == target) & changed).sum(0)
            correct += (predicted == target).sum(0); frames += count
            for i, n in enumerate(ACTION_SIZES):
                predictions[i] += np.bincount(predicted[:, i], minlength=n)
                labels[i] += np.bincount(target[:, i], minlength=n)
    model.train(was_training)
    return {"expert_frames": frames, "context_frames": context, "loss": loss_sum/max(frames, 1),
            "action_names": list(ACTION_NAMES), "previous_actions": "recorded_actual_execution",
            "head_accuracy": (correct/max(frames, 1)).tolist(), "action_histogram": [x.tolist() for x in predictions],
            "transition_counts": transitions.tolist(), "transition_accuracy": (transition_correct/np.maximum(1,transitions)).tolist(),
            "events": {"neutral":list(NOOP),"start_counts":starts.tolist(),"start_correct":starts_correct.tolist(),
                       "stop_counts":stops.tolist(),"stop_correct":stops_correct.tolist(),
                       "active_counts":active.tolist(),"active_exact_correct":active_correct.tolist(),
                       "definition":"per-head actual neutral/nonneutral transitions; exact action class, expert valid frames only"},
            "label_histogram": [x.tolist() for x in labels], "teacher_forced_current_heads": False,
            "fire": {"true_positive":fire_tp,"false_positive":fire_fp,"false_negative":fire_fn,"true_negative":fire_tn,
                     "recall":fire_tp/(fire_tp+fire_fn) if fire_tp+fire_fn else None,
                     "precision":fire_tp/(fire_tp+fire_fp) if fire_tp+fire_fp else None,
                     "expert_onsets":fire_starts,"correct_onsets":fire_starts_correct},
            "closed_loop": False}


def _rng():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]; np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    # map_location=cuda also relocates the byte RNG tensors from a checkpoint;
    # RNG restoration APIs still require CPU ByteTensors.
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]: torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def initialize_parent(checkpoint, expected_sha256, config):
    """Load exact retained weights only; do not inherit optimizer, RNG or h/c."""
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_sha256)
            or sha256(Path(checkpoint)) != expected_sha256):
        raise ValueError("Parent checkpoint identity mismatch")
    model, parent = load_policy(checkpoint, "cpu")
    if parent["config"]["initialization"] != config.initialization:
        raise ValueError("Parent preprocessing must remain unchanged")
    if parent["config"].get("related", True) != config.related:
        raise ValueError("Parent action architecture must remain unchanged")
    model.set_visual_trainable(not config.freeze_visual)
    return model, {"kind": "sequence_checkpoint", "sha256": expected_sha256,
                   "parent_frozen_identity": parent["frozen_identity"],
                   "parent_updates": parent["progress"]["updates"],
                   "optimizer": "fresh", "recurrent_state": "fresh",
                   "preprocessing": config.initialization}


def train(dataset, reference, output, config: TrainConfig, *, device="cpu", features=None,
          validation_features=None, resume=None, stop_after_updates=None,
          parent_checkpoint=None, parent_sha256=None, objective_dataset=None, objective_sha256=None,
          retention_options=None):
    """Resume the SAME frozen budget. stop_after_updates simulates a graceful pause.

    checkpoints are internal state_dict artifacts, loaded weights_only=True.
    A deadline stored before the first update is never extended by resume.
    """
    config.validate(); output = Path(output)
    if (parent_checkpoint is None) != (parent_sha256 is None):
        raise ValueError("Parent checkpoint and SHA must be provided together")
    if (objective_dataset is None) != (objective_sha256 is None):
        raise ValueError("Objective dataset and SHA must be provided together")
    if parent_checkpoint is not None and Path(parent_checkpoint).resolve().is_relative_to(output.resolve()):
        raise ValueError("Parent model must remain outside the new output directory")
    if output.exists() and resume is None: raise FileExistsError("Never overwrite an existing run")
    output.mkdir(parents=True, exist_ok=True)
    lock = output/"RUNNING.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return _train_locked(dataset, reference, output, config, device=device, features=features,
                             validation_features=validation_features, resume=resume,
                             stop_after_updates=stop_after_updates, parent_checkpoint=parent_checkpoint,
                             parent_sha256=parent_sha256, objective_dataset=objective_dataset,
                             objective_sha256=objective_sha256, retention_options=retention_options)
    except BaseException as e:
        if not (output/"first-error.json").exists():
            write_json(output/"first-error.json", {"type": type(e).__name__, "message": str(e), "time": time.time()})
        raise
    finally:
        lock.unlink()


def _train_locked(dataset, reference, output, config, *, device, features, validation_features, resume, stop_after_updates,
                  parent_checkpoint=None, parent_sha256=None, objective_dataset=None, objective_sha256=None,
                  retention_options=None):
    began = time.perf_counter()
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cudnn.deterministic = config.deterministic
    torch.backends.cudnn.benchmark = False
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    torch.set_num_threads(4)
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    data = SequenceDataset(dataset)
    from .sampling import episode_order
    order = episode_order(data, config.trajectory_repeats)
    from .batching import initial_idle_limits
    idle_limits = initial_idle_limits(data, config.initial_idle_jitter) if config.initial_idle_jitter else None
    from .supervision import takeover_idle_ranges, apply_takeover_idle_mask
    reaction_ranges = takeover_idle_ranges(data, config.takeover_idle_mask_frames)
    from .objective import count_expert_actions,SequenceObjective
    weighting_data=SequenceDataset(objective_dataset) if objective_dataset is not None else data
    if objective_dataset is not None and weighting_data.manifest["identity_sha256"]!=objective_sha256:
        raise ValueError("Objective reference dataset identity mismatch")
    objective=SequenceObjective(count_expert_actions(weighting_data),mode=config.objective,max_class_ratio=config.max_class_ratio,
                                transition_weight=config.transition_weight,device=device)
    if objective_dataset is not None:
        objective.description["reference_train_dataset"]=objective_sha256
    if parent_checkpoint is not None:
        model, identity = initialize_parent(parent_checkpoint, parent_sha256, config)
    else:
        model, identity = initialized_policy(reference, config.initialization, related=config.related,
                                             seed=config.seed, freeze_visual=config.freeze_visual)
    model = model.to(device).train()
    model.checkpoint_visual = config.checkpoint_visual
    # A new parent-initialized run uses its own frozen training regularization.
    # Runtime inference remains unmasked; no new parameters or action protocol.
    model.decoder.previous_action_dropout = float(config.previous_action_dropout)
    cache = FeatureCache(features, data, model) if features else None
    validation = SequenceDataset(dataset, split="validation") if any(e["split"] == "validation" for e in data.manifest["episodes"]) else None
    val_cache = FeatureCache(validation_features, validation, model) if validation_features and validation else None
    retention = None
    if retention_options is not None:
        from .retention import RecurrentRetention
        retention = RecurrentRetention(retention_options, data, model, parent_checkpoint, parent_sha256, config, device)
    groups = [{"params": model.decoder.parameters(), "lr": config.head_lr},
              {"params": model.memory.parameters(), "lr": config.memory_lr}]
    if model.visual_trainable: groups.append({"params": model.vision.parameters(), "lr": config.visual_lr})
    optimizer = torch.optim.Adam(groups)
    base_lrs = [group["lr"] for group in groups]
    from .accumulation import ExpertGradientAccumulator
    accumulation = (ExpertGradientAccumulator(config.min_expert_frames_per_update)
                    if config.min_expert_frames_per_update else None)
    frozen = {"schema": "valorant-sequence-bc-v1", "config": dataclasses.asdict(config),
              "source": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
              "initialization": identity, "data": data.manifest["identity_sha256"],
              "episodes": [{k: e[k] for k in ("id", "split", "steps", "expert_steps", "source_fingerprint")} for e in data.manifest["episodes"]],
              "features": cache.manifest["identity_sha256"] if cache else None,
              "validation_features": val_cache.manifest["identity_sha256"] if val_cache else None,
              "selection": "last bounded checkpoint; no development/test tuning", "ppo_updates": 0}
    frozen["objective"]=objective.description
    if retention is not None:
        frozen['retention'] = retention.identity
    if accumulation is not None:
        frozen['expert_accumulation'] = {
            'revision': 'valid-expert-weighted-gradient-v1',
            'minimum_frames': config.min_expert_frames_per_update,
            'flush': 'threshold, epoch boundary, expert budget or graceful wall-clock stop',
            'history': 'full chronological chunks; detach at original TBPTT boundaries',
            'checkpoint': 'only after optimizer update, never with pending gradients',
            'retention': 'same per-supervised-chunk teacher sampling; weighted by correction expert count',
        }
    if config.takeover_idle_mask_frames:
        frozen["takeover_idle_supervision"] = {
            "revision": "takeover-leading-idle-loss-mask-v1",
            "maximum_frames": config.takeover_idle_mask_frames,
            "ranges": reaction_ranges,
            "policy": "Train-only short leading human NOOPs after nonexpert prefix excluded from loss; all actual frames/actions retained as context; raw labels unchanged",
        }
    if order is not None:
        frozen["trajectory_sampling"] = {"revision": "whole-trajectory-repetition-v1", "order": order,
            "episode_visits": len(order), "context": "complete chronological prefix; no expert relabeling"}
    if idle_limits is not None:
        frozen['initial_idle_augmentation']={'maximum_frames':config.initial_idle_jitter,
            'eligible_episodes':sum(n>0 for n in idle_limits),'limits':idle_limits,
            'policy':'Train-only leading full-expert NOOP crop; actual frame/action alignment unchanged; all replay prefixes retained'}
    frozen["identity_sha256"] = digest(frozen)
    progress = {"updates": 0, "expert_frames": 0, "context_frames": 0, "epoch": 0, "episode": 0,
                "offset": 0, "read_seconds": 0., "update_seconds": 0., "validation_seconds": 0.,
                "started_at": time.time(), "deadline": time.time()+config.max_seconds}
    state = None
    if resume:
        old = json.loads((output/"frozen.json").read_text(encoding="utf-8"))
        if old != frozen: raise ValueError("Resume inputs/config changed")
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        if checkpoint["frozen_identity"] != frozen["identity_sha256"]:
            raise ValueError("Checkpoint does not belong to frozen run")
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        progress = checkpoint["progress"]; state = checkpoint["recurrent_state"]
        if retention is not None:
            retention.load_state_dict(checkpoint['retention_state'])
        _restore_rng(checkpoint["rng"])
    else:
        write_json(output/"frozen.json", frozen)
    def save():
        if accumulation is not None and accumulation.frames:
            raise RuntimeError('Pending gradients cannot enter a resumable checkpoint')
        name = f"checkpoint-u{progress['updates']:06d}-e{progress['epoch']:03d}-i{progress['episode']:03d}-s{progress['offset']:06d}.pt"
        path = output/name
        if not path.exists():
            temp = output/(name+".partial")
            torch.save({"schema": "valorant-sequence-checkpoint-v1", "frozen_identity": frozen["identity_sha256"],
                        "architecture": model.architecture, "config": dataclasses.asdict(config),
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": _rng(),
                        "progress": dict(progress), "recurrent_state": detach(state),
                        **({'retention_state': retention.state_dict()} if retention is not None else {})}, temp)
            temp.replace(path)
        return {"file": name, "sha256": sha256(path)}
    def flush_accumulation(reason):
        mean_loss, frames, chunks = accumulation.normalize(model.parameters())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        scale = learning_rate_multiplier(config, progress['updates'])
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group['lr'] = base_lr * scale
        optimizer.step()
        progress['updates'] += 1
        progress.update(last_loss=mean_loss, gradient_norm=float(norm), lr_multiplier=scale,
                        last_update_expert_frames=frames, last_update_chunks=chunks,
                        accumulation_flush_reason=reason, pending_expert_frames=0)
        progress['minimum_update_expert_frames'] = min(progress.get('minimum_update_expert_frames', frames), frames)
        progress['maximum_update_expert_frames'] = max(progress.get('maximum_update_expert_frames', frames), frames)
        accumulation.clear()
    status = "completed"
    while (progress["updates"] < config.max_updates and progress["epoch"] < config.max_epochs
           and progress["expert_frames"] < config.max_expert_frames):
        if time.time() >= progress["deadline"]:
            status = "time_limit"; break
        if stop_after_updates is not None and progress["updates"] >= stop_after_updates:
            status = "paused"; break
        at = time.perf_counter()
        chunk_epoch = progress['epoch']
        did_update = False
        if config.batch_size == 1 and idle_limits is None and order is None:
            item = data.chunk(progress["episode"], progress["offset"], config.chunk_length)
            batch = tensor_chunk(item, cache, device)
        else:
            from .batching import stream_items, tensor_batch, advance_streams
            items = stream_items(data, progress, batch_size=config.batch_size, length=config.chunk_length,
                                 idle_limits=idle_limits, seed=config.seed, episode_order=order)
            batch = tensor_batch(items, cache, device)
        if reaction_ranges:
            masking_items = [item] if config.batch_size == 1 and idle_limits is None and order is None else items
            batch, excluded = apply_takeover_idle_mask(batch, masking_items, reaction_ranges)
            progress["reaction_frames_excluded"] = progress.get("reaction_frames_excluded", 0) + excluded
        remaining = config.max_expert_frames-progress["expert_frames"]
        eligible = torch.nonzero((batch["expert"] & batch["valid"]).flatten()).flatten()
        if len(eligible) > remaining:
            batch["expert"].view(-1)[eligible[remaining:]] = False
        progress["read_seconds"] += time.perf_counter()-at; at = time.perf_counter()
        if accumulation is None or not accumulation.frames:
            optimizer.zero_grad(set_to_none=True)
        loss, state, supervised = sequence_chunk(model, batch, state, encoded=cache is not None,objective=objective)
        if loss is not None:
            if retention is not None:
                retention_loss = retention.loss(model)
                progress['correction_loss'] = float(loss.detach())
                progress['retention_loss'] = float(retention_loss.detach())
                progress['retention_expert_context_frames'] = retention.progress['expert_context_frames']
                progress['retention_replay_context_frames'] = retention.progress['replay_context_frames']
                loss = loss + retention.weight * retention_loss
            if not torch.isfinite(loss): raise ValueError("Nonfinite expert loss")
            if accumulation is None:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
                scale = learning_rate_multiplier(config, progress["updates"])
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * scale
                optimizer.step()
                progress["updates"] += 1
                progress["last_loss"] = float(loss.detach()); progress["gradient_norm"] = float(norm)
                progress["lr_multiplier"] = scale
                did_update = True
            else:
                accumulation.backward(loss, supervised)
                progress['pending_expert_frames'] = accumulation.frames
            progress["expert_frames"] += supervised
            if order is not None:
                counts = (batch["expert"] & batch["valid"]).sum(dim=1).cpu().tolist()
                presentations = progress.setdefault("expert_presentations_by_episode", {})
                for item, count in zip(items, counts):
                    if item is not None:
                        name = item["episode_id"]
                        presentations[name] = presentations.get(name, 0) + int(count)
        state = detach(state)
        progress["context_frames"] += int((batch["valid"] & ~batch["expert"]).sum())
        if str(device).startswith("cuda"): torch.cuda.synchronize()
        progress["update_seconds"] += time.perf_counter()-at
        if config.batch_size == 1 and idle_limits is None and order is None:
            progress["offset"] = item["end"]
            if item["episode_end"]:
                state = None; progress["offset"] = 0; progress["episode"] += 1
                if progress["episode"] == len(data.episodes):
                    progress["episode"] = 0; progress["epoch"] += 1
        else:
            old_epoch = progress["epoch"]
            advance_streams(data, progress, items, episode_count=None if order is None else len(order))
            if progress["epoch"] != old_epoch:
                state = None
        if accumulation is not None and accumulation.frames:
            reason = ('expert_budget' if progress['expert_frames'] >= config.max_expert_frames else
                      'epoch_boundary' if progress['epoch'] != chunk_epoch else
                      'threshold' if accumulation.ready else None)
            if reason:
                at_flush = time.perf_counter()
                flush_accumulation(reason)
                if str(device).startswith('cuda'): torch.cuda.synchronize()
                progress['update_seconds'] += time.perf_counter() - at_flush
                did_update = True
        if did_update:
            if validation is not None and progress["updates"] % config.validation_interval == 0:
                at = time.perf_counter()
                validation_result = offline_evaluate(model, validation, length=config.chunk_length, device=device, cache=val_cache)
                progress["validation_seconds"] += time.perf_counter()-at
                write_json(output/f"validation-u{progress['updates']:06d}.json", validation_result)
            if progress["updates"] % config.checkpoint_interval == 0: save()
        write_json(output/"status.json", {**progress, "status": "running", "frozen_identity": frozen["identity_sha256"]})
    if accumulation is not None and accumulation.frames:
        # Deadline may arrive during status I/O. Commit already-consumed gradients
        # once, without reading another chunk; the outer process has a hard cap.
        at_flush = time.perf_counter()
        flush_accumulation('graceful_stop')
        if str(device).startswith('cuda'): torch.cuda.synchronize()
        progress['update_seconds'] += time.perf_counter() - at_flush
    checkpoint = save()
    result = {**progress, "status": status, "checkpoint": checkpoint, "frozen_identity": frozen["identity_sha256"],
              "call_seconds": time.perf_counter()-began, "ppo_updates": 0, "device": str(device),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if str(device).startswith("cuda") else None,
              "requires_closed_loop_evaluation": True}
    write_json(output/"status.json", result)
    if status != "paused": write_json(output/"done.json", result)
    return result


def load_policy(checkpoint, device="cpu"):
    from .policy import SequencePolicy
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data.get("schema") != "valorant-sequence-checkpoint-v1": raise ValueError("Unknown checkpoint")
    config = TrainConfig(**data["config"]); config.validate()
    model = SequencePolicy(data["architecture"], related=config.related, seed=config.seed,
                           freeze_visual=config.freeze_visual,
                           previous_action_dropout=config.previous_action_dropout)
    model.initialization = config.initialization
    model.input_channels = "BGR" if config.initialization == "csgo" else "RGB"
    model.checkpoint_visual = config.checkpoint_visual
    model.load_state_dict(data["model"])
    return model.to(device).eval(), data
