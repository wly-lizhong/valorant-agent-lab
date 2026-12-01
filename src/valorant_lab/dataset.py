"""Episode-separated, chunked demonstration storage. Diagnostics are never learner inputs."""
from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time
import uuid
import numpy as np
from .scenario import FRAME_STACK, contract, digest

SCHEMA = "valorant-demo-v1"
TAKEOVER_SCHEMA = "valorant-demo-v2"
SEGMENT_ROLES = ("agent_replay", "handoff", "human_correction")
SEED_BASE = {"train": 0, "validation": 100000, "dev": 200000, "test": 300000}


def split_seed(split: str, index: int) -> int:
    if split not in SEED_BASE or type(index) is not int or not 0 <= index < 100000:
        raise ValueError("Use a known split and a seed index in [0, 100000)")
    return SEED_BASE[split] + index


def validate_seed_split(split: str, engine_seed: int) -> None:
    """A label cannot promote an evaluation scene into the training bank."""
    base = SEED_BASE.get(split)
    if base is None or type(engine_seed) is not int or not base <= engine_seed < base + 100000:
        raise ValueError("Seed partition mismatch: keep train, validation, dev and test separate; "
                         "do not relabel existing recordings")


def write_json(path: Path, data: dict):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _validate_correction_identity(meta, *, require_verified=True):
    """Bind the local recording to the verified original TRAIN failure case."""
    correction = meta.get("correction")
    if not isinstance(correction, dict):
        raise ValueError("Takeover demonstration requires correction identity")
    if meta.get("split") != "train" or correction.get("source_split") != "train":
        raise ValueError("Corrections require an original training source; dev/validation/test are forbidden")
    validate_seed_split("train", correction.get("source_engine_seed"))
    if (correction.get("source_engine_seed") != meta.get("engine_seed")
            or correction.get("source_scenario_hash") != meta.get("scenario_hash")
            or correction.get("source_scenario_hash") != digest(meta.get("scenario"))
            or correction.get("source_case_key") != meta.get("case_key")
            or correction.get("source_case_key") != digest([meta.get("scenario"), meta.get("engine_seed")])
            or not correction.get("case_id") or correction["case_id"] != meta.get("case_id")):
        raise ValueError("Correction original scenario/seed/case identity changed")
    source_type = correction.get("source_type")
    if (source_type not in ("model_rollout", "script_test")
            or meta.get("source") not in ("human", "script_test")
            or (source_type == "script_test" and meta.get("source") != "script_test")):
        raise ValueError("Script test correction cannot be relabeled as human")
    step = correction.get("takeover_step")
    if type(step) is not int or step < FRAME_STACK - 1:
        raise ValueError("Takeover requires actual local history before human correction")
    for key in ("case_sha256", "source_model_hash", "prefix_sha256", "reference_sha256"):
        value = correction.get(key)
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError(f"Invalid correction identity hash: {key}")
    if not require_verified:
        return
    # Imported lazily: takeover task construction itself uses dataset hashing.
    from .takeover import validate_verification_receipt
    for receipt_name in ("verification", "first_human_verification"):
        verification = correction.get(receipt_name)
        if (not isinstance(verification, dict)
                or verification.get("schema") != "valorant-takeover-verification-v1"
                or verification.get("usable") is not True or verification.get("errors") != []):
            raise ValueError(f"Correction requires successful local takeover {receipt_name}")
        for key in ("case_id", "case_sha256", "source_model_hash", "takeover_step",
                    "prefix_sha256", "reference_sha256", "source_type"):
            if verification.get(key) != correction.get(key):
                raise ValueError(f"Correction verification identity changed: {key}")
        validate_verification_receipt(verification, meta["scenario"], meta["engine_seed"], step)


def validate_episode_supervision(meta):
    """Validate versioned expert ranges. Raw steps always include replay context.

    Legacy v1 contains only ordinary expert demonstrations. V2 is deliberately a
    new schema so older loaders reject it rather than silently train on replay.
    """
    schema = meta.get("schema", SCHEMA)
    if schema == SCHEMA:
        if any(key in meta for key in ("correction", "segments", "expert_steps")):
            raise ValueError("Takeover supervision cannot be hidden in a legacy demonstration")
        return
    if schema != TAKEOVER_SCHEMA:
        raise ValueError("Unsupported demonstration supervision schema")
    _validate_correction_identity(meta, require_verified=bool(meta.get("accepted")))
    if meta.get("accepted") and (meta.get("accepted") is not True or meta.get("complete") is not True
            or meta.get("quality_issues") != [] or meta.get("final", {}).get("is_success") is not True):
        raise ValueError("Accepted correction requires a complete successful recording without quality issues")
    steps = meta.get("steps")
    if type(steps) is not int or steps < 0 or type(meta.get("expert_steps")) is not int:
        raise ValueError("Invalid takeover raw step count")
    segments = meta.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Takeover requires explicit supervision segments")
    offset, last_role, expert_steps = 0, -1, 0
    for segment in segments:
        if (not isinstance(segment, dict) or set(segment) != {"start", "end", "role"}
                or type(segment.get("start")) is not int or type(segment.get("end")) is not int
                or segment["start"] != offset or not offset < segment["end"] <= steps
                or segment.get("role") not in SEGMENT_ROLES):
            raise ValueError("Takeover segments must cover contiguous real raw steps")
        role = SEGMENT_ROLES.index(segment["role"])
        if role <= last_role:
            raise ValueError("Takeover phases must progress from replay through handoff to human")
        if role == 2:
            expert_steps += segment["end"] - segment["start"]
        offset, last_role = segment["end"], role
    if offset != steps or meta.get("expert_steps") != expert_steps:
        raise ValueError("Takeover supervision length mismatch")
    takeover_step = meta["correction"]["takeover_step"]
    if segments and (segments[0]["role"] != "agent_replay"
                     or segments[0]["end"] != min(steps, takeover_step)):
        raise ValueError("Takeover prefix differs from the verified replay step")
    if expert_steps and segments[-1]["start"] < takeover_step:
        raise ValueError("Expert labels cannot precede the verified takeover")
    if meta.get("accepted") and (not expert_steps or meta.get("source") != "human"
                                or meta["correction"]["source_type"] != "model_rollout"):
        raise ValueError("Accepted correction requires real human expert samples; script_test is never training data")
    if meta.get("accepted") and segments[-1]["start"] != takeover_step:
        raise ValueError("Handoff must not advance simulation before the first expert action")


def expert_sample_mask(meta):
    """Boolean mask over a single episode's RAW steps; never a learner input."""
    validate_episode_supervision(meta)
    mask = np.ones(meta["steps"], dtype=bool)
    if meta.get("schema", SCHEMA) == TAKEOVER_SCHEMA:
        mask[:] = False
        if (meta.get("accepted") and meta.get("source") == "human"
                and meta["correction"]["source_type"] == "model_rollout"):
            for segment in meta["segments"]:
                if segment["role"] == "human_correction":
                    mask[segment["start"]:segment["end"]] = True
    return mask


def expert_sample_indices(episodes):
    """Map expert ordinal -> global RAW index (including all replay/handoff rows).

    Dataset indexing, cached batches and optional training selections all use
    expert ordinals. Only this mapping and explicit raw-history access use raw
    indices. For ordinary v1 demonstrations the two spaces are identical.
    """
    selected, offset = [], 0
    for _, meta in episodes:
        selected.extend((np.flatnonzero(expert_sample_mask(meta)) + offset).tolist())
        offset += meta["steps"]
    return np.asarray(selected, dtype=np.int64)


class EpisodeWriter:
    def __init__(self, root, config: dict, engine_seed: int, *, source="human", split="train", case_id=None,
                 chunk_size=64, correction=None):
        if split not in ("train", "validation") or chunk_size < 1:
            raise ValueError("Demonstrations require train/validation split and a positive chunk size")
        validate_seed_split(split, engine_seed)
        self.directory = Path(root) / ("episode-" + uuid.uuid4().hex[:16])
        self.manifest = {"schema": SCHEMA, "episode_id": self.directory.name, "source": source,
                         "split": split, "case_id": case_id, "created_ns": time.time_ns(),
                         "scenario": config, "scenario_hash": digest(config), "contract": contract(config),
                         "engine_seed": engine_seed, "case_key": digest([config, engine_seed]),
                         "chunks": [], "steps": 0, "accepted": False, "complete": False,
                         "quality_issues": []}
        if correction is not None:
            self.manifest.update(schema=TAKEOVER_SCHEMA,
                correction=json.loads(json.dumps(correction, allow_nan=False)), segments=[], expert_steps=0)
            _validate_correction_identity(self.manifest, require_verified=False)
        self.directory.mkdir(parents=True)
        self.chunk_size = chunk_size
        self.frames, self.actions = [], []
        self.diagnostics = (self.directory / "diagnostics.jsonl").open("w", encoding="utf-8")
        self.closed = False
        write_json(self.directory / "episode.json", self.manifest)

    def append(self, observation, action, *, before: dict, after: dict, timing: dict, role=None):
        if self.closed:
            raise RuntimeError("Episode already closed")
        frame = np.asarray(observation)
        action = np.asarray(action)
        c = self.manifest["contract"]
        if frame.shape != tuple(c["shape"]) or frame.dtype != np.uint8:
            raise ValueError("Demonstration frame shape/dtype mismatch")
        if action.shape != (8,) or action.dtype.kind not in "iu" or np.any(action < 0) or np.any(action >= c["action_sizes"]):
            raise ValueError("Invalid demonstration action")
        if self.manifest["schema"] == TAKEOVER_SCHEMA:
            if role not in SEGMENT_ROLES:
                raise ValueError("Takeover samples require an explicit replay/handoff/human_correction role")
            segments = self.manifest["segments"]
            step = self.manifest["steps"]
            if ((not segments and role != "agent_replay")
                    or (segments and SEGMENT_ROLES.index(role) < SEGMENT_ROLES.index(segments[-1]["role"]))
                    or (role == "agent_replay" and step >= self.manifest["correction"]["takeover_step"])
                    or (role != "agent_replay" and step < self.manifest["correction"]["takeover_step"])):
                raise ValueError("Takeover role disagrees with the verified replay boundary")
        elif role not in (None, "human"):
            raise ValueError("Replay and correction roles require a v2 correction identity")
        # The observation precedes its label; never pair a post-action frame with that same action.
        self.frames.append(frame.copy())
        self.actions.append(action.astype(np.int64))
        entry = {"index": self.manifest["steps"], "before": before, "after": after, "timing": timing}
        if self.manifest["schema"] == TAKEOVER_SCHEMA:
            if segments and segments[-1]["role"] == role:
                segments[-1]["end"] = step + 1
            else:
                segments.append({"start": step, "end": step + 1, "role": role})
            self.manifest["expert_steps"] += int(role == "human_correction")
            entry["role"] = role
        self.diagnostics.write(json.dumps(entry, allow_nan=False) + "\n")
        self.manifest["steps"] += 1
        if before.get("clock") == "native_fixed_step":
            validate_native_alignment(self.manifest["scenario"], before, after, timing,
                                      replay_context=self.manifest["schema"] == TAKEOVER_SCHEMA and role == "agent_replay")
        elif before.get("clock", "lockstep") != "lockstep":
            self.issue("realtime_recording_requires_temporal_alignment_review")
        if "action_applied" in after and after["action_applied"] != action.tolist():
            self.issue("action_not_applied_as_recorded")
        if len(self.frames) >= self.chunk_size:
            self.flush()

    def issue(self, message: str):
        if message not in self.manifest["quality_issues"]:
            self.manifest["quality_issues"].append(message)

    def flush(self):
        if not self.frames:
            return
        name = f"chunk-{len(self.manifest['chunks']):05d}.npz"
        path = self.directory / name
        np.savez_compressed(path, frames=np.stack(self.frames), actions=np.stack(self.actions))
        self.manifest["chunks"].append({"file": name, "steps": len(self.frames), "sha256": sha256(path)})
        self.frames.clear(); self.actions.clear()

    def finish(self, final_info: dict, *, accepted: bool, complete=True):
        if self.closed:
            return self.directory
        self.flush()
        self.diagnostics.close()
        self.manifest.update(complete=bool(complete), final=final_info,
                             accepted=bool(accepted and complete and final_info.get("is_success")
                                           and not self.manifest["quality_issues"] and self.manifest["steps"] > 0))
        if self.manifest["schema"] == TAKEOVER_SCHEMA:
            try:
                _validate_correction_identity(self.manifest)
            except ValueError:
                self.issue("takeover_not_verified")
                self.manifest["accepted"] = False
            self.manifest["accepted"] = bool(self.manifest["accepted"] and self.manifest["expert_steps"]
                and self.manifest["source"] == "human"
                and self.manifest["correction"]["source_type"] == "model_rollout")
            if any(s["role"] == "handoff" for s in self.manifest["segments"]):
                self.issue("handoff_advanced_simulation")
                self.manifest["accepted"] = False
            validate_episode_supervision(self.manifest)
        write_json(self.directory / "episode.json", self.manifest)
        self.closed = True
        return self.directory


def load_episodes(root, config: dict, *, allow_test_data=False) -> list[tuple[Path, dict]]:
    episodes = []
    allowed_sources = {"human"} | ({"script_test"} if allow_test_data else set())
    for path in sorted(Path(root).glob("episode-*/episode.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("accepted"):
            continue
        if (data.get("schema") not in (SCHEMA, TAKEOVER_SCHEMA) or not data.get("complete") or data.get("quality_issues")
                or data.get("source") not in allowed_sources or data.get("split") not in ("train", "validation")):
            raise ValueError(f"Unusable accepted episode: {path}")
        if data.get("contract") != contract(config):
            raise ValueError(f"Incompatible scenario/action contract: {path}")
        validate_seed_split(data["split"], data.get("engine_seed"))
        validate_episode_supervision(data)
        if (data.get("scenario_hash") != digest(data["scenario"])
                or data.get("case_key") != digest([data["scenario"], data["engine_seed"]])):
            raise ValueError(f"Demonstration scenario/seed identity changed: {path}")
        count = 0
        for chunk_index, chunk in enumerate(data["chunks"]):
            name = chunk["file"]
            if Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Unsafe demonstration chunk path")
            if sha256(path.parent / name) != chunk["sha256"]:
                raise ValueError(f"Corrupt demonstration chunk: {path.parent / name}")
            if data["schema"] == TAKEOVER_SCHEMA:
                # Verify local replay context even though none of its labels
                # will be exposed through the supervised dataset view.
                read_demonstration_chunk(path.parent, data, chunk_index)
            count += chunk["steps"]
        if count != data["steps"] or count < 1:
            raise ValueError("Demonstration length mismatch")
        episodes.append((path.parent, data))
    groups = {}
    for _, data in episodes:
        prior = groups.setdefault(data["case_key"], data["split"])
        if prior != data["split"]:
            raise ValueError("The same scenario/seed occurs in both train and validation")
    return episodes


def validate_native_alignment(config, before, after, timing, *, replay_context=False):
    duration = config["action_repeat"] / config["physics_hz"]
    delta = after.get("simulation_time", -1) - before.get("simulation_time", -1)
    recorded_duration = timing.get("simulation_dt", -1)
    elapsed = timing.get("completed", -1) - timing.get("input_sampled", 0)
    pause = timing.get("paused_seconds", 0)
    if timing.get("pacing") == "prefix_fixed_step_v1":
        prior_pause, total_pause = timing.get("replay_pause_before", -1), timing.get("replay_pause_after", -1)
        # Only the hash-verified, unsupervised action prefix can use this clock.
        # It still advances exactly one action duration and records a real pre-action RGB.
        if (not replay_context or not all(np.isfinite(x) for x in (pause, prior_pause, total_pause, elapsed))
                or not 0 <= pause <= 10 or not 0 <= prior_pause <= total_pause <= 60
                or pause > total_pause - prior_pause + 1e-6 or pause > elapsed):
            raise ValueError("Native replay pause accounting mismatch")
    elif timing.get("pacing") == "bounded_pause_v1":
        prior_loss, loss = before.get("dropped_seconds", -1), after.get("dropped_seconds", -1)
        # A pause is only valid when the fixed-step engine explicitly discarded unsimulated
        # wall time. Preserve the old wall-time bound for active execution, and cap total loss.
        if (not all(np.isfinite(x) for x in (pause, prior_loss, loss, elapsed))
                or not 0 <= pause <= .75 or not 0 <= prior_loss <= loss <= 2
                or pause > loss - prior_loss + 1e-6 or pause > elapsed):
            raise ValueError("Native pause accounting mismatch")
    elif timing.get("pacing") is not None or pause != 0:
        raise ValueError("Unrecognized native pause accounting")
    if (timing.get("alignment") != "rendered_pre_action_v1"
            or timing.get("clock") != "native_fixed_step"
            or before.get("clock") != "native_fixed_step"
            or after.get("clock") != "native_fixed_step"
            or type(before.get("step")) is not int or type(after.get("step")) is not int
            or after.get("step") != before.get("step", -2) + 1
            or not np.isfinite(delta) or abs(delta - duration) > .002
            or not np.isfinite(recorded_duration) or abs(recorded_duration - duration) > 1e-6
            or not 0 <= elapsed - pause <= .3):
        raise ValueError("Native pre-action frame/action timing mismatch")


def read_demonstration_chunk(path, metadata, chunk):
    """Decode and validate a chunk identically for streaming and cached training."""
    with np.load(path / metadata["chunks"][chunk]["file"], allow_pickle=False) as z:
        frames, actions = z["frames"], z["actions"]
    count = metadata["chunks"][chunk]["steps"]
    c = metadata["contract"]
    if (frames.dtype != np.uint8 or frames.shape != (count, *c["shape"])
            or actions.shape != (count, 8) or actions.dtype.kind not in "iu"
            or np.any(actions < 0) or np.any(actions >= c["action_sizes"])):
        raise ValueError("Invalid demonstration tensor contents")
    if metadata.get("schema") == TAKEOVER_SCHEMA and metadata.get("accepted"):
        validate_episode_supervision(metadata)
        offset = sum(c["steps"] for c in metadata["chunks"][:chunk])
        for item in metadata["correction"]["first_human_verification"]["image_metrics"]:
            index = item["observation_step"] - offset
            if 0 <= index < len(frames):
                if hashlib.sha256(frames[index].tobytes()).hexdigest() != item["observed_rgb_sha256"]:
                    raise ValueError("Actual local takeover history differs from its verified RGB receipt")
    return frames, actions


class DemonstrationDataset:
    """Expert-only map view with raw local context and a bounded chunk cache.

    __getitem__ uses expert ordinals. raw_sample explicitly exposes an original
    raw frame stack/action for replay/diagnostics, never as a training iterator.
    """
    def __init__(self, episodes: list[tuple[Path, dict]]):
        for _, meta in episodes:
            validate_seed_split(meta.get("split"), meta.get("engine_seed"))
        self.episodes = episodes
        self.raw_indices = expert_sample_indices(episodes)
        self.ends = np.cumsum([m["steps"] for _, m in episodes])
        self.raw_count = int(self.ends[-1]) if len(self.ends) else 0
        self.chunk_ends = [np.cumsum([c["steps"] for c in m["chunks"]]) for _, m in episodes]
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.raw_indices)

    def _sample(self, episode, index):
        path, metadata = self.episodes[episode]
        ends = self.chunk_ends[episode]
        chunk = int(np.searchsorted(ends, index, side="right"))
        offset = index - (int(ends[chunk - 1]) if chunk else 0)
        key = (episode, chunk)
        if key not in self.cache:
            frames, actions = read_demonstration_chunk(path, metadata, chunk)
            self.cache[key] = (frames, actions)
            if len(self.cache) > 3:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        frames, actions = self.cache[key]
        return frames[offset], actions[offset]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.raw_sample(int(self.raw_indices[index]))

    def raw_sample(self, index):
        if not 0 <= index < self.raw_count:
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side="right"))
        local = index - (int(self.ends[episode - 1]) if episode else 0)
        frame, action = self._sample(episode, local)
        frames = [np.zeros_like(frame) if i < 0 else self._sample(episode, i)[0]
                  for i in range(local - FRAME_STACK + 1, local + 1)]
        observation = np.concatenate(frames, axis=2).transpose(2, 0, 1).copy()
        return observation, action.copy()
