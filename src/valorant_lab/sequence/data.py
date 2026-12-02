"""Immutable raw recordings -> contiguous memory-mapped episodes, never shuffled frames."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from ..dataset import (SCHEMA, TAKEOVER_SCHEMA, expert_sample_mask, read_demonstration_chunk,
                       sha256, validate_episode_supervision, validate_seed_split, write_json)
from ..scenario import contract, digest
from .contract import ACTION_NAMES, ACTION_SIZES, NOOP, FIRE, RELOAD

SIZES = list(ACTION_SIZES)
ZERO = np.array(NOOP, np.int64)
GOAL_ID = "lotus_a_entry"


def public_goal(meta):
    c = meta["scenario"]
    # Validate the declared fixed task here. These values are NEVER returned as
    # policy inputs; only a shared public goal ID is passed to the network.
    if (c.get("family") not in ("lotus-a-root-entry-v1", "lotus-continuous-a-entry-v1")
            or c.get("goal") != [-13, 0, 11.5] or c.get("map") != "lotus"):
        raise ValueError("Recording needs an explicitly registered public destination")
    goal = c.get("public_goal", {}).get("id", GOAL_ID)
    if goal != GOAL_ID:
        raise ValueError("Goal cannot encode a course or enemy condition")
    return goal


def build_shards(roots, output, *, max_bytes=8*1024**3, allow_episode_ids=None):
    """Validate train AND validation identity before selecting learning data.

    All raw images stay local to the recording including replay context. No
    teacher/cloud images are spliced in. Each NPZ is decoded once per conversion.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh derived dataset directory")
    selected, ids, groups, sources = [], set(), {}, {}
    for root in roots:
        for path in sorted(Path(root).glob("episode-*/episode.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            if not meta.get("accepted"): continue
            if (not isinstance(meta.get("episode_id"), str) or not meta["episode_id"].startswith("episode-")
                    or Path(meta["episode_id"]).name != meta["episode_id"] or any(x in meta["episode_id"] for x in ("/", "\\", ".."))):
                raise ValueError("Unsafe episode identity")
            if (meta.get("schema") not in (SCHEMA, TAKEOVER_SCHEMA) or meta.get("source") != "human"
                    or meta.get("accepted") is not True or meta.get("complete") is not True
                    or meta.get("quality_issues") != [] or meta.get("final", {}).get("is_success") is not True
                    or meta.get("split") not in ("train", "validation")):
                raise ValueError(f"Unusable accepted recording {path.name}")
            validate_seed_split(meta.get("split"), meta.get("engine_seed"))
            validate_episode_supervision(meta)
            if (meta.get("contract") != contract(meta["scenario"])
                    or meta["scenario_hash"] != digest(meta["scenario"])
                    or meta["case_key"] != digest([meta["scenario"], meta["engine_seed"]])):
                raise ValueError("Recording identity changed")
            c = meta["contract"]
            if (c["action_sizes"] != SIZES or c["physics_hz"] != 60 or c["action_repeat"] != 3
                    or c["yaw_bins"] != [-12,-4,-1,-.25,0,.25,1,4,12]
                    or c["pitch_bins"] != c["yaw_bins"]):
                raise ValueError("Sequence learner action/time contract mismatch")
            public_goal(meta)
            for group in (meta["case_key"], meta.get("recording_session_id", meta["episode_id"])):
                if groups.setdefault(group, meta["split"]) != meta["split"]:
                    raise ValueError("Session/case appears across train and validation")
            fingerprint = digest({"meta_sha256": sha256(path), "chunks": meta["chunks"]})
            if meta["episode_id"] in sources:
                if sources[meta["episode_id"]] != fingerprint:
                    raise ValueError("Duplicate episode ID with changed content")
                continue
            sources[meta["episode_id"]] = fingerprint
            if allow_episode_ids is not None and meta["episode_id"] not in allow_episode_ids:
                continue
            ids.add(meta["episode_id"])
            selected.append((path, meta, fingerprint))
    if not selected or (allow_episode_ids is not None and ids != set(allow_episode_ids)):
        raise ValueError("Empty or incomplete explicit episode selection")
    required = sum(m["steps"]*(int(np.prod(m["contract"]["shape"])) + 8*8 + 2) for _, m, _ in selected)
    if required > max_bytes:
        raise ValueError("Derived dataset exceeds explicit disk budget")
    output.mkdir(parents=True)
    records, decode_seconds = [], 0.
    for path, meta, fingerprint in selected:
        directory = output / meta["episode_id"]; directory.mkdir()
        count = meta["steps"]
        frames = np.lib.format.open_memmap(directory/"frames.npy", mode="w+", dtype=np.uint8,
                                          shape=(count, *meta["contract"]["shape"]))
        actions = np.lib.format.open_memmap(directory/"actions.npy", mode="w+", dtype=np.int64, shape=(count, 8))
        offset = 0
        for index, chunk in enumerate(meta["chunks"]):
            name = chunk["file"]
            if Path(name).name != name or "/" in name or "\\" in name:
                raise ValueError("Unsafe chunk name")
            if sha256(path.parent/name) != chunk["sha256"]:
                raise ValueError("Changed raw chunk")
            start = time.perf_counter()
            pixels, labels = read_demonstration_chunk(path.parent, meta, index)
            decode_seconds += time.perf_counter()-start
            frames[offset:offset+len(pixels)] = pixels
            actions[offset:offset+len(labels)] = labels
            offset += len(pixels)
        if offset != count: raise ValueError("Incomplete chronological episode")
        frames.flush(); actions.flush()
        expert = expert_sample_mask(meta)
        np.save(directory/"expert.npy", expert)
        np.save(directory/"valid.npy", np.ones(count, dtype=bool))
        firing = actions[:, FIRE] == 1
        moving = (actions[:, 0] != 0) | (actions[:, 1] != 0)
        events = {"fire_onsets": int(np.count_nonzero(firing & ~np.r_[False, firing[:-1]])),
                  "move_onsets": int(np.count_nonzero(moving & ~np.r_[False, moving[:-1]])),
                  "reload_onsets": int(np.count_nonzero((actions[:, RELOAD] == 1) & ~np.r_[False, actions[:-1, RELOAD] == 1])),
                  "expert_fire_steps": int(np.count_nonzero(firing & expert)),
                  "expert_fire_onsets": int(np.count_nonzero(firing & ~np.r_[False, firing[:-1]] & expert))}
        records.append({"id": meta["episode_id"], "split": meta["split"], "steps": count,
                        "expert_steps": int(expert.sum()), "context_steps": int((~expert).sum()),
                        "goal_id": public_goal(meta), "engine_seed": meta["engine_seed"],
                        "scenario": meta["scenario"], "source_fingerprint": fingerprint,
                        "recording_session_id": meta.get("recording_session_id", meta["episode_id"]),
                        "events": events, "files": {name: sha256(directory/name) for name in ("frames.npy", "actions.npy", "expert.npy", "valid.npy")}})
    result = {"schema": "valorant-sequence-shards-v1", "episodes": records, "decode_seconds": decode_seconds,
              "action_names": list(ACTION_NAMES), "event_statistics_revision": 2,
              "raw_bytes_budget": max_bytes, "derived_bytes": required,
              "sampling": "chronological full episodes; no frame shuffle or no-op removal"}
    result["identity_sha256"] = digest(result)
    write_json(output/"manifest.json", result)
    return result


class SequenceDataset:
    def __init__(self, directory, *, split="train", verify=True):
        if split not in ("train", "validation"):
            raise ValueError("Development/final test data cannot enter this learner")
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/"manifest.json").read_text(encoding="utf-8"))
        if digest({k:v for k,v in self.manifest.items() if k != "identity_sha256"}) != self.manifest["identity_sha256"]:
            raise ValueError("Changed shard manifest")
        self.episodes = [v for v in self.manifest["episodes"] if v["split"] == split]
        if not self.episodes: raise ValueError("No episodes for requested split")
        if verify:
            for episode in self.episodes:
                if Path(episode["id"]).name != episode["id"] or any(x in episode["id"] for x in ("/", "\\", "..")):
                    raise ValueError("Unsafe derived episode")
                for name, expected in episode["files"].items():
                    if Path(name).name != name or sha256(self.directory/episode["id"]/name) != expected:
                        raise ValueError("Changed continuous shard")

    def arrays(self, index):
        item = self.episodes[index]
        return {name: np.load(self.directory/item["id"]/(name+".npy"), mmap_mode="r", allow_pickle=False)
                for name in ("frames", "actions", "expert", "valid")}

    def chunk(self, index, start, length=64):
        item, arrays = self.episodes[index], self.arrays(index)
        if not 0 <= start < item["steps"] or length < 1:
            raise ValueError("Invalid sequence position")
        end = min(start+length, item["steps"]); size = end-start
        frames = np.zeros((length, *arrays["frames"].shape[1:]), np.uint8)
        frames[:size] = arrays["frames"][start:end]
        actions = np.tile(ZERO, (length, 1)); actions[:size] = arrays["actions"][start:end]
        previous = np.tile(ZERO, (length, 1))
        if start: previous[0] = arrays["actions"][start-1]
        if size > 1: previous[1:size] = actions[:size-1]
        valid = np.zeros(length, bool); valid[:size] = arrays["valid"][start:end]
        expert = np.zeros(length, bool); expert[:size] = arrays["expert"][start:end]
        reset = np.zeros(length, bool); reset[0] = start == 0
        return {"frames": frames, "actions": actions, "previous_actions": previous, "expert": expert,
                "valid": valid, "reset": reset, "start": start, "end": end, "episode_id": item["id"],
                "goal_id": item["goal_id"], "episode_end": end == item["steps"]}
