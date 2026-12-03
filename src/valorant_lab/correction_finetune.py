"""Explicit, one-attempt correction BC plans and paired development evaluations.

Planning imports no Torch and never launches training or the game. Execution is
opt-in, bounded by an owned subprocess timeout, and cannot resume a consumed
plan. A new optimizer updates only the existing actor's supervised objective;
the parent's PPO/rehearsal counters and paired-data provenance are retained.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import zipfile

import numpy as np

from .dataset import DemonstrationDataset, load_episodes, sha256
from .experiments import atomic_json, contained, output_lock, read_json, run_process
from .scenario import contract, digest, load_scenario, model_metadata_path, require_contract

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "valorant-correction-finetune-v1"
PLAN_SCHEMA = "valorant-correction-bc-plan-v1"
COMPARISON_SCHEMA = "valorant-correction-comparison-v1"
BASELINE_SHA256 = "b29326b0db93ac8eda04de1bd31680bfe0bc37c235dd7165790f349dd6ab562e"
MAX_UPDATES = 256
MAX_CHECKPOINTS = 4
# Semantic hashes pin the existing complete task definitions, including enemy
# probability, start pose and success conditions. Reformatting JSON is harmless;
# changing a standard needs an explicit version/review, not a recipe override.
CANONICAL_COURSES = {
    "route": ("configs/lotus_route.json", "lotus-route-v1", "3aefd2aafb263f9c4b8b89d8a20b7df16853b8e741f74a6ea703f5d2d398a01a"),
    "shooting": ("configs/lotus_shooting.json", "lotus-shooting-v1", "481b7c19067f791f665e2ed58cff78019029fa45d5325b716ff18b0e2367a2a6"),
    "close-engagement": ("configs/lotus_close_engagement.json", "lotus-close-engagement-v1", "9e1873f0f55a64b976148a3962074fb796e5cb0ff8fc3bd7887c8dae383f44fb"),
    "close-clear": ("configs/lotus_close_clear.json", "lotus-close-clear-v1", "0f6855a26f4a624e0e6f8f26b2d9291d568c735eb19bad26fd47d22294c9f593"),
    "left-engagement": ("configs/lotus_capture_left.json", "lotus-capture-left-v1", "197c6039457428ed8965f5b67a056110dcc522a1e7d0cf4dd6edd75c10169e92"),
    "right-engagement": ("configs/lotus_capture_right.json", "lotus-capture-right-v1", "f748719aa7a28e6708672bfc6d156775c6ef97ab519317ecace5a39811eebfa4"),
    "angled-clear": ("configs/lotus_capture_clear_left.json", "lotus-capture-clear-left-v1", "3a0aa8d28cf5d215976c3ed0ebee424f86d9e5e904acdb1b366b4f8be13ceda5"),
    "view-recovery": ("configs/lotus_recovery.json", "lotus-recovery-v1", "402004041fb4f6bbad781ee8e081faf168375448fba42caa78006bd39c1584f3"),
}
COURSES = set(CANONICAL_COURSES)


def now():
    return datetime.now(timezone.utc).isoformat()


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def checkpoint_updates(training):
    return list(range(training["eval_every"], training["max_updates"], training["eval_every"])) + [training["max_updates"]]


def validate_manifest(value):
    if set(value) != {"schema", "scenario", "parent", "data", "training", "evaluation", "limits"} or value["schema"] != SCHEMA:
        raise ValueError("Unknown correction BC schema or fields")
    if set(value["parent"]) != {"path", "sha256"} or value["parent"]["sha256"] != BASELINE_SHA256:
        raise ValueError("Explicit verified 65k baseline SHA-256 is required; never select latest automatically")
    if set(value["data"]) != {"old_success", "corrections"}:
        raise ValueError("Separate old-success and human-correction data roots are required")
    paths = [value["scenario"], value["parent"]["path"], *value["data"].values()]
    if any(not isinstance(p, str) or not p.strip() or any(c in p for c in "*?[]") for p in paths):
        raise ValueError("All input paths must be explicit, without discovery patterns")
    train, evaluation, limits = value["training"], value["evaluation"], value["limits"]
    if set(train) != {"max_updates", "eval_every", "batch_size", "learning_rate", "correction_fraction",
                      "seed", "cpu_threads", "device"}:
        raise ValueError("Unexpected training options; PPO, resume and free-form commands are not supported")
    for name, low, high in (("max_updates", 1, MAX_UPDATES), ("eval_every", 1, MAX_UPDATES),
                            ("batch_size", 4, 512), ("seed", 0, 99999), ("cpu_threads", 1, 32)):
        _integer(train[name], low, high, name)
    if train["eval_every"] > train["max_updates"] or len(checkpoint_updates(train)) > MAX_CHECKPOINTS:
        raise ValueError("Use at most four fixed evaluation checkpoints inside the update limit")
    for name, low, high in (("learning_rate", 0, 1e-5), ("correction_fraction", 0, .5)):
        v = train[name]
        if type(v) not in (float, int) or not math.isfinite(v) or not low < v <= high:
            raise ValueError(f"{name} must be finite, positive and <= {high}")
    if int(train["batch_size"] * train["correction_fraction"]) < 1:
        raise ValueError("Each batch must contain both old demonstrations and genuine expert corrections")
    if set(evaluation) != {"split", "seed_groups", "episodes", "scenarios", "device", "cpu_threads", "workers"}:
        raise ValueError("Unexpected evaluation options")
    if evaluation["split"] != "dev":
        raise ValueError("Only held-out dev evaluation is allowed; final test stays sealed")
    if set(evaluation["scenarios"]) != COURSES:
        raise ValueError("All eight old and recovery courses must be evaluated")
    if any(not isinstance(p, str) or not p.strip() for p in evaluation["scenarios"].values()):
        raise ValueError("Explicit evaluation scenario paths are required")
    _integer(evaluation["episodes"], 1, 8, "evaluation episodes")
    _integer(evaluation["workers"], 1, 8, "evaluation workers")
    _integer(evaluation["cpu_threads"], 1, 32, "evaluation CPU threads")
    seeds = evaluation["seed_groups"]
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 3:
        raise ValueError("Use one to three explicitly fixed development seed groups")
    seen = set()
    for seed in seeds:
        _integer(seed, 0, 100000 - evaluation["episodes"], "dev seed index")
        group = set(range(seed, seed + evaluation["episodes"]))
        if seen & group:
            raise ValueError("Development seed groups overlap")
        seen |= group
    for options in (train, evaluation):
        if not isinstance(options["device"], str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", options["device"]):
            raise ValueError("Choose explicit cpu or cuda device")
    if set(limits) != {"train_seconds", "evaluation_seconds", "comparison_seconds", "attempts"}:
        raise ValueError("Explicit training, evaluation, total comparison and attempt limits are required")
    _integer(limits["train_seconds"], 1, 3600, "train_seconds")
    _integer(limits["evaluation_seconds"], 1, 1800, "evaluation_seconds")
    _integer(limits["comparison_seconds"], 1, 14400, "comparison_seconds")
    if limits["attempts"] != 1 or type(limits["attempts"]) is not int:
        raise ValueError("This entry point permits one attempt only; no automatic retry or resume")
    return value


def _resolve(root, path):
    return (root / path).resolve()


def _checkpoint(path, expected, config, *, baseline=False):
    path = Path(path).resolve()
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or not path.is_file() or sha256(path) != expected:
        raise ValueError("Checkpoint SHA-256 mismatch or missing explicit checkpoint")
    meta = require_contract(path, config)
    if meta.get("model_sha256") != expected or meta.get("test_only", False) is not False:
        raise ValueError("Checkpoint metadata hash/test provenance mismatch")
    if baseline and (meta.get("num_timesteps") != 65536 or meta.get("optimization_boundary") is not True):
        raise ValueError("Baseline must be the verified 65536-step optimized checkpoint")
    if not zipfile.is_zipfile(path):
        raise ValueError("Checkpoint is not a PPO-compatible ZIP")
    with zipfile.ZipFile(path) as archive:
        if not {"data", "policy.pth", "policy.optimizer.pth"} <= set(archive.namelist()):
            raise ValueError("Checkpoint lacks policy/optimizer archive entries")
    return {"path": str(path), "sha256": expected,
            "metadata_sha256": sha256(model_metadata_path(path)), "metadata": meta}


def _source_identity(root):
    files = set((root / "src").rglob("*.py")) | set((root / "engine" / "overlay").rglob("*.cs"))
    files |= {root / "scripts" / "correction_finetune.py"}
    files |= {root / p for p in ("pyproject.toml", "dependencies.lock.json", "requirements-train.txt",
                                 "local.json", "local.linux.json", "local.windows.json") if (root / p).is_file()}
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(files) if p.is_file()}


def _engine_runtime_identity(root):
    """Freeze the runtime selected by env._launch without launching or building.

    Copy equality plus freshness catches ordinary stale-overlay mistakes. It
    cannot establish a cryptographic source-to-DLL build relationship; that
    limitation is explicit in every comparison manifest and summary.
    """
    root = Path(root).resolve()
    local_path = root / ("local.windows.json" if os.name == "nt" else "local.linux.json")
    if not local_path.is_file():
        local_path = root / "local.json"
    if not local_path.is_file():
        raise ValueError("Comparison requires configured engine runtime; offline BC planning may remain pending")
    local, lock = read_json(local_path), read_json(root / "dependencies.lock.json")
    if local.get("upstream_sha256") != lock["upstream"]["sha256"]:
        raise ValueError("Actual runtime does not declare the pinned upstream")
    paths = {}
    for name in ("godot", "dotnet", "project", "maps_dir"):
        if not isinstance(local.get(name), str) or not local[name]:
            raise ValueError(f"Comparison requires explicit engine runtime {name}")
        paths[name] = _resolve(root, local[name])
    if any(not paths[k].is_file() for k in ("godot", "dotnet")) or not paths["project"].is_dir():
        raise ValueError("Engine executable/project is missing; cannot freeze actual runtime")
    project = paths["project"]
    build = project / ".godot/mono/temp/bin/Debug"
    assembly = build / "CaValAim.dll"
    required = [project / "project.godot", project / "CaValAim.csproj", project / "Main.tscn",
                assembly, build / "CaValAim.deps.json", build / "CaValAim.runtimeconfig.json"]
    if any(not p.is_file() for p in required):
        raise ValueError("Missing compiled Debug overlay/project; comparison cannot use an unbuilt engine")
    settings = (project / "project.godot").read_text(encoding="utf-8-sig")
    if (not re.search(r'^project/assembly_name\s*=\s*"CaValAim"\s*$', settings, re.MULTILINE)
            or not re.search(r'^run/main_scene\s*=\s*"res://Main.tscn"\s*$', settings, re.MULTILINE)):
        raise ValueError("Unsupported actual engine assembly/main scene selection")
    overlays = sorted((root / "engine/overlay").glob("*.cs"))
    copied = sorted((project / "src/AgentLab").glob("*.cs"))
    if not overlays or {p.name for p in overlays} != {p.name for p in copied}:
        raise ValueError("Actual engine overlay is missing or has stale extra source files")
    for source in overlays:
        if sha256(source) != sha256(project / "src/AgentLab" / source.name):
            raise ValueError("Actual engine overlay source differs from the frozen repository; rebuild explicitly")
    # Include runtime scene/resource inputs as well as all C# source and build
    # files. External map geometry is verified by the existing env asset check.
    suffixes = {".cs", ".csproj", ".props", ".targets", ".tscn", ".tres", ".scn", ".res", ".gd",
                ".gdshader", ".gdextension", ".glb", ".gltf", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".import"}
    files = set(required)
    for base, dirs, names in os.walk(project):
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".godot", "bin", "obj", "data"})
        for name in names:
            path = Path(base) / name
            if path.suffix.lower() in suffixes:
                files.add(path)
    files.update(p for p in build.rglob("*") if p.is_file())
    build_inputs = [p for p in files if p.suffix.lower() in {".cs", ".csproj", ".props", ".targets"}]
    if assembly.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in build_inputs):
        raise ValueError("Compiled overlay is older than its source/project inputs; rebuild before comparison")
    tools = {"godot": {"path": str(paths["godot"]), "sha256": sha256(paths["godot"])},
             "dotnet": {"path": str(paths["dotnet"]), "sha256": sha256(paths["dotnet"])}}
    # Windows' small console launcher starts its sibling executable.
    if paths["godot"].name.endswith("_console.exe"):
        actual = paths["godot"].with_name(paths["godot"].name.replace("_console.exe", ".exe"))
        if not actual.is_file():
            raise ValueError("Godot console wrapper's actual executable is missing")
        tools["godot_runtime"] = {"path": str(actual), "sha256": sha256(actual)}
    map_key = lock["assets"]["map"]
    small_assets = {}
    for name in ("manifest.json", "collision.json"):
        relative = f"maps/{map_key}/{name}"
        path = paths["maps_dir"] / relative
        if not path.is_file() or sha256(path) != lock["assets"]["files"].get(relative):
            raise ValueError("Pinned map manifest/collision is missing or changed")
        small_assets[relative] = sha256(path)
    return {"local_config": {"path": str(local_path.resolve()), "sha256": sha256(local_path)},
            "tools": tools, "project": str(project),
            "project_files": {p.relative_to(project).as_posix(): sha256(p) for p in sorted(files)},
            "maps_dir": str(paths["maps_dir"]), "small_map_files": small_assets,
            "pinned_map_identity": digest(lock["assets"]),
            "source_copy_verified": True, "compiled_timestamp_not_older_than_source": True,
            "source_to_binary_proven": False,
            "evidence_boundary": "Hashes freeze the selected executables, project sources, build and resource inputs. "
                "Overlay copy equality and DLL freshness reject ordinary stale builds, but do not prove which source "
                "produced the DLL. Imported renderer caches and OS/driver/.NET shared libraries are not attested. "
                "The existing env.validate_assets verifies full pinned map geometry before every actual launch."}


def _verify_engine_runtime(comparison, plan):
    current = _engine_runtime_identity(Path(plan["identity"]["root"]))
    if current != comparison["engine_runtime"]:
        raise ValueError("Frozen actual engine executable/build/resource identity changed")


def _data_pools(root, manifest, config):
    from .dataset import expert_sample_mask
    groups, records, selection, cache = {}, {}, {}, {}
    for kind, name in manifest["data"].items():
        directory = _resolve(root, name)
        if directory not in cache:
            cache[directory] = load_episodes(directory, config)
        loaded = cache[directory]
        target_schema = "valorant-demo-v1" if kind == "old_success" else "valorant-demo-v2"
        episodes = [(p, m) for p, m in loaded if m["split"] == "train" and m["schema"] == target_schema]
        if not episodes:
            raise ValueError(f"No accepted human train episodes in {kind}")
        rows = []
        for path, meta in episodes:
            is_correction = meta.get("schema") == "valorant-demo-v2" and bool(meta.get("correction"))
            if ((kind == "corrections") != is_correction or meta.get("source") != "human"
                    or meta.get("final", {}).get("is_success") is not True):
                raise ValueError("Mix only old successful human train demos with genuine v2 human corrections")
            if is_correction and meta["correction"].get("source_type") != "model_rollout":
                raise ValueError("Scripted or unverified correction provenance cannot supervise BC")
            mask = expert_sample_mask(meta)
            count = int(mask.sum())
            if not count:
                raise ValueError("A training episode has no expert labels")
            rows.append({"path": str(path), "episode_id": meta["episode_id"],
                         "manifest_sha256": sha256(path / "episode.json"),
                         "case_key": meta["case_key"], "engine_seed": meta["engine_seed"],
                         "split": "train", "raw_steps": meta["steps"], "expert_steps": count,
                         "expert_mask_sha256": digest(mask.tolist()), "chunks": deepcopy(meta["chunks"]),
                         "correction": deepcopy(meta.get("correction"))})
        groups[kind], records[kind] = episodes, rows
        selection[kind] = {"root": str(directory), "selected_schema": target_schema,
            "selected_episodes": len(episodes), "selected_expert_steps": sum(r["expert_steps"] for r in rows),
            "excluded_accepted_validation": sum(m["split"] == "validation" for _, m in loaded),
            "excluded_other_train_schema": sum(m["split"] == "train" and m["schema"] != target_schema for _, m in loaded),
            "excluded_unaccepted": len(list(directory.glob("episode-*/episode.json"))) - len(loaded),
            "rule": "Select existing accepted train schema only; never relabel, move or rewrite raw episodes"}
    if {p.resolve() for p, _ in groups["old_success"]} & {p.resolve() for p, _ in groups["corrections"]}:
        raise ValueError("Old and correction pools overlap")
    return groups, records, selection


def _identity(root, manifest):
    validate_manifest(manifest)
    config = load_scenario(_resolve(root, manifest["scenario"]))
    parent = _checkpoint(_resolve(root, manifest["parent"]["path"]), manifest["parent"]["sha256"], config, baseline=True)
    groups, data, selection = _data_pools(root, manifest, config)
    scenarios = {}
    for course, name in manifest["evaluation"]["scenarios"].items():
        path = _resolve(root, name)
        scenario = load_scenario(path)
        standard_path, standard_id, standard_digest = CANONICAL_COURSES[course]
        canonical_path = _resolve(root, standard_path)
        canonical = load_scenario(canonical_path)
        if (path != canonical_path or canonical["id"] != standard_id or digest(canonical) != standard_digest
                or scenario != canonical):
            raise ValueError(f"Course {course} must use its unchanged canonical path, ID and complete content")
        if contract(scenario) != contract(config):
            raise ValueError("All comparison courses must retain the same observation/action contract")
        scenarios[course] = {"path": str(path), "sha256": sha256(path), "scenario": scenario,
                             "canonical_content_sha256": standard_digest}
    training_keys = {row["case_key"] for rows in data.values() for row in rows}
    for item in scenarios.values():
        for start in manifest["evaluation"]["seed_groups"]:
            for seed in range(start, start + manifest["evaluation"]["episodes"]):
                if digest([item["scenario"], 200000 + seed]) in training_keys:
                    raise ValueError("Development case appears in the training pools")
    packages = {}
    for package in ("numpy", "torch", "stable-baselines3"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    identity = {"root": str(root), "recipe": deepcopy(manifest), "parent": parent,
                "scenario": config, "data": data, "data_selection": selection, "evaluation_scenarios": scenarios,
                "source": _source_identity(root), "runtime": {"python": sys.version, "packages": packages}}
    return identity, groups


def _new_output(output, input_paths=()):
    output = Path(output).resolve()
    for path in input_paths:
        path = Path(path).resolve()
        if output == path or output in path.parents or path in output.parents:
            raise ValueError("Output overlaps an input; preserve original data/models")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Output must be a new or empty directory; previous evidence is retained")
    output.mkdir(parents=True, exist_ok=True)
    return output


def create_plan(manifest_path, output, *, root=ROOT):
    root = Path(root).resolve()
    manifest_path = Path(manifest_path).resolve()
    identity, _ = _identity(root, read_json(manifest_path))
    output = _new_output(output, [identity["parent"]["path"], *(_resolve(root, p) for p in identity["recipe"]["data"].values())])
    plan = {"schema": PLAN_SCHEMA, "created_at": now(), "output": str(output),
            "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
            "identity": identity, "identity_sha256": digest(identity),
            "checkpoint_updates": checkpoint_updates(identity["recipe"]["training"]),
            "supervision": "expert samples only; automatic prefix is RGB history, never a label",
            "selection": "No best-by-loss; compare fixed checkpoints and baseline on identical held-out dev",
            "status": "planned_not_executed", "final_test": "sealed"}
    atomic_json(output / "plan.json", plan)
    atomic_json(output / "state.json", {"status": "planned", "attempts": 0,
                "identity_sha256": plan["identity_sha256"], "completed_updates": 0})
    return plan


def verify_plan(path):
    path = Path(path).resolve()
    plan = read_json(path)
    if plan.get("schema") != PLAN_SCHEMA or Path(plan["output"]).resolve() != path.parent:
        raise ValueError("Wrong plan schema/output")
    if sha256(Path(plan["manifest_path"])) != plan["manifest_sha256"]:
        raise ValueError("Frozen recipe file changed")
    identity, groups = _identity(Path(plan["identity"]["root"]), plan["identity"]["recipe"])
    if identity != plan["identity"] or digest(identity) != plan["identity_sha256"]:
        raise ValueError("Frozen source, data, parent, configuration or runtime identity changed")
    if plan["checkpoint_updates"] != checkpoint_updates(identity["recipe"]["training"]):
        raise ValueError("Frozen checkpoint schedule changed")
    return plan, groups


def mixed_batch_indices(old_count, correction_count, training, update):
    """Counter-based, exact mix over expert ordinals; no raw prefix can be drawn."""
    _integer(update, 0, training["max_updates"] - 1, "update")
    if old_count < 1 or correction_count < 1:
        raise ValueError("Both expert sample pools must be nonempty")
    correction_size = int(training["batch_size"] * training["correction_fraction"])
    rng = np.random.default_rng(np.random.SeedSequence([training["seed"], update]))
    return (rng.integers(old_count, size=training["batch_size"] - correction_size),
            rng.integers(correction_count, size=correction_size))


def _child_environment(root):
    return {**os.environ, "PYTHONPATH": str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}


def run_training(plan_path):
    """One bounded launch. Re-running a consumed plan is refused, including failures."""
    plan, _ = verify_plan(plan_path)
    output = Path(plan["output"])
    with output_lock(output):
        state = read_json(output / "state.json")
        if (state.get("status") != "planned" or state.get("attempts") != 0
                or state.get("identity_sha256") != plan["identity_sha256"]):
            raise RuntimeError("Plan already consumed; automatic retry/resume is disabled")
        if {p.name for p in output.iterdir()} - {"plan.json", "state.json", "runner.lock"}:
            raise FileExistsError("Unexpected artifacts in planned output")
        state.update(status="running", attempts=1, started_at=now())
        atomic_json(output / "state.json", state)
        root = Path(plan["identity"]["root"])
        command = [sys.executable, "-m", "valorant_lab.correction_finetune", "_train-worker", "--plan", str(Path(plan_path).resolve())]
        try:
            receipt = run_process(command, cwd=root, env=_child_environment(root), log_path=output / "training.log",
                                  timeout=plan["identity"]["recipe"]["limits"]["train_seconds"])
            state.update(receipt=receipt, finished_at=now())
            if receipt["returncode"] != 0 or receipt["timed_out"]:
                raise RuntimeError("Correction training failed or timed out; original log and checkpoints retained")
            verify_plan(plan_path)
            result = read_json(output / "training-result.json")
            if (result.get("identity_sha256") != plan["identity_sha256"]
                    or result.get("completed_updates") != plan["identity"]["recipe"]["training"]["max_updates"]
                    or result.get("ppo_updates") != 0
                    or [c["updates"] for c in result["checkpoints"]] != plan["checkpoint_updates"]):
                raise ValueError("Exit zero is insufficient: completed training evidence does not match plan")
            for row in result["checkpoints"]:
                _candidate(plan, row["path"], row["sha256"])
            state.update(status="completed", completed_updates=result["completed_updates"])
        except Exception as exc:
            state.update(status="failed", first_error=str(exc), finished_at=now())
            atomic_json(output / "state.json", state)
            raise
        atomic_json(output / "state.json", state)
        return state


def _train_worker(plan_path):
    plan, groups = verify_plan(plan_path)
    output, identity = Path(plan["output"]), plan["identity"]
    state = read_json(output / "state.json")
    if (state.get("status") != "running" or state.get("attempts") != 1
            or state.get("identity_sha256") != plan["identity_sha256"]):
        raise RuntimeError("Internal worker requires the single bounded train launcher")
    # Atomic single-use marker also protects the internal worker entry point.
    with (output / "worker-started.json").open("x", encoding="utf-8") as stream:
        json.dump({"started_at": now(), "identity_sha256": plan["identity_sha256"]}, stream)
    try:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.utils import get_schedule_fn
        from .bc_objective import behavioral_loss, make_class_weights, train_action_counts
        from .learning import save_model

        training = identity["recipe"]["training"]
        torch.set_num_threads(training["cpu_threads"])
        torch.manual_seed(training["seed"])
        model = PPO.load(identity["parent"]["path"], device=training["device"])
        torch.manual_seed(training["seed"])  # Loading the parent's setup may reset Torch's RNG.
        inherited = {name: deepcopy(getattr(model, name, None)) for name in
                     ("paired_replay_identity", "rehearsal_identity", "rehearsal_updates", "num_timesteps", "_n_updates")}
        if model.num_timesteps != 65536:
            raise ValueError("Loaded archive disagrees with the frozen 65k metadata")
        # The actor architecture/parameters and paired provenance remain intact.
        # Only the optimizer is new; no PPO rollout, loss, rehearsal or replay is run.
        model.policy.optimizer = model.policy.optimizer_class(model.policy.parameters(),
            lr=training["learning_rate"], **model.policy.optimizer_kwargs)
        model.learning_rate = training["learning_rate"]
        model.lr_schedule = get_schedule_fn(training["learning_rate"])
        datasets = {name: DemonstrationDataset(episodes) for name, episodes in groups.items()}
        all_episodes = groups["old_success"] + groups["corrections"]
        weights = make_class_weights(train_action_counts(all_episodes, contract(identity["scenario"])["action_sizes"]),
                                     "sqrt", 8., device=model.device)
        meta = deepcopy(identity["parent"]["metadata"])
        # All inherited train provenance stays visible to evaluation overlap checks.
        known = {digest(row): row for row in meta.get("episodes", [])}
        for _, m in all_episodes:
            row = {"id": m["episode_id"], "case_key": m["case_key"], "split": "train", "case_id": m.get("case_id")}
            known[digest(row)] = row
        meta.update(kind="bc-correction", created_ns=time.time_ns(), episodes=list(known.values()),
                    inherited_training_state=inherited,
                    correction_bc={"schema": SCHEMA, "identity_sha256": plan["identity_sha256"],
                        "parent_sha256": identity["parent"]["sha256"], "recipe": training,
                        "new_optimizer": True, "ppo_updates": 0, "class_balance": "sqrt", "class_weight_cap": 8.,
                        "paired_data_use": "not loaded or replayed; inherited identity retained as provenance",
                        "selection": "pending fixed-checkpoint development comparison; never loss-only"})
        checkpoints, metrics = [], []
        started = time.monotonic()
        for update in range(training["max_updates"]):
            if time.monotonic() - started >= identity["recipe"]["limits"]["train_seconds"]:
                raise TimeoutError("Bounded BC time budget exhausted before next update")
            old, correction = mixed_batch_indices(len(datasets["old_success"]), len(datasets["corrections"]), training, update)
            samples = ([datasets["old_success"][int(i)] for i in old]
                       + [datasets["corrections"][int(i)] for i in correction])
            images = torch.as_tensor(np.stack([x[0] for x in samples]), device=model.device)
            actions = torch.as_tensor(np.stack([x[1] for x in samples]), dtype=torch.int64, device=model.device)
            model.policy.set_training_mode(True)
            loss = behavioral_loss(model.policy.get_distribution(images), actions, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite BC loss; stopped before optimizer mutation")
            model.policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5, error_if_nonfinite=True)
            model.policy.optimizer.step()
            completed = update + 1
            metrics.append({"update": completed, "loss": float(loss.detach()),
                            "old_expert_samples": len(old), "correction_expert_samples": len(correction)})
            if completed in plan["checkpoint_updates"]:
                model.policy.set_training_mode(False)
                model._optimization_boundary = True
                model.correction_bc_identity = {"identity_sha256": plan["identity_sha256"], "completed_updates": completed}
                meta["correction_bc"]["completed_updates"] = completed
                path = output / "checkpoints" / f"bc-{completed:06d}.zip"
                if path.exists() or model_metadata_path(path).exists():
                    raise FileExistsError("Never overwrite a correction checkpoint")
                save_model(model, path, meta)
                checkpoints.append({"updates": completed, "path": str(path), "sha256": sha256(path),
                                    "metadata_sha256": sha256(model_metadata_path(path))})
                atomic_json(output / "progress.json", {"completed_updates": completed, "checkpoints": checkpoints,
                            "elapsed_seconds": time.monotonic() - started, "metrics": metrics})
        atomic_json(output / "training-result.json", {"identity_sha256": plan["identity_sha256"],
                    "completed_updates": training["max_updates"], "ppo_updates": 0, "checkpoints": checkpoints,
                    "inherited_training_state": inherited, "finished_at": now(), "metrics": metrics,
                    "selection": "pending gameplay comparison", "test_evaluated": False})
    except BaseException as exc:
        atomic_json(output / "first-error.json", {"time": now(), "type": type(exc).__name__,
                    "message": str(exc), "traceback": traceback.format_exc()})
        raise


def _candidate(plan, path, expected):
    candidate = _checkpoint(path, expected, plan["identity"]["scenario"])
    meta = candidate["metadata"]
    bc = meta.get("correction_bc", {})
    if (bc.get("identity_sha256") != plan["identity_sha256"]
            or bc.get("parent_sha256") != plan["identity"]["parent"]["sha256"]
            or type(bc.get("completed_updates")) is not int
            or bc.get("completed_updates") not in plan["checkpoint_updates"]
            or bc.get("ppo_updates") != 0 or meta.get("num_timesteps") != 65536
            or meta.get("optimization_boundary") is not True):
        raise ValueError("Candidate is not an exact supervised checkpoint of this frozen plan")
    candidate["updates"] = bc["completed_updates"]
    expected_path = Path(plan["output"]) / "checkpoints" / f"bc-{candidate['updates']:06d}.zip"
    if Path(candidate["path"]) != expected_path.resolve():
        raise ValueError("Candidate must be the explicitly numbered checkpoint in this plan's independent output")
    return candidate


def create_comparison(plan_path, candidates, output):
    plan, _ = verify_plan(plan_path)
    if not 1 <= len(candidates) <= MAX_CHECKPOINTS:
        raise ValueError("Specify one to four fixed candidate paths and hashes")
    checked = [_candidate(plan, path, expected) for path, expected in candidates]
    if len({row["updates"] for row in checked}) != len(checked):
        raise ValueError("Duplicate candidate update selection")
    engine_runtime = _engine_runtime_identity(Path(plan["identity"]["root"]))
    output = _new_output(output, [plan["output"], plan["identity"]["parent"]["path"]])
    comparison = {"schema": COMPARISON_SCHEMA, "created_at": now(), "plan_path": str(Path(plan_path).resolve()),
                  "plan_sha256": sha256(Path(plan_path)), "output": str(output),
                  "models": {"baseline": plan["identity"]["parent"],
                             **{f"bc-{row['updates']:06d}": row for row in checked}},
                  "engine_runtime": engine_runtime,
                  "historical_baseline": {"strict_successes": 129, "episodes": 192,
                      "role": "reference only; compare both models afresh under the same frozen conditions"},
                  "final_test": "sealed", "automatic_promotion": False}
    comparison["comparison_sha256"] = digest(comparison)
    atomic_json(output / "comparison.json", comparison)
    atomic_json(output / "state.json", {"status": "planned", "attempts": 0})
    atomic_json(output / "stages.json", list(comparison_stages(comparison, plan)))
    return comparison


def verify_comparison(path):
    path = Path(path).resolve()
    comparison = read_json(path)
    unhashed = {k: v for k, v in comparison.items() if k != "comparison_sha256"}
    if (comparison.get("schema") != COMPARISON_SCHEMA or digest(unhashed) != comparison["comparison_sha256"]
            or Path(comparison["output"]).resolve() != path.parent
            or sha256(Path(comparison["plan_path"])) != comparison["plan_sha256"]):
        raise ValueError("Frozen comparison identity changed")
    plan, _ = verify_plan(comparison["plan_path"])
    _verify_engine_runtime(comparison, plan)
    for name, item in comparison["models"].items():
        actual = (_checkpoint(item["path"], item["sha256"], plan["identity"]["scenario"], baseline=True)
                  if name == "baseline" else _candidate(plan, item["path"], item["sha256"]))
        if item != actual:
            raise ValueError("Frozen comparison model or metadata changed")
    if read_json(path.parent / "stages.json") != list(comparison_stages(comparison, plan)):
        raise ValueError("Frozen evaluation stages changed")
    return comparison, plan


def comparison_stages(comparison, plan):
    evaluation = plan["identity"]["recipe"]["evaluation"]
    output = Path(comparison["output"])
    for name, model in comparison["models"].items():
        for seed in evaluation["seed_groups"]:
            for course in sorted(COURSES):
                directory = output / name / f"dev-{seed}" / course
                scenario = plan["identity"]["evaluation_scenarios"][course]["path"]
                command = [sys.executable, "-m", "valorant_lab.cli", "evaluate", "--model", model["path"],
                    "--scenario", scenario, "--split", "dev", "--seed", str(seed),
                    "--episodes", str(evaluation["episodes"]), "--device", evaluation["device"],
                    "--cpu-threads", str(evaluation["cpu_threads"]), "--workers", str(evaluation["workers"]),
                    "--action-selection", "mode", "--history-padding", "zero", "--output", str(directory)]
                yield {"key": f"{name}/dev-{seed}/{course}", "model": name, "course": course, "seed": seed,
                       "output": str(directory), "command": command}


def _report_summary(stage, comparison, plan):
    from .experiments import summarize_gameplay
    path = Path(stage["output"]) / "report.json"
    report = read_json(path)
    evaluation = plan["identity"]["recipe"]["evaluation"]
    expected_seeds = list(range(200000 + stage["seed"], 200000 + stage["seed"] + evaluation["episodes"]))
    if (report.get("model_sha256") != comparison["models"][stage["model"]]["sha256"]
            or report.get("model_test_only") is not False or report.get("split") != "dev"
            or report.get("purpose") != "heldout_evaluation" or report.get("clock") != "lockstep"
            or report.get("scenario") != plan["identity"]["evaluation_scenarios"][stage["course"]]["scenario"]
            or report.get("history_padding") != "zero"
            or report.get("action_selection") != {"mode": "mode", "temperature": 1., "sampling_seed": 0}
            or [r.get("engine_seed") for r in report.get("episodes", [])] != expected_seeds
            or any(r.get("training_overlap") is not False or r.get("policy_sampling_seed") is not None
                   or type(r.get("success")) is not bool for r in report["episodes"])):
        raise ValueError("Gameplay report disagrees with frozen model/seed/scenario/action conditions")
    engines, traces = [], {}
    for index, record in enumerate(report["episodes"]):
        engine = record.get("engine_metadata", {})
        if (type(engine.get("revision")) is not int or engine["revision"] < 2
                or engine.get("clock") != "lockstep"
                or any(not isinstance(engine.get(k), str) or not engine[k]
                       for k in ("render_device", "render_vendor", "visual_revision"))):
            raise ValueError("Missing actual renderer/visual protocol identity; cannot claim same-condition evaluation")
        engines.append(engine)
        directory = contained(path.parent, record.get("artifact_directory", f"episode-{index:04d}"))
        trace = directory / "trace.jsonl"
        last = None
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                last = json.loads(line)
        if (not last or last.get("info") != record["final"]
                or record["final"].get("is_success") is not record["success"]):
            raise ValueError("Gameplay final result does not match its real trace evidence")
        traces[trace.relative_to(path.parent).as_posix()] = sha256(trace)
    if any(engine != engines[0] for engine in engines):
        raise ValueError("Renderer/visual protocol changed within evaluation")
    result = summarize_gameplay(path)
    if stage["course"] == "view-recovery" and any(not r["camera_quality"]["available"] for r in result["episodes"]):
        raise ValueError("Recovery evidence is incomplete; cannot substitute endpoint success")
    result["strict_successes"] = sum(
        r["camera_quality"]["goal_and_sustained_level_finish"] if stage["course"] == "view-recovery" else r["success"]
        for r in result["episodes"])
    result["raw_successes"] = sum(r["success"] for r in result["episodes"])
    result["course"] = stage["course"]
    result["report_sha256"] = sha256(path)
    result["trace_sha256"] = traces
    result["engine_metadata"] = engines[0]
    return result


def select_candidate(models):
    """Conservative development shortlist only, never a promotion or test pass."""
    baseline = models["baseline"]
    decisions = {}
    for name, result in models.items():
        if name == "baseline":
            continue
        reasons = []
        if result["strict_successes"] <= baseline["strict_successes"]:
            reasons.append("no_strict_success_improvement")
        for course in sorted(COURSES):
            if result["courses"][course] < baseline["courses"][course]:
                reasons.append("old_course_regression:" + course)
        for metric in ("no_target_shots", "killed_but_failed_episodes", "noop_fraction", "blocked_fraction"):
            if result[metric] > baseline[metric]:
                reasons.append("behavior_regression:" + metric)
        for metric in ("hits", "kills"):
            if result[metric] < baseline[metric]:
                reasons.append("behavior_regression:" + metric)
        decisions[name] = {"eligible_for_review": not reasons, "reasons": reasons}
    eligible = [name for name in decisions if decisions[name]["eligible_for_review"]]
    selected = max(eligible, key=lambda name: (models[name]["strict_successes"], models[name]["courses"]["view-recovery"],
                                              -models[name]["no_target_shots"])) if eligible else None
    return {"selected_for_review": selected, "decisions": decisions, "automatic_promotion": False,
            "test_evaluated": False, "note": "Development evidence only; correction-task success and loss never select a winner."}


def summarize_comparison(comparison_path):
    comparison, plan = verify_comparison(comparison_path)
    totals, engine = {}, None
    for stage in comparison_stages(comparison, plan):
        result = _report_summary(stage, comparison, plan)
        if engine is None:
            engine = result["engine_metadata"]
        elif engine != result["engine_metadata"]:
            raise ValueError("Baseline and candidate renderer/visual protocol identities differ")
        total = totals.setdefault(stage["model"], {"strict_successes": 0, "raw_successes": 0, "episodes": 0,
            "shots": 0, "hits": 0, "kills": 0, "steps": 0, "noop_steps": 0, "blocked_windows": 0,
            "no_target_shots": 0, "no_target_episodes": 0, "killed_but_failed_episodes": 0,
            "courses": {name: 0 for name in COURSES}, "post_kill_motion": [], "reports": []})
        for key in ("strict_successes", "raw_successes", "shots", "hits", "kills", "steps", "noop_steps", "blocked_windows",
                    "no_target_shots", "no_target_episodes", "killed_but_failed_episodes"):
            total[key] += result[key]
        total["episodes"] += len(result["episodes"])
        total["courses"][stage["course"]] += result["strict_successes"]
        total["post_kill_motion"].extend({"course": stage["course"], "engine_seed": r["engine_seed"],
            "kills": r["kills"], "movement_after_last_kill_steps": r["movement_after_last_kill_steps"]} for r in result["episodes"])
        total["reports"].append({"stage": stage["key"], "report_sha256": result["report_sha256"], "summary": result})
    for total in totals.values():
        total["noop_fraction"] = total["noop_steps"] / total["steps"]
        total["blocked_fraction"] = total["blocked_windows"] / total["steps"]
    summary = {"comparison_sha256": comparison["comparison_sha256"], "engine_metadata": engine, "models": totals,
               "engine_runtime_sha256": digest(comparison["engine_runtime"]),
               "engine_evidence_boundary": comparison["engine_runtime"]["evidence_boundary"],
               "source_to_binary_proven": comparison["engine_runtime"]["source_to_binary_proven"],
               "selection": select_candidate(totals), "definitions": {
                   "strict_success": "Engine success; recovery also requires abs(pitch)<10 degrees for >=1s and level finish",
                   "no_target_shots": "Shots in zero-enemy episodes only; not proof of all invisible-target misfire",
                   "blocked_windows": "Overlapping 40-step windows; not independent stuck events",
                   "post_kill_motion": "Observed displacement >=0.1m after last kill; not inferred intention"}}
    path = Path(comparison["output"]) / "summary.json"
    if path.exists():
        if read_json(path) != summary:
            raise ValueError("Existing comparison summary differs; preserve original evidence")
    else:
        atomic_json(path, summary)
    return summary


def run_comparison(comparison_path):
    comparison, plan = verify_comparison(comparison_path)
    output, root = Path(comparison["output"]), Path(plan["identity"]["root"])
    with output_lock(output):
        state = read_json(output / "state.json")
        if state.get("status") != "planned" or state.get("attempts") != 0:
            raise RuntimeError("Comparison already consumed; no automatic retry/resume")
        if {p.name for p in output.iterdir()} - {"comparison.json", "state.json", "stages.json", "runner.lock"}:
            raise FileExistsError("Unexpected artifacts in planned comparison output")
        state.update(status="running", attempts=1, started_at=now(), completed_stages=[])
        atomic_json(output / "state.json", state)
        started = time.monotonic()
        limits = plan["identity"]["recipe"]["limits"]
        try:
            for number, stage in enumerate(comparison_stages(comparison, plan)):
                _verify_engine_runtime(comparison, plan)
                remaining = limits["comparison_seconds"] - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Comparison total time budget exhausted")
                state["current_stage"] = stage["key"]
                atomic_json(output / "state.json", state)
                receipt = run_process(stage["command"], cwd=root, env=_child_environment(root),
                    log_path=output / f"stage-{number:03d}.log", timeout=min(remaining, limits["evaluation_seconds"]))
                atomic_json(output / f"stage-{number:03d}-receipt.json", {**receipt, "stage": stage["key"]})
                if receipt["returncode"] != 0 or receipt["timed_out"]:
                    raise RuntimeError(f"Evaluation stage failed: {stage['key']}; first log retained")
                checked = _report_summary(stage, comparison, plan)
                if "engine_metadata" not in state:
                    state["engine_metadata"] = checked["engine_metadata"]
                elif state["engine_metadata"] != checked["engine_metadata"]:
                    raise ValueError("Baseline and candidate renderer/visual protocol identities differ")
                state["completed_stages"].append(stage["key"])
            summary = summarize_comparison(comparison_path)
            state.update(status="completed", selection=summary["selection"])
        except Exception as exc:
            state.update(status="failed", first_error=str(exc), finished_at=now())
            atomic_json(output / "state.json", state)
            raise
        state.update(finished_at=now(), current_stage=None)
        atomic_json(output / "state.json", state)
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="Validate and freeze only; no Torch, training or gameplay")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    for name in ("train", "_train-worker"):
        p = commands.add_parser(name, help="Execute one previously frozen bounded plan")
        p.add_argument("--plan", required=True)
    p = commands.add_parser("compare-plan", help="Freeze paired dev evaluation; no gameplay yet")
    p.add_argument("--plan", required=True)
    p.add_argument("--candidate", action="append", required=True)
    p.add_argument("--candidate-sha256", action="append", required=True)
    p.add_argument("--output", required=True)
    for name in ("compare-run", "summarize"):
        p = commands.add_parser(name)
        p.add_argument("--comparison", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = create_plan(args.manifest, args.output)
        result = {"status": result["status"], "identity_sha256": result["identity_sha256"], "output": result["output"]}
    elif args.command == "train":
        result = run_training(args.plan)
    elif args.command == "_train-worker":
        _train_worker(args.plan)
        return 0
    elif args.command == "compare-plan":
        if len(args.candidate) != len(args.candidate_sha256):
            parser.error("Each --candidate needs one explicit --candidate-sha256 in the same order")
        result = create_comparison(args.plan, list(zip(args.candidate, args.candidate_sha256)), args.output)
        result = {"status": "planned_not_executed", "comparison_sha256": result["comparison_sha256"], "output": result["output"]}
    elif args.command == "compare-run":
        result = run_comparison(args.comparison)
    else:
        result = summarize_comparison(args.comparison)["selection"]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
