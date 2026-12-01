"""Plan/budget/mask guards run without Torch; actual optimizer test is optional."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest

from valorant_lab import correction_finetune as cf
from valorant_lab.dataset import EpisodeWriter, DemonstrationDataset, sha256, write_json
from valorant_lab.scenario import contract, digest, load_scenario, model_metadata_path, noop


def correction_identity(config, seed):
    from valorant_lab.takeover import LIMITS, _compare_state
    value = {"case_id": "case-synthetic-mask-test", "case_sha256": "a" * 64,
             "source_split": "train", "source_engine_seed": seed,
             "source_scenario_hash": digest(config), "source_case_key": digest([config, seed]),
             "source_type": "model_rollout", "source_model_hash": "b" * 64,
             "takeover_step": 4, "prefix_sha256": "c" * 64, "reference_sha256": "d" * 64}
    state = {"scenario": config["id"], "family": config["family"], "map": config["map"],
        "mode": config["mode"], "visual_revision": "fixed-step-visuals-v4", "seed": seed,
        "step": 4, "simulation_time": 4 * config["action_repeat"] / config["physics_hz"],
        "position": [0., 0., 0.], "velocity": [0., 0., 0.], "yaw": 0., "pitch": 0.,
        "view_yaw": 0., "view_pitch": 0., "speed": 0., "accurate": True,
        "ammo": 25, "reserve": 50, "hp": 100., "shield": 50., "reloading": False,
        "reload_left": 0., "equip_left": 0., "shots": 0, "hits": 0, "kills": 0,
        "moving_shots": 0, "waypoint": 0, "enemies_spawned": 0, "grounded": True,
        "crouching": False, "is_success": False, "termination_reason": "",
        "action_applied": noop(config).tolist(), "clock": "native_fixed_step", "enemy_states": []}
    metrics, _ = _compare_state(state, state)
    images = []
    for i in range(4):
        step = 1 + i
        pixels = np.full((config["height"], config["width"], 3), 10 + step, np.uint8)
        pixels_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        images.append({"file": f"history-{i}.png", "observation_step": step, "mae": 0., "p99": 0.,
            "changed_pixel_fraction": 0., "max_tile_mae": 0., "expected_rgb_sha256": pixels_hash,
            "observed_rgb_sha256": pixels_hash, "pass": True})
    value["verification"] = {"schema": "valorant-takeover-verification-v1", "usable": True, "errors": [],
        "expected_state": state, "observed_state": deepcopy(state), "state_metrics": metrics,
        "image_metrics": images, "limits": LIMITS.copy(),
        **{key: value[key] for key in ("case_id", "case_sha256", "source_model_hash", "takeover_step",
                                      "prefix_sha256", "reference_sha256", "source_type")}}
    value["first_human_verification"] = deepcopy(value["verification"])
    return value


def write_episode(root, config, *, correction=False, split="train", seed=42):
    info = correction_identity(config, seed) if correction else None
    writer = EpisodeWriter(root, config, seed, split=split,
                           case_id=info["case_id"] if info else None, correction=info, chunk_size=2)
    for step in range(6):
        action = noop(config)
        action[6] = int(correction and step < 4)
        action[0] = int(step >= 4)
        writer.append(np.full((config["height"], config["width"], 3), 10 + step, np.uint8),
                      action, before={}, after={}, timing={},
                      role=("agent_replay" if step < 4 else "human_correction") if correction else None)
    return writer.finish({"is_success": True}, accepted=True)


def fake_checkpoint(path, config, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("data", "policy.pth", "policy.optimizer.pth"):
            archive.writestr(name, "test fixture, not a model")
    record = {"kind": "ppo", "contract": contract(config), "scenario": config, "test_only": False,
              "num_timesteps": 65536, "optimization_boundary": True, "model_sha256": sha256(path), **meta}
    write_json(model_metadata_path(path), record)
    return sha256(path)


@pytest.fixture
def recipe():
    return cf.read_json(cf.ROOT / "configs/correction-finetune-v1.json")


def runtime_fixture(root):
    """Small hash fixtures, not runnable Godot binaries or gameplay evidence."""
    project = root / "external/fake-engine"
    overlay = root / "engine/overlay"
    copied = project / "src/AgentLab"
    build = project / ".godot/mono/temp/bin/Debug"
    maps = root / "fake-maps"
    tools = root / "fake-tools"
    for path in (overlay, copied, build, maps / "maps/lotus", tools):
        path.mkdir(parents=True, exist_ok=True)
    (overlay / "AgentBridge.cs").write_text("// synthetic current overlay\n")
    (copied / "AgentBridge.cs").write_bytes((overlay / "AgentBridge.cs").read_bytes())
    (project / "project.godot").write_text('[application]\nrun/main_scene="res://Main.tscn"\n[dotnet]\nproject/assembly_name="CaValAim"\n')
    (project / "CaValAim.csproj").write_text("<Project />\n")
    (project / "Main.tscn").write_text("[gd_scene]\n")
    (build / "CaValAim.deps.json").write_text("{}")
    (build / "CaValAim.runtimeconfig.json").write_text("{}")
    (build / "CaValAim.dll").write_bytes(b"synthetic test DLL")
    for name in ("godot", "dotnet"):
        (tools / name).write_bytes(b"synthetic " + name.encode())
    lock = {"upstream": {"sha256": "f" * 64}, "assets": {"map": "lotus", "files": {}}}
    for name in ("manifest.json", "collision.json"):
        relative = "maps/lotus/" + name
        (maps / relative).write_text("{}")
        lock["assets"]["files"][relative] = sha256(maps / relative)
    write_json(root / "dependencies.lock.json", lock)
    write_json(root / "local.json", {"upstream_sha256": "f" * 64, "godot": str(tools / "godot"),
        "dotnet": str(tools / "dotnet"), "project": str(project), "maps_dir": str(maps)})
    return {"project": project, "build": build, "dll": build / "CaValAim.dll", "tools": tools,
            "overlay": overlay, "copied": copied, "maps": maps}


@pytest.fixture
def inputs(tmp_path, recipe, monkeypatch):
    root = tmp_path / "source"
    (root / "configs").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "fixture.py").write_text("# unchanged source\n")
    for name in set([recipe["scenario"], *recipe["evaluation"]["scenarios"].values()]):
        config = load_scenario(cf.ROOT / name)
        write_json(root / name, config)
    runtime = runtime_fixture(root)
    config = load_scenario(root / recipe["scenario"])
    recipe["data"] = {"old_success": "old", "corrections": "corrections"}
    old = write_episode(root / "old", config)
    correction = write_episode(root / "corrections", config, correction=True, seed=43)
    # Validation is legitimate stored data, but never enters either learning pool.
    validation = write_episode(root / "old", config, split="validation", seed=100042)
    recipe["parent"]["path"] = "models/explicit-65536.zip"
    parent = root / recipe["parent"]["path"]
    expected = fake_checkpoint(parent, config)
    monkeypatch.setattr(cf, "BASELINE_SHA256", expected)
    recipe["parent"]["sha256"] = expected
    recipe["training"].update(device="cpu", max_updates=2, eval_every=1, batch_size=4, cpu_threads=1)
    recipe["evaluation"].update(device="cpu", episodes=1, seed_groups=[144], workers=1)
    recipe["limits"].update(train_seconds=30, evaluation_seconds=10, comparison_seconds=300)
    manifest = root / "recipe.json"
    write_json(manifest, recipe)
    return {"root": root, "manifest": manifest, "recipe": recipe, "old": old, "correction": correction,
            "validation": validation, "parent": parent, "config": config, "output": tmp_path / "output", "runtime": runtime}


def make_plan(inputs):
    return cf.create_plan(inputs["manifest"], inputs["output"], root=inputs["root"])


def make_candidate(plan, updates=2):
    path = Path(plan["output"]) / "checkpoints" / f"bc-{updates:06d}.zip"
    expected = fake_checkpoint(path, plan["identity"]["scenario"], kind="bc-correction",
        correction_bc={"identity_sha256": plan["identity_sha256"],
                       "parent_sha256": plan["identity"]["parent"]["sha256"],
                       "completed_updates": updates, "ppo_updates": 0})
    return path, expected


def test_module_and_plan_path_do_not_import_torch():
    result = subprocess.run([sys.executable, "-c",
        f"import sys; sys.path.extend({sys.path!r}); import valorant_lab.correction_finetune; assert 'torch' not in sys.modules"],
        env={**os.environ, "PYTHONPATH": str(cf.ROOT / "src")}, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("fault", ["steps", "zero_steps", "too_many_checkpoints", "lr", "fraction", "seed",
                                      "test", "validation", "overlap", "missing_course", "retry", "unbounded",
                                      "parent", "wildcard", "ppo"])
def test_recipe_is_bounded_and_dev_only(recipe, fault):
    if fault == "steps": recipe["training"]["max_updates"] = 257
    elif fault == "zero_steps": recipe["training"]["max_updates"] = 0
    elif fault == "too_many_checkpoints": recipe["training"]["eval_every"] = 1
    elif fault == "lr": recipe["training"]["learning_rate"] = 3e-4
    elif fault == "fraction": recipe["training"]["correction_fraction"] = 1
    elif fault == "seed": recipe["training"]["seed"] = True
    elif fault in ("test", "validation"): recipe["evaluation"]["split"] = fault
    elif fault == "overlap": recipe["evaluation"]["seed_groups"] = [144, 145]
    elif fault == "missing_course": del recipe["evaluation"]["scenarios"]["shooting"]
    elif fault == "retry": recipe["limits"]["attempts"] = 2
    elif fault == "unbounded": recipe["limits"]["train_seconds"] = 999999
    elif fault == "parent": recipe["parent"]["sha256"] = "0" * 64
    elif fault == "wildcard": recipe["parent"]["path"] = "runs/*/latest.zip"
    elif fault == "ppo": recipe["training"]["ppo_steps"] = 100
    with pytest.raises(ValueError):
        cf.validate_manifest(recipe)


def test_recipe_default_and_fixed_update_schedule(recipe):
    cf.validate_manifest(recipe)
    assert cf.checkpoint_updates(recipe["training"]) == [64, 128]
    assert recipe["evaluation"]["seed_groups"] == [144]
    assert recipe["evaluation"]["episodes"] * len(cf.COURSES) == 64
    recipe["training"].update(max_updates=256, eval_every=128)
    recipe["evaluation"]["seed_groups"] = [144, 244, 344]
    cf.validate_manifest(recipe)
    assert cf.checkpoint_updates(recipe["training"]) == [128, 256]


@pytest.mark.parametrize("course", sorted(cf.COURSES))
def test_canonical_courses_pin_complete_repository_content(course):
    path, expected_id, expected_hash = cf.CANONICAL_COURSES[course]
    scenario = load_scenario(cf.ROOT / path)
    assert scenario["id"] == expected_id
    assert digest(scenario) == expected_hash


@pytest.mark.parametrize("fault", ["wrong_course", "duplicate", "alias", "probability", "spoofed_id"])
def test_mapped_course_names_cannot_hide_easier_or_duplicate_tasks(inputs, fault):
    recipe = inputs["recipe"]
    if fault == "wrong_course":
        recipe["evaluation"]["scenarios"]["right-engagement"] = recipe["evaluation"]["scenarios"]["route"]
    elif fault == "duplicate":
        recipe["evaluation"]["scenarios"]["shooting"] = recipe["evaluation"]["scenarios"]["left-engagement"]
    elif fault == "alias":
        original = inputs["root"] / recipe["evaluation"]["scenarios"]["right-engagement"]
        copy = inputs["root"] / "configs/right-copy.json"
        copy.write_bytes(original.read_bytes())
        recipe["evaluation"]["scenarios"]["right-engagement"] = "configs/right-copy.json"
    else:
        path = inputs["root"] / recipe["evaluation"]["scenarios"]["right-engagement"]
        scenario = load_scenario(path)
        if fault == "probability":
            scenario["enemy_probability"] = 0.
        else:
            other = load_scenario(inputs["root"] / recipe["evaluation"]["scenarios"]["route"])
            other["id"] = scenario["id"]
            scenario = other
        write_json(path, scenario)
    write_json(inputs["manifest"], recipe)
    with pytest.raises(ValueError, match="canonical"):
        make_plan(inputs)
    assert not inputs["output"].exists()


def test_shared_full_import_root_selects_disjoint_schemas_and_records_exclusions(inputs):
    combined = inputs["root"] / "combined"
    for source in (inputs["old"], inputs["correction"], inputs["validation"]):
        shutil.copytree(source, combined / source.name)
    discarded = combined / "episode-discarded"
    shutil.copytree(inputs["old"], discarded)
    meta = cf.read_json(discarded / "episode.json")
    meta["accepted"] = False
    write_json(discarded / "episode.json", meta)
    before = {str(p): sha256(p) for p in combined.rglob("*") if p.is_file()}
    inputs["recipe"]["data"] = {"old_success": "combined", "corrections": "combined"}
    write_json(inputs["manifest"], inputs["recipe"])
    plan = make_plan(inputs)
    data, selection = plan["identity"]["data"], plan["identity"]["data_selection"]
    assert len(data["old_success"]) == len(data["corrections"]) == 1
    assert {x["path"] for x in data["old_success"]}.isdisjoint(x["path"] for x in data["corrections"])
    assert data["old_success"][0]["expert_steps"] == 6 and data["corrections"][0]["expert_steps"] == 2
    for group in selection.values():
        assert group["excluded_other_train_schema"] == 1
        assert group["excluded_accepted_validation"] == 1
        assert group["excluded_unaccepted"] == 1
    assert before == {str(p): sha256(p) for p in combined.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["unknown_schema", "bad_accepted", "dev_seed"])
def test_shared_root_still_rejects_invalid_accepted_records(inputs, fault):
    combined = inputs["root"] / "combined"
    for source in (inputs["old"], inputs["correction"]):
        shutil.copytree(source, combined / source.name)
    path = combined / inputs["old"].name / "episode.json"
    meta = cf.read_json(path)
    if fault == "unknown_schema": meta["schema"] = "unknown"
    elif fault == "bad_accepted": meta["complete"] = False
    else: meta["engine_seed"] = 200043
    write_json(path, meta)
    inputs["recipe"]["data"] = {"old_success": "combined", "corrections": "combined"}
    write_json(inputs["manifest"], inputs["recipe"])
    with pytest.raises(ValueError):
        make_plan(inputs)


def test_plan_freezes_expert_mask_without_training_or_reading_validation_labels(inputs, monkeypatch):
    monkeypatch.setattr(cf, "run_process", lambda *a, **k: pytest.fail("planning must not launch anything"))
    plan = make_plan(inputs)
    assert plan["status"] == "planned_not_executed"
    data = plan["identity"]["data"]
    assert len(data["old_success"]) == len(data["corrections"]) == 1
    assert data["old_success"][0]["expert_steps"] == 6
    assert data["corrections"][0]["expert_steps"] == 2
    assert data["corrections"][0]["raw_steps"] == 6
    assert data["corrections"][0]["correction"]["prefix_sha256"] == "c" * 64
    assert set(p.name for p in inputs["output"].iterdir()) == {"plan.json", "state.json"}
    _, groups = cf.verify_plan(inputs["output"] / "plan.json")
    dataset = DemonstrationDataset(groups["corrections"])
    assert len(dataset) == 2
    observation, action = dataset[0]
    assert observation[:, 0, 0].tolist() == [11] * 3 + [12] * 3 + [13] * 3 + [14] * 3
    assert action[6] == 0  # Replay fire=1 never supplies a supervised label.


@pytest.mark.parametrize("fault", ["model", "sidecar", "source", "recipe", "mask", "chunk", "new_episode"])
def test_identity_drift_refuses_any_execution(inputs, monkeypatch, fault):
    make_plan(inputs)
    if fault == "model": inputs["parent"].write_bytes(b"changed")
    elif fault == "sidecar":
        p = model_metadata_path(inputs["parent"])
        m = cf.read_json(p); m["kind"] = "changed"; write_json(p, m)
    elif fault == "source": (inputs["root"] / "src" / "fixture.py").write_text("changed")
    elif fault == "recipe":
        m = cf.read_json(inputs["manifest"]); m["training"]["seed"] += 1; write_json(inputs["manifest"], m)
    elif fault == "mask":
        p = inputs["correction"] / "episode.json"
        m = cf.read_json(p); m["segments"][-1]["start"] = 3; write_json(p, m)
    elif fault == "chunk": (inputs["correction"] / "chunk-00000.npz").write_bytes(b"changed")
    else: write_episode(inputs["root"] / "old", inputs["config"], seed=44)
    monkeypatch.setattr(cf, "run_process", lambda *a, **k: pytest.fail("changed inputs must not start"))
    with pytest.raises(ValueError):
        cf.run_training(inputs["output"] / "plan.json")


def test_no_original_or_nonempty_output_can_be_overwritten(inputs):
    before = sha256(inputs["parent"])
    with pytest.raises(ValueError, match="overlaps"):
        cf.create_plan(inputs["manifest"], inputs["root"] / "old" / "output", root=inputs["root"])
    make_plan(inputs)
    with pytest.raises(FileExistsError):
        make_plan(inputs)
    assert sha256(inputs["parent"]) == before


def test_sampling_exact_mixture_and_update_limit(inputs):
    training = inputs["recipe"]["training"]
    old, correction = cf.mixed_batch_indices(6, 2, training, 0)
    assert len(old) == 3 and len(correction) == 1
    assert all(0 <= int(x) < 2 for x in correction)
    a, b = cf.mixed_batch_indices(6, 2, training, 0)
    assert np.array_equal(old, a) and np.array_equal(correction, b)
    with pytest.raises(ValueError, match="update"):
        cf.mixed_batch_indices(6, 2, training, training["max_updates"])


@pytest.mark.parametrize("returncode,timed_out", [(7, False), (-1, True), (0, False)])
def test_failed_timeout_or_missing_completion_is_never_success_and_never_retried(inputs, monkeypatch, returncode, timed_out):
    make_plan(inputs)
    calls = []
    def failed(command, **kwargs):
        calls.append(command)
        kwargs["log_path"].write_text("first actual error retained")
        assert kwargs["timeout"] == 30
        return {"returncode": returncode, "timed_out": timed_out, "elapsed_seconds": .01}
    monkeypatch.setattr(cf, "run_process", failed)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        cf.run_training(inputs["output"] / "plan.json")
    state = cf.read_json(inputs["output"] / "state.json")
    assert state["status"] == "failed" and state["attempts"] == 1
    with pytest.raises(RuntimeError, match="already consumed"):
        cf.run_training(inputs["output"] / "plan.json")
    assert len(calls) == 1
    assert (inputs["output"] / "training.log").read_text() == "first actual error retained"


def test_internal_worker_cannot_bypass_bounded_launcher(inputs):
    make_plan(inputs)
    with pytest.raises(RuntimeError, match="bounded train launcher"):
        cf._train_worker(inputs["output"] / "plan.json")
    assert not (inputs["output"] / "worker-started.json").exists()


def test_comparison_has_same_dev_conditions_no_queue_no_test(inputs, tmp_path):
    plan = make_plan(inputs)
    candidate = make_candidate(plan)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [candidate], tmp_path / "comparison")
    stages = list(cf.comparison_stages(comparison, plan))
    assert len(stages) == 16
    assert {s["course"] for s in stages} == cf.COURSES
    for i in range(8):
        left, right = stages[i], stages[i + 8]
        for flag in ("--scenario", "--seed", "--split", "--episodes", "--workers", "--device", "--action-selection", "--history-padding"):
            assert left["command"][left["command"].index(flag) + 1] == right["command"][right["command"].index(flag) + 1]
        assert "--case" not in left["command"] and "--queue" not in left["command"]
        assert left["command"][left["command"].index("--split") + 1] == "dev"
    cf.verify_comparison(tmp_path / "comparison" / "comparison.json")
    runtime = comparison["engine_runtime"]
    assert runtime["tools"]["godot"]["sha256"] == sha256(inputs["runtime"]["tools"] / "godot")
    assert ".godot/mono/temp/bin/Debug/CaValAim.dll" in runtime["project_files"]
    assert not runtime["source_to_binary_proven"]


@pytest.mark.parametrize("fault", ["missing_runtime", "missing_dll", "old_overlay", "stale_dll"])
def test_offline_plan_can_exist_but_comparison_requires_current_compiled_engine(inputs, tmp_path, fault):
    if fault == "missing_runtime": (inputs["root"] / "local.json").unlink()
    elif fault == "missing_dll": inputs["runtime"]["dll"].unlink()
    elif fault == "old_overlay": (inputs["runtime"]["copied"] / "AgentBridge.cs").write_text("old overlay")
    else: os.utime(inputs["runtime"]["dll"], (time.time() - 100, time.time() - 100))
    plan = make_plan(inputs)
    assert plan["status"] == "planned_not_executed"
    with pytest.raises(ValueError, match="runtime|compiled|overlay"):
        cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    assert not (tmp_path / "comparison").exists()


@pytest.mark.parametrize("target", ["dll", "godot", "scene", "deps"])
def test_frozen_actual_engine_file_changes_refuse_comparison_before_launch(inputs, tmp_path, monkeypatch, target):
    plan = make_plan(inputs)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    path = {"dll": inputs["runtime"]["dll"], "godot": inputs["runtime"]["tools"] / "godot",
            "scene": inputs["runtime"]["project"] / "Main.tscn",
            "deps": inputs["runtime"]["build"] / "CaValAim.deps.json"}[target]
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(cf, "run_process", lambda *a, **k: pytest.fail("Changed external runtime must not launch"))
    with pytest.raises(ValueError, match="actual engine"):
        cf.run_comparison(Path(comparison["output"]) / "comparison.json")


def write_report(stage, comparison, plan, *, recovery_pitch=0., count=20):
    directory = Path(stage["output"])
    episode = directory / "episode-0000"
    episode.mkdir(parents=True)
    scenario = plan["identity"]["evaluation_scenarios"][stage["course"]]["scenario"]
    final = {"is_success": True, "shots": 0, "hits": 0, "kills": 0, "enemies_spawned": 0,
             "position": [0, 0, 0], "view_pitch": recovery_pitch}
    rows = [{"requested_action": noop(scenario).tolist(), "info": final} for _ in range(count)]
    (episode / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = {"model_sha256": comparison["models"][stage["model"]]["sha256"],
        "model_test_only": False, "split": "dev", "purpose": "heldout_evaluation", "clock": "lockstep",
        "scenario": scenario, "history_padding": "zero", "success_rate": 1.,
        "action_selection": {"mode": "mode", "temperature": 1., "sampling_seed": 0},
        "episodes": [{"engine_seed": 200000 + stage["seed"], "success": True, "final": final,
                       "engine_metadata": {"revision": 2, "clock": "lockstep", "render_device": "synthetic",
                                           "render_vendor": "synthetic", "visual_revision": "test-only"},
                       "policy_sampling_seed": None, "training_overlap": False}]}
    write_json(directory / "report.json", report)
    return directory / "report.json"


@pytest.mark.parametrize("pitch,steps,expected", [(0., 20, 1), (0., 19, 0), (10., 20, 0), (24., 20, 0)])
def test_recovery_requires_exact_joint_metric_not_just_endpoint(inputs, tmp_path, pitch, steps, expected):
    plan = make_plan(inputs)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    stage = next(s for s in cf.comparison_stages(comparison, plan) if s["course"] == "view-recovery")
    write_report(stage, comparison, plan, recovery_pitch=pitch, count=steps)
    result = cf._report_summary(stage, comparison, plan)
    assert result["raw_successes"] == 1
    assert result["strict_successes"] == expected


@pytest.mark.parametrize("fault", ["model", "seed", "split", "scenario", "history", "overlap", "engine", "trace"])
def test_report_identity_is_verified(inputs, tmp_path, fault):
    plan = make_plan(inputs)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    stage = next(iter(cf.comparison_stages(comparison, plan)))
    path = write_report(stage, comparison, plan)
    report = cf.read_json(path)
    if fault == "model": report["model_sha256"] = "0" * 64
    elif fault == "seed": report["episodes"][0]["engine_seed"] += 1
    elif fault == "split": report["split"] = "train"
    elif fault == "scenario": report["scenario"]["start_pitch"] = 66
    elif fault == "history": report["history_padding"] = "repeat-first"
    elif fault == "overlap": report["episodes"][0]["training_overlap"] = True
    elif fault == "engine": report["episodes"][0]["engine_metadata"] = {}
    else: report["episodes"][0]["final"]["shots"] = 8
    write_json(path, report)
    with pytest.raises(ValueError):
        cf._report_summary(stage, comparison, plan)


def selection_result(successes):
    return {"strict_successes": successes, "courses": {course: 3 for course in cf.COURSES},
            "hits": 9, "kills": 8, "no_target_shots": 10, "killed_but_failed_episodes": 1,
            "noop_fraction": .4, "blocked_fraction": .1}


def test_selection_refuses_course_or_behavior_regression_and_never_uses_loss():
    baseline = selection_result(24)
    candidate = selection_result(25)
    candidate["courses"]["view-recovery"] = 4
    models = {"baseline": baseline, "candidate": candidate}
    assert cf.select_candidate(models)["selected_for_review"] == "candidate"
    candidate["courses"]["shooting"] = 2
    candidate["loss"] = 0.
    selection = cf.select_candidate(models)
    assert selection["selected_for_review"] is None
    assert "old_course_regression:shooting" in selection["decisions"]["candidate"]["reasons"]
    candidate["courses"]["shooting"] = 3
    candidate["no_target_shots"] = 11
    assert cf.select_candidate(models)["selected_for_review"] is None
    assert not selection["automatic_promotion"] and not selection["test_evaluated"]


@pytest.mark.parametrize("different_renderer", [False, True])
def test_comparison_orchestration_verifies_and_deduplicates_real_report_shapes(inputs, tmp_path, monkeypatch, different_renderer):
    plan = make_plan(inputs)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    stages = list(cf.comparison_stages(comparison, plan))
    calls = []
    def synthetic_process(command, **kwargs):
        stage = stages[len(calls)]
        calls.append(command)
        assert command == stage["command"]
        assert 0 < kwargs["timeout"] <= 10
        path = write_report(stage, comparison, plan)
        if different_renderer and stage["model"] != "baseline":
            report = cf.read_json(path)
            report["episodes"][0]["engine_metadata"]["render_device"] = "another-device"
            write_json(path, report)
        kwargs["log_path"].write_text("Synthetic report-shape test; no engine was launched")
        return {"returncode": 0, "timed_out": False, "elapsed_seconds": .01}
    monkeypatch.setattr(cf, "run_process", synthetic_process)
    path = tmp_path / "comparison" / "comparison.json"
    if different_renderer:
        with pytest.raises(ValueError, match="identities differ"):
            cf.run_comparison(path)
        assert not (path.parent / "summary.json").exists()
        assert cf.read_json(path.parent / "state.json")["status"] == "failed"
        assert len(calls) == 9
    else:
        state = cf.run_comparison(path)
        assert state["status"] == "completed" and len(state["completed_stages"]) == 16
        summary = cf.summarize_comparison(path)
        assert cf.summarize_comparison(path) == summary
        assert summary["models"]["baseline"]["episodes"] == 8
        assert summary["models"]["baseline"]["strict_successes"] == 8
        assert summary["selection"]["selected_for_review"] is None
        assert summary["models"]["baseline"]["noop_fraction"] == 1
        assert len(summary["models"]["baseline"]["post_kill_motion"]) == 8
    with pytest.raises(RuntimeError, match="already consumed"):
        cf.run_comparison(path)


def test_runtime_is_verified_again_before_every_evaluation_stage(inputs, tmp_path, monkeypatch):
    plan = make_plan(inputs)
    comparison = cf.create_comparison(inputs["output"] / "plan.json", [make_candidate(plan)], tmp_path / "comparison")
    stage = next(iter(cf.comparison_stages(comparison, plan)))
    calls = []
    def first_then_change(command, **kwargs):
        calls.append(command)
        write_report(stage, comparison, plan)
        inputs["runtime"]["dll"].write_bytes(b"changed after first evaluation")
        return {"returncode": 0, "timed_out": False, "elapsed_seconds": .01}
    monkeypatch.setattr(cf, "run_process", first_then_change)
    path = tmp_path / "comparison/comparison.json"
    with pytest.raises(ValueError, match="actual engine"):
        cf.run_comparison(path)
    assert len(calls) == 1
    state = cf.read_json(path.parent / "state.json")
    assert state["status"] == "failed" and len(state["completed_stages"]) == 1


def test_synthetic_cpu_updates_preserve_parent_and_paired_identity_without_ppo(inputs, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from valorant_lab.learning import OfflineSpaces, policy_kwargs, save_model
    torch.set_num_threads(1)
    config = inputs["config"]
    model = PPO("CnnPolicy", OfflineSpaces(config), n_steps=2, batch_size=2,
                policy_kwargs=policy_kwargs("normalized"), device="cpu", seed=42)
    model.num_timesteps = 65536
    model._n_updates = 17
    model._optimization_boundary = True
    model.paired_replay_identity = {"fixture": "original-70-frame-bank", "frames": 70}
    model.rehearsal_identity = {"fixture": "old recipe"}
    model.rehearsal_updates = 512
    save_model(model, inputs["parent"], {"kind": "ppo", "contract": contract(config), "scenario": config,
               "test_only": False, "episodes": []})
    parent_hash = sha256(inputs["parent"])
    monkeypatch.setattr(cf, "BASELINE_SHA256", parent_hash)
    inputs["recipe"]["parent"]["sha256"] = parent_hash
    write_json(inputs["manifest"], inputs["recipe"])
    before = {key: value.clone() for key, value in model.policy.state_dict().items()}
    plan = make_plan(inputs)
    state = cf.read_json(inputs["output"] / "state.json")
    state.update(status="running", attempts=1)
    write_json(inputs["output"] / "state.json", state)
    monkeypatch.setattr(PPO, "train", lambda *a, **k: pytest.fail("must never run PPO.train"))
    monkeypatch.setattr(PPO, "learn", lambda *a, **k: pytest.fail("must never run PPO.learn"))
    cf._train_worker(inputs["output"] / "plan.json")
    result = cf.read_json(inputs["output"] / "training-result.json")
    assert result["completed_updates"] == 2 and result["ppo_updates"] == 0
    assert [c["updates"] for c in result["checkpoints"]] == [1, 2]
    assert sha256(inputs["parent"]) == parent_hash
    candidate = PPO.load(result["checkpoints"][-1]["path"], device="cpu")
    assert candidate.num_timesteps == 65536 and candidate._n_updates == 17
    assert candidate.rehearsal_updates == 512
    assert candidate.paired_replay_identity == model.paired_replay_identity
    assert not hasattr(candidate, "_paired_replay_bank")
    assert any(not torch.equal(before[key], value) for key, value in candidate.policy.state_dict().items())
    optimizer_steps = [int(value["step"]) for value in candidate.policy.optimizer.state.values() if "step" in value]
    assert optimizer_steps and set(optimizer_steps) == {2}
    for row in result["checkpoints"]:
        cf._candidate(plan, row["path"], row["sha256"])
    with pytest.raises(FileExistsError):
        cf._train_worker(inputs["output"] / "plan.json")
    model.get_env().close()
