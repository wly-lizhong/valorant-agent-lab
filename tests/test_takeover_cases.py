"""Synthetic local fixtures exercise provenance/verification, never game ability."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from valorant_lab import exchange
from valorant_lab.corrections import enqueue_failure, load_case, update_case
from valorant_lab.dataset import EpisodeWriter, sha256, write_json
from valorant_lab.env import ROOT
from valorant_lab.scenario import digest, load_scenario, noop
from valorant_lab.takeover import (HISTORY_FILES, LIMITS, PREFIX_FILE, REFERENCE_FILE,
                                  create_takeover_case, load_takeover_case, select_takeover_point,
                                  verify_takeover, validate_verification_receipt)


@pytest.fixture
def config():
    return load_scenario(ROOT / "configs/lotus_route.json")


def state(config, step, *, seed=42, **changes):
    result = {"scenario": config["id"], "family": config["family"], "map": config["map"],
              "mode": config["mode"], "visual_revision": "fixed-step-visuals-v4", "seed": seed,
              "step": step, "simulation_time": step * config["action_repeat"] / config["physics_hz"],
              "position": [0., 0., 0.], "velocity": [0., 0., 0.],
              "yaw": 0., "pitch": 0., "view_yaw": 0., "view_pitch": 0., "speed": 0.,
              "accurate": True, "ammo": 25, "reserve": 50, "hp": 100., "shield": 50.,
              "reloading": False, "reload_left": 0., "equip_left": 0., "shots": 0, "hits": 0,
              "kills": 0, "moving_shots": 0, "waypoint": 0, "enemies_spawned": 1,
              "grounded": True, "crouching": False, "is_success": False, "termination_reason": "",
              "action_applied": noop(config).tolist(), "clock": "lockstep", "watchdog_releases": 0,
              "enemy_states": [{"index": 0, "exists": True, "hp": 100., "dead": False,
                                "position": [1., 0., 2.], "yaw": 0., "velocity": [0., 0., 0.], "variant": 0}]}
    result.update(changes)
    return result


def inputs(config, *, length=25):
    rows = [{"observation_frame": i, "requested_action": noop(config).tolist(),
             "info": state(config, i + 1)} for i in range(length)]
    rows[-1]["info"]["termination_reason"] = "timeout"
    frames = {i: np.full((config["height"], config["width"], 3), i, np.uint8) for i in range(length + 1)}
    return rows, frames


def make_case(tmp_path, config, *, source_type="model_rollout", takeover_step=5):
    rows, frames = inputs(config)
    path = create_takeover_case(tmp_path / "queue", config, 42, rows, frames,
                                initial_state=state(config, 0), split="train", model_hash="a" * 64,
                                takeover_step=takeover_step, source_type=source_type)
    return path, rows, frames


def replace_payload(path, name, transform):
    value = json.loads((path.parent / name).read_text(encoding="utf-8"))
    transform(value)
    write_json(path.parent / name, value)
    case = json.loads(path.read_text(encoding="utf-8"))
    case["files"][name] = sha256(path.parent / name)
    write_json(path, case)


def test_full_prefix_at_pre_action_boundary_and_four_real_frames(tmp_path, config):
    path, rows, frames = make_case(tmp_path, config)
    case = load_case(path)
    prefix = json.loads((path.parent / PREFIX_FILE).read_text(encoding="utf-8"))
    assert case["schema"] == "valorant-correction-v3"
    assert [row["step"] for row in prefix["actions"]] == list(range(5))
    assert prefix["actions"][-1]["after"] == rows[4]["info"]
    observed = dict(rows[4]["info"], clock="native_fixed_step")
    receipt = verify_takeover(path, observed, [frames[i] for i in range(2, 6)])
    assert receipt["usable"] and receipt["errors"] == []
    assert receipt["source_model_hash"] == "a" * 64
    assert receipt["case_sha256"] == sha256(path)
    assert receipt["state_metrics"]["step"]["expected"] == 5
    assert len(receipt["image_metrics"]) == 4
    assert all(x["pass"] for x in receipt["image_metrics"])


def test_prefix_uses_actual_actions_not_model_requests(tmp_path, config):
    rows, frames = inputs(config)
    for row in rows:
        row["requested_action"][0] = 1
    path = create_takeover_case(tmp_path, config, 42, rows, frames,
                               initial_state=state(config, 0), split="train", model_hash="b" * 64,
                               takeover_step=5)
    prefix = json.loads((path.parent / PREFIX_FILE).read_text(encoding="utf-8"))
    assert prefix["actions"][0]["action"][0] == 0


@pytest.mark.parametrize("field,value", [("position", [.021, 0., 0.]), ("yaw", .051),
    ("pitch", .051), ("ammo", 24), ("reload_left", .003), ("equip_left", .003),
    ("velocity", [.021, 0., 0.]), ("crouching", True), ("reserve", 49)])
def test_state_divergence_fails_but_render_evidence_is_still_recorded(tmp_path, config, field, value):
    path, rows, frames = make_case(tmp_path, config)
    observed = copy.deepcopy(rows[4]["info"])
    observed[field] = value
    receipt = verify_takeover(path, observed, [frames[i] for i in range(2, 6)])
    assert not receipt["usable"]
    assert "state." + field in receipt["errors"]
    assert len(receipt["image_metrics"]) == 4 and all(x["pass"] for x in receipt["image_metrics"])


def test_state_with_enemy_divergence_and_rgb_history_divergence_keeps_both(tmp_path, config):
    path, rows, frames = make_case(tmp_path, config)
    observed = copy.deepcopy(rows[4]["info"])
    observed["enemy_states"][0]["position"][0] += .03
    images = [frames[i].copy() for i in range(2, 6)]
    images[0][24:42, 32:64] = 255  # Small local change cannot hide in the whole-image mean.
    receipt = verify_takeover(path, observed, images)
    assert not receipt["usable"]
    assert "state.enemy_states.0.position" in receipt["errors"]
    assert "images.history-0.png" in receipt["errors"]
    assert receipt["image_metrics"][0]["max_tile_mae"] > LIMITS["rgb_max_tile_mae"]
    assert receipt["observed_state"] == observed


def test_tiny_render_and_wrapped_yaw_differences_are_measured_not_bitwise_rejected(tmp_path, config):
    path, rows, frames = make_case(tmp_path, config)
    observed = dict(rows[4]["info"], yaw=359.99, view_yaw=-.01)
    receipt = verify_takeover(path, observed, [frames[i] + 1 for i in range(2, 6)])
    assert receipt["usable"]
    assert receipt["image_metrics"][0]["mae"] == 1
    assert "cross-platform" in receipt["validation_note"]


@pytest.mark.parametrize("error", ["empty_state", "empty_images", "looser_limits", "forged_pass", "wrong_order"])
def test_saved_verification_receipt_cannot_be_an_empty_or_forged_pass(tmp_path, config, error):
    path, rows, frames = make_case(tmp_path, config)
    receipt = verify_takeover(path, rows[4]["info"], [frames[i] for i in range(2, 6)])
    validate_verification_receipt(receipt, config, 42, 5)
    if error == "empty_state": receipt["state_metrics"] = {}
    elif error == "empty_images": receipt["image_metrics"] = []
    elif error == "looser_limits": receipt["limits"]["rgb_mae"] = 255
    elif error == "forged_pass": receipt["observed_state"]["yaw"] = 20
    elif error == "wrong_order": receipt["image_metrics"] = list(reversed(receipt["image_metrics"]))
    with pytest.raises(ValueError):
        validate_verification_receipt(receipt, config, 42, 5)


@pytest.mark.parametrize("error", ["tail", "missing_initial_state", "missing_enemy_state", "missing_frame",
                                   "realtime", "irregular_timing", "dead", "terminal", "gap", "bad_model_hash"])
def test_unreliable_or_partial_sources_cannot_be_promoted(tmp_path, config, error):
    rows, frames = inputs(config)
    initial = state(config, 0)
    model_hash = "a" * 64
    if error == "tail": rows = rows[3:]
    elif error == "missing_initial_state": initial = {}
    elif error == "missing_enemy_state": rows[1]["info"].pop("enemy_states")
    elif error == "missing_frame": frames.pop(3)
    elif error == "realtime": rows[1]["info"]["clock"] = "realtime"
    elif error == "irregular_timing": rows[1]["info"]["simulation_time"] += .01
    elif error == "dead": rows[4]["info"]["hp"] = 0
    elif error == "terminal": rows[4]["info"]["termination_reason"] = "death"
    elif error == "gap": rows[1]["info"]["step"] = 3
    elif error == "bad_model_hash": model_hash = "test"
    with pytest.raises(ValueError):
        create_takeover_case(tmp_path, config, 42, rows, frames, initial_state=initial,
                             split="train", model_hash=model_hash, takeover_step=5)
    assert not list(tmp_path.glob("*/case.json"))


@pytest.mark.parametrize("split,seed", [("dev", 200042), ("validation", 100042), ("test", 300042), ("train", 200042)])
def test_heldout_origins_rejected_before_any_task_is_written(tmp_path, config, split, seed):
    rows, frames = inputs(config)
    with pytest.raises(ValueError):
        create_takeover_case(tmp_path, config, seed, rows, frames, initial_state=state(config, 0),
                             split=split, model_hash="a" * 64, takeover_step=5)
    assert not list(tmp_path.iterdir())


def test_select_first_evidenced_failure_not_terminal_end(tmp_path, config):
    rows, frames = inputs(config)
    chosen = select_takeover_point(rows, config)
    assert chosen["reason"] == "noop_stall" and chosen["takeover_step"] == 3
    path = create_takeover_case(tmp_path, config, 42, rows, frames, initial_state=state(config, 0),
                               split="train", model_hash="a" * 64)
    assert load_case(path)["takeover_step"] == 3


def test_late_combat_checks_fire_head_not_jump_head(config):
    rows, _ = inputs(config)
    for row in rows:
        row["info"]["hp"] = 90
        row["info"]["action_applied"][6] = 1
    # Continuing to fire while not jumping is not delayed combat.
    with pytest.raises(ValueError, match="No evidenced"):
        select_takeover_point(rows, config)
    for row in rows:
        row["info"]["action_applied"][6] = 0
        row["info"]["action_applied"][5] = 1
    assert select_takeover_point(rows, config)["reason"] == "late_combat"


def test_prefix_far_longer_than_legacy_failure_tail_is_complete(tmp_path, config):
    rows, frames = inputs(config, length=110)
    path = create_takeover_case(tmp_path, config, 42, rows, frames, initial_state=state(config, 0),
                               split="train", model_hash="a" * 64, takeover_step=100)
    prefix = json.loads((path.parent / PREFIX_FILE).read_text(encoding="utf-8"))
    assert len(prefix["actions"]) == 100
    assert prefix["actions"][0]["step"] == 0 and prefix["actions"][-1]["step"] == 99


def test_legacy_restart_is_readable_and_cannot_claim_takeover(tmp_path, config):
    old = enqueue_failure(tmp_path, config, 42, [{"step": 4}], np.zeros((144, 256, 3), np.uint8),
                          split="train", model_hash="legacy")
    assert load_case(old)["replay"] == "restart_from_seed"
    receipt = verify_takeover(old, {}, [])
    assert not receipt["usable"]
    case = json.loads(old.read_text(encoding="utf-8"))
    case["replay"] = "action_prefix_v1"
    write_json(old, case)
    with pytest.raises(ValueError, match="Legacy"):
        load_case(old)


@pytest.mark.parametrize("error", ["missing", "corrupt", "unsafe_path", "short_prefix", "wrong_repeat", "wrong_state", "changed_partition", "changed_model"])
def test_hashed_task_inventory_and_identity_fail_closed(tmp_path, config, error):
    path, _, _ = make_case(tmp_path, config)
    if error == "missing": (path.parent / HISTORY_FILES[0]).unlink()
    elif error == "corrupt": (path.parent / HISTORY_FILES[0]).write_bytes(b"corrupt")
    elif error == "unsafe_path":
        case = json.loads(path.read_text(encoding="utf-8")); case["prefix_file"] = "../replay-prefix.json"; write_json(path, case)
    elif error == "short_prefix": replace_payload(path, PREFIX_FILE, lambda p: p["actions"].pop(0))
    elif error == "wrong_repeat": replace_payload(path, PREFIX_FILE, lambda p: p["actions"][0].update(repeat=5))
    elif error == "wrong_state": replace_payload(path, REFERENCE_FILE, lambda p: p["state"].update(step=6))
    elif error == "changed_partition":
        case = json.loads(path.read_text(encoding="utf-8")); case["engine_seed"] = 200042; write_json(path, case)
    elif error == "changed_model":
        case = json.loads(path.read_text(encoding="utf-8")); case.update(source_model_hash="b" * 64, model_hash="b" * 64); write_json(path, case)
    with pytest.raises(ValueError):
        load_takeover_case(path)


def test_v3_bundle_roundtrip_hashes_dedup_and_preserves_local_status(tmp_path, config):
    path, _, _ = make_case(tmp_path, config)
    archive = exchange.pack(path.parent.parent, "tasks", tmp_path / "tasks.valab.zip")
    target = tmp_path / "received"
    assert exchange.unpack(archive, target, "tasks")["imported"] == 1
    received = target / path.parent.name / "case.json"
    update_case(received, status="demonstrated")
    assert exchange.unpack(archive, target, "tasks")["skipped"] == 1
    assert load_case(received)["status"] == "demonstrated"
    assert load_case(received)["files"] == load_case(path)["files"]


def test_script_test_tasks_are_local_qa_only(tmp_path, config):
    path, _, _ = make_case(tmp_path, config, source_type="script_test")
    assert load_case(path)["source_type"] == "script_test"
    with pytest.raises(ValueError, match="script_test"):
        exchange.pack(path.parent.parent, "tasks", tmp_path / "tasks.valab.zip")


def test_repeated_create_preserves_existing_case_and_evidence(tmp_path, config):
    path, _, _ = make_case(tmp_path, config)
    update_case(path, status="demonstrated")
    original = {p.name: sha256(p) for p in path.parent.iterdir()}
    again, _, _ = make_case(tmp_path, config)
    assert again == path
    assert original == {p.name: sha256(p) for p in path.parent.iterdir()}


def correction_demo(tmp_path, config):
    path, rows, frames = make_case(tmp_path, config)
    case = load_case(path)
    verification = verify_takeover(path, rows[4]["info"], [frames[i] for i in range(2, 6)])
    correction = {"case_id": case["id"], "case_sha256": sha256(path), "source_split": "train",
                  "source_engine_seed": 42, "source_scenario_hash": digest(config),
                  "source_case_key": digest([config, 42]), "source_type": "model_rollout",
                  "source_model_hash": case["source_model_hash"], "takeover_step": 5,
                  "prefix_sha256": case["files"][PREFIX_FILE],
                  "reference_sha256": case["files"][REFERENCE_FILE], "verification": verification,
                  "first_human_verification": copy.deepcopy(verification)}
    writer = EpisodeWriter(tmp_path / "demonstrations", config, 42, case_id=case["id"],
                           correction=correction, chunk_size=3)
    for i in range(7):
        writer.append(frames[i], noop(config), before=state(config, i), after=state(config, i + 1),
                      timing={}, role="agent_replay" if i < 5 else "human_correction")
    return writer.finish({"is_success": True}, accepted=True)


def test_correction_demo_bundle_preserves_provenance_and_expert_only_ranges(tmp_path, config):
    episode = correction_demo(tmp_path, config)
    archive = exchange.pack(episode.parent, "demos", tmp_path / "demos.valab.zip")
    result = exchange.unpack(archive, tmp_path / "received", "demos")
    assert result["imported"] == 1
    metadata = json.loads((tmp_path / "received" / episode.name / "episode.json").read_text(encoding="utf-8"))
    assert metadata["schema"] == "valorant-demo-v2" and metadata["expert_steps"] == 2
    assert metadata["segments"] == [{"start": 0, "end": 5, "role": "agent_replay"},
                                    {"start": 5, "end": 7, "role": "human_correction"}]
    assert metadata["correction"]["verification"]["usable"]


def test_exchange_validates_replay_only_tensor_chunk(tmp_path, config):
    episode = correction_demo(tmp_path, config)
    meta_path = episode / "episode.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    first = episode / metadata["chunks"][0]["file"]
    with np.load(first, allow_pickle=False) as values:
        frames, actions = values["frames"], values["actions"]
    actions[0, 0] = 99  # This chunk contains only agent_replay, so expert indexing cannot check it.
    np.savez_compressed(first, frames=frames, actions=actions)
    metadata["chunks"][0]["sha256"] = sha256(first)
    write_json(meta_path, metadata)
    with pytest.raises(ValueError, match="tensor"):
        exchange.pack(episode.parent, "demos", tmp_path / "demos.valab.zip")


def test_evaluation_queue_keeps_full_applied_trace_and_generates_real_four_frame_task(tmp_path, config, monkeypatch):
    from valorant_lab import evaluation
    rows, frames = inputs(config)
    model = tmp_path / "model.zip"; model.write_bytes(b"pytest model identity")
    scenario = tmp_path / "scenario.json"; write_json(scenario, config)

    class FakeEnv:
        def __init__(self, *args, **kwargs): self.step_id = 0
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def reset(self, **kwargs): return frames[0], state(config, 0)
        def step(self, action):
            row = rows[self.step_id]; self.step_id += 1
            return frames[self.step_id], 0., False, self.step_id == len(rows), row["info"]

    class FakeSelector:
        def __init__(self, *args): self.sampling_seed = 0
        def predict(self, observation): return noop(config)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda value: None))
    monkeypatch.setitem(sys.modules, "stable_baselines3", SimpleNamespace(PPO=SimpleNamespace(load=lambda *a, **k: object())))
    monkeypatch.setattr(evaluation, "ValorantEnv", FakeEnv)
    monkeypatch.setattr(evaluation, "PolicyActions", FakeSelector)
    monkeypatch.setattr(evaluation, "require_contract", lambda *a: {})
    args = SimpleNamespace(queue=tmp_path / "queue", split="train", case=None, seed=42, episodes=1,
                           cpu_threads=1, model=model, device="cpu", output=tmp_path / "evaluation",
                           scenario=scenario, realtime=False, save_frames=False, diagnostics=False)
    report = evaluation.evaluate(args)
    path = Path(report["episodes"][0]["correction_case"])
    assert load_case(path)["takeover_step"] == 3
    assert (args.output / "episode-0000/start-state.json").is_file()
    assert len((args.output / "episode-0000/trace.jsonl").read_text(encoding="utf-8").splitlines()) == len(rows)
    assert (args.output / "episode-0000/frame-000025.png").is_file()
    # Evaluation from this case must replay the prefix before selecting model action.
    args.case = path; args.queue = None; args.output = tmp_path / "continuation"
    continuation = evaluation.evaluate(args)
    assert continuation["episodes"][0]["model_continuation_start_step"] == 3
    assert continuation["episodes"][0]["takeover_verification"]["usable"]

    class DriftEnv(FakeEnv):
        def step(self, action):
            frame, reward, terminated, truncated, observed = super().step(action)
            if self.step_id == 3:
                observed = dict(observed, yaw=1.)
            return frame, reward, terminated, truncated, observed

    monkeypatch.setattr(evaluation, "ValorantEnv", DriftEnv)
    args.output = tmp_path / "failed-continuation"
    with pytest.raises(RuntimeError, match="did not verify"):
        evaluation.evaluate(args)
    evidence = args.output / "episode-0000"
    failed = json.loads((evidence / "takeover-prefix-failure.json").read_text(encoding="utf-8"))
    assert [row["observation_frame"] for row in failed["executed"]] == [0, 1, 2]
    assert failed["executed"][-1]["info"]["yaw"] == 1.
    assert all((evidence / f"takeover-observed-{i}.png").is_file() for i in range(4))
