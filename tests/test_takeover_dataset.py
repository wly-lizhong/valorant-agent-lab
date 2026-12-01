"""Replay is context, never an expert target; handoff keeps real local history."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from valorant_lab.dataset import (EpisodeWriter, DemonstrationDataset, SCHEMA, TAKEOVER_SCHEMA,
    expert_sample_indices, expert_sample_mask, load_episodes, read_demonstration_chunk,
    sha256, validate_episode_supervision, write_json)
from valorant_lab.scenario import digest, load_scenario, noop, action_sizes


@pytest.fixture
def config():
    config = load_scenario(Path(__file__).parents[1] / "configs/lotus_movement_combat.json")
    config.update(width=64, height=64)
    return config


def correction_identity(config, seed=42, *, takeover_step=5, source_type="model_rollout"):
    from valorant_lab.takeover import LIMITS, _compare_state
    identity = {"case_id": "case-" + str(seed), "case_sha256": "a" * 64,
        "source_split": "train", "source_engine_seed": seed,
        "source_scenario_hash": digest(config), "source_case_key": digest([config, seed]),
        "source_type": source_type, "source_model_hash": "b" * 64,
        "takeover_step": takeover_step, "prefix_sha256": "c" * 64,
        "reference_sha256": "d" * 64,
        "events": [{"phase": "handoff", "step": takeover_step, "simulation_steps": 0}]}
    verification = {key: identity[key] for key in ("case_id", "case_sha256", "source_model_hash",
        "source_type", "takeover_step", "prefix_sha256", "reference_sha256")}
    state = {"scenario": config["id"], "family": config["family"], "map": config["map"],
        "mode": config["mode"], "visual_revision": "fixed-step-visuals-v4", "seed": seed,
        "step": takeover_step, "simulation_time": takeover_step * config["action_repeat"] / config["physics_hz"],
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
        step = takeover_step - 3 + i
        pixels = np.full((config["height"], config["width"], 3), 10 + step, dtype=np.uint8)
        pixels_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        images.append({"file": f"history-{i}.png", "observation_step": step,
            "mae": 0., "p99": 0., "changed_pixel_fraction": 0., "max_tile_mae": 0.,
            "expected_rgb_sha256": pixels_hash, "observed_rgb_sha256": pixels_hash, "pass": True})
    verification.update(schema="valorant-takeover-verification-v1", usable=True, errors=[],
        expected_state=state, observed_state=deepcopy(state), state_metrics=metrics,
        image_metrics=images, limits=LIMITS.copy())
    identity["verification"] = verification
    identity["first_human_verification"] = deepcopy(verification)
    return identity


def record(root, config, *, seed=42, human_steps=4, handoff_steps=0, correction=None,
           successful=True, complete=True, issue=None, accepted=True, source="human"):
    identity = correction_identity(config, seed) if correction is None else correction
    writer = EpisodeWriter(root, config, seed, source=source, case_id=identity["case_id"],
                           correction=identity, chunk_size=2)
    roles = (["agent_replay"] * identity["takeover_step"] + ["handoff"] * handoff_steps
             + ["human_correction"] * human_steps)
    for i, role in enumerate(roles):
        frame = np.full((64, 64, 3), 10 + i, dtype=np.uint8)
        action = noop(config)
        action[0] = 2 if role == "human_correction" else 1
        action[6] = int(role == "human_correction")
        writer.append(frame, action, role=role, before={"frame": i}, after={}, timing={})
    if issue:
        writer.issue(issue)
    writer.finish({"is_success": successful}, complete=complete, accepted=accepted)
    return writer


def legacy(root, config, *, seed=43, split="train", count=3):
    writer = EpisodeWriter(root, config, seed, split=split, chunk_size=2)
    for i in range(count):
        action = noop(config)
        if i >= 1:
            action[0] = 1
        writer.append(np.full((64, 64, 3), 90 + i, np.uint8), action, before={}, after={}, timing={})
    writer.finish({"is_success": True}, accepted=True)
    return writer


def test_replay_only_supplies_real_local_history(tmp_path, config):
    writer = record(tmp_path, config)
    episodes = load_episodes(tmp_path, config)
    before = {p: sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    meta = episodes[0][1]
    first_human = 5
    assert meta["schema"] == TAKEOVER_SCHEMA and meta["expert_steps"] == 4
    assert meta["steps"] == first_human + 4
    assert expert_sample_mask(meta).tolist() == [False] * first_human + [True] * 4
    assert expert_sample_indices(episodes).tolist() == list(range(first_human, first_human + 4))
    dataset = DemonstrationDataset(episodes)
    assert len(dataset) == 4 and dataset.raw_count == first_human + 4
    assert dataset.raw_indices.tolist() == list(range(first_human, first_human + 4))
    for i in range(4):
        image, action = dataset[i]
        assert image[::3, 0, 0].tolist() == list(range(10 + first_human + i - 3, 11 + first_human + i))
        assert action[0] == 2 and action[6] == 1
    raw_image, raw_action = dataset.raw_sample(0)
    assert raw_image[::3, 0, 0].tolist() == [0, 0, 0, 10]
    assert raw_action[0] == 1 and raw_action[6] == 0
    raw_labels = np.concatenate([read_demonstration_chunk(writer.directory, meta, i)[1]
                                 for i in range(len(meta["chunks"]))])
    assert len(raw_labels) == meta["steps"] and (raw_labels[:first_human, 0] == 1).all()
    assert before == {p: sha256(p) for p in before}
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_handoff_actions_remain_raw_evidence_and_never_become_supervised(tmp_path, config):
    writer = record(tmp_path, config, handoff_steps=2)
    assert not writer.manifest["accepted"]
    assert "handoff_advanced_simulation" in writer.manifest["quality_issues"]
    assert not expert_sample_mask(writer.manifest).any()
    dataset = DemonstrationDataset([(writer.directory, writer.manifest)])
    assert len(dataset) == 0 and dataset.raw_count == 11
    assert dataset.raw_sample(5)[1][0] == 1
    assert load_episodes(tmp_path, config) == []


def test_legacy_and_takeover_have_explicit_independent_index_spaces(tmp_path, config):
    first = legacy(tmp_path, config)
    second = record(tmp_path, config)
    third = legacy(tmp_path, config, seed=44, count=2)
    episodes = [(w.directory, w.manifest) for w in (first, second, third)]
    assert first.manifest["schema"] == SCHEMA and "segments" not in first.manifest
    assert expert_sample_indices(episodes).tolist() == [0, 1, 2, 8, 9, 10, 11, 12, 13]
    dataset = DemonstrationDataset(episodes)
    assert len(dataset) == 9
    assert dataset[3][0][::3, 0, 0].tolist() == [12, 13, 14, 15]
    assert dataset[7][0][::3, 0, 0].tolist() == [0, 0, 0, 90]


@pytest.mark.parametrize("changes", [
    {"successful": False}, {"complete": False}, {"issue": "focus_lost"},
    {"accepted": False}, {"human_steps": 0}])
def test_failed_aborted_and_prefix_only_records_are_kept_but_never_supervised(tmp_path, config, changes):
    writer = record(tmp_path, config, **changes)
    assert not writer.manifest["accepted"]
    assert writer.directory.is_dir() and writer.manifest["chunks"]
    assert load_episodes(tmp_path, config) == []
    dataset = DemonstrationDataset([(writer.directory, writer.manifest)])
    assert len(dataset) == 0 and dataset.raw_count >= 5
    assert dataset.raw_sample(0)[1][0] == 1


@pytest.mark.parametrize("verification", [None, {"usable": False, "errors": ["state_mismatch"]}])
def test_unreproduced_takeover_retains_v2_evidence_without_expert_access(tmp_path, config, verification):
    identity = correction_identity(config)
    identity["verification"] = verification
    writer = record(tmp_path, config, correction=identity)
    assert writer.manifest["schema"] == TAKEOVER_SCHEMA
    assert not writer.manifest["accepted"]
    assert "takeover_not_verified" in writer.manifest["quality_issues"]
    assert not expert_sample_mask(writer.manifest).any()


@pytest.mark.parametrize("split,seed", [("validation", 100042), ("dev", 200042), ("test", 300042)])
def test_original_evaluation_source_cannot_be_relabelled_train(tmp_path, config, split, seed):
    identity = correction_identity(config)
    identity.update(source_split=split, source_engine_seed=seed)
    with pytest.raises(ValueError, match="original training source"):
        record(tmp_path, config, correction=identity)
    assert not list(tmp_path.iterdir())
    identity["source_split"] = "train"
    with pytest.raises(ValueError, match="Seed partition"):
        record(tmp_path, config, correction=identity)


@pytest.mark.parametrize("key,value", [("source_engine_seed", 43), ("source_scenario_hash", "e" * 64),
    ("source_case_key", "f" * 64), ("takeover_step", 2), ("prefix_sha256", "invalid")])
def test_changed_source_identity_or_missing_real_context_is_rejected(tmp_path, config, key, value):
    identity = correction_identity(config)
    identity[key] = value
    with pytest.raises(ValueError):
        record(tmp_path, config, correction=identity)
    assert not list(tmp_path.iterdir())


def test_script_test_is_never_promoted_into_takeover_experts(tmp_path, config):
    identity = correction_identity(config, source_type="script_test")
    with pytest.raises(ValueError, match="Script test"):
        record(tmp_path, config, correction=identity)
    writer = record(tmp_path, config, correction=identity, source="script_test")
    assert not writer.manifest["accepted"] and not expert_sample_mask(writer.manifest).any()
    assert load_episodes(tmp_path, config, allow_test_data=True) == []
    writer.manifest["accepted"] = True
    write_json(writer.directory / "episode.json", writer.manifest)
    with pytest.raises(ValueError, match="script_test"):
        load_episodes(tmp_path, config, allow_test_data=True)


@pytest.mark.parametrize("tamper", ["gap", "overlap", "role", "count", "downgrade", "receipt", "boundary"])
def test_accepted_metadata_cannot_silently_change_supervision(tmp_path, config, tamper):
    writer = record(tmp_path, config)
    meta = deepcopy(writer.manifest)
    if tamper == "gap": meta["segments"][1]["start"] += 1
    if tamper == "overlap": meta["segments"][1]["start"] -= 1
    if tamper == "role": meta["segments"][0]["role"] = "human_correction"
    if tamper == "count": meta["expert_steps"] += 1
    if tamper == "downgrade": meta["schema"] = SCHEMA
    if tamper == "receipt": meta["correction"]["verification"]["prefix_sha256"] = "e" * 64
    if tamper == "boundary":
        meta["segments"][0]["end"] -= 1
        meta["segments"][1]["start"] -= 1
        meta["expert_steps"] += 1
    write_json(writer.directory / "episode.json", meta)
    with pytest.raises(ValueError):
        load_episodes(tmp_path, config)
    with pytest.raises(ValueError):
        DemonstrationDataset([(writer.directory, meta)])


def test_actual_raw_history_is_bound_to_receipt_even_with_updated_chunk_hash(tmp_path, config):
    writer = record(tmp_path, config)
    meta = deepcopy(writer.manifest)
    # Step 2 is part of the four real local observations seen at takeover.
    chunk = meta["chunks"][1]
    path = writer.directory / chunk["file"]
    with np.load(path, allow_pickle=False) as payload:
        frames, actions = payload["frames"], payload["actions"]
    frames[0] = frames[1]  # Simulate padding/replacing an earlier actual frame.
    np.savez_compressed(path, frames=frames, actions=actions)
    chunk["sha256"] = sha256(path)
    write_json(writer.directory / "episode.json", meta)
    with pytest.raises(ValueError, match="verified RGB receipt"):
        load_episodes(tmp_path, config)
    with pytest.raises(ValueError, match="verified RGB receipt"):
        DemonstrationDataset([(writer.directory, meta)])[0]


def test_handoff_and_first_human_receipts_are_both_required(tmp_path, config):
    identity = correction_identity(config)
    identity.pop("first_human_verification")
    writer = record(tmp_path, config, correction=identity)
    assert not writer.manifest["accepted"]
    assert "takeover_not_verified" in writer.manifest["quality_issues"]


def test_raw_history_binds_first_human_receipt_not_the_pre_handoff_render(tmp_path, config):
    identity = correction_identity(config)
    # A separately verified pre-handoff render can differ within the allowed
    # tolerance. Only the first-human receipt identifies the archived RGB.
    for i, item in enumerate(identity["verification"]["image_metrics"]):
        altered = np.full((64, 64, 3), 11 + identity["takeover_step"] - 3 + i, np.uint8)
        item.update(observed_rgb_sha256=hashlib.sha256(altered.tobytes()).hexdigest(),
                    mae=1., p99=1., max_tile_mae=1.)
    writer = record(tmp_path, config, correction=identity)
    assert writer.manifest["accepted"]
    assert len(load_episodes(tmp_path, config)) == 1
    assert DemonstrationDataset([(writer.directory, writer.manifest)])[0][0][::3, 0, 0].tolist() == [12, 13, 14, 15]


@pytest.mark.parametrize("field,value", [("state_metrics", {}), ("image_metrics", []), ("limits", {})])
def test_empty_success_receipt_is_not_accepted(tmp_path, config, field, value):
    identity = correction_identity(config)
    identity["verification"][field] = value
    writer = record(tmp_path, config, correction=identity)
    assert not writer.manifest["accepted"]
    assert "takeover_not_verified" in writer.manifest["quality_issues"]


def test_writer_requires_explicit_roles_and_never_creates_a_fake_handoff_step(tmp_path, config):
    identity = correction_identity(config)
    writer = EpisodeWriter(tmp_path, config, 42, case_id=identity["case_id"], correction=identity)
    frame = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="explicit"):
        writer.append(frame, noop(config), before={}, after={}, timing={})
    with pytest.raises(ValueError, match="boundary"):
        writer.append(frame, noop(config), role="human_correction", before={}, after={}, timing={})
    writer.finish({"is_success": False}, accepted=False, complete=False)
    assert writer.manifest["steps"] == 0 and writer.manifest["segments"] == []
    assert writer.manifest["correction"]["events"][0]["simulation_steps"] == 0


def test_reset_and_retention_indexing_never_rebase_takeover_context(tmp_path, config):
    from valorant_lab.rehearsal_sampling import reset_prefix_examples
    from valorant_lab.retention import protected_training_indices
    ordinary_config = {**config, "id": "ordinary-retention"}
    ordinary = legacy(tmp_path, ordinary_config)
    takeover = record(tmp_path, config)
    episodes = [(w.directory, w.manifest) for w in (ordinary, takeover)]
    selected = np.arange(1, 7)
    assert reset_prefix_examples(episodes, selected).tolist() == [[1, 1], [2, 2]]
    assert protected_training_indices(episodes, selected, [ordinary_config["id"]]).tolist() == [3, 4, 5, 6]
    assert protected_training_indices(episodes, selected, [config["id"]]).tolist() == [1, 2]


def test_legacy_diagnostics_fail_before_raw_index_aliasing(tmp_path, config):
    from valorant_lab.bc_diagnostics import require_legacy_diagnostic_episodes
    writer = record(tmp_path, config)
    with pytest.raises(ValueError, match="expert-ordinal"):
        require_legacy_diagnostic_episodes([(writer.directory, writer.manifest)])


def test_cached_stream_batches_counts_and_fingerprints_use_only_experts(tmp_path, config):
    torch = pytest.importorskip("torch")
    from valorant_lab.bc_data import CachedDemonstrations, cache_bytes, make_bc_batches, training_sample_indices
    from valorant_lab.bc_checkpoint import dataset_fingerprint
    from valorant_lab.bc_objective import train_action_counts
    takeover = record(tmp_path, config)
    ordinary = legacy(tmp_path, config)
    validation = legacy(tmp_path, config, split="validation", seed=100043)
    episodes = [(w.directory, w.manifest) for w in (takeover, ordinary, validation)]
    train = episodes[:2]
    indices, report = training_sample_indices(episodes, "skip")
    assert indices.tolist() == [0, 1, 2, 3, 5, 6]
    assert report["excluded_nonexpert_steps"] == 5
    kept, _ = training_sample_indices(episodes, "keep")
    assert kept is None
    reference = DemonstrationDataset(train)
    cached = CachedDemonstrations(train)
    images, actions = cached.batch(np.arange(len(cached)))
    assert len(cached) == 7 and cached.raw_count == 12
    assert cached.correction_samples.tolist() == [True] * 4 + [False] * 3
    for i in range(len(cached)):
        x, y = reference[i]
        assert np.array_equal(images[i].numpy(), x) and np.array_equal(actions[i].numpy(), y)
    assert sum(t.numel() * t.element_size() for t in (cached.frames, cached.actions, cached.histories)) == cache_bytes(train)
    counts = train_action_counts(episodes, action_sizes(config))
    assert counts[0].tolist() == [1, 2, 4] and counts[6].tolist() == [3, 4]
    selected_counts = train_action_counts(episodes, action_sizes(config), indices)
    assert selected_counts[0].tolist() == [0, 2, 4]
    observed = []
    for mode in ("stream", "cpu"):
        all_loader, _, all_info = make_bc_batches(episodes, device="cpu", batch_size=8,
            mode=mode, budget_mib=16)
        all_labels = torch.cat([y for _, y in all_loader])
        assert all_info["training_steps"] == 7 and int(all_labels[:, 6].sum()) == 4
        assert (all_labels[:, 0] == 1).sum() == 2  # Only ordinary human movement; no replay targets.
        loader, val_loader, info = make_bc_batches(episodes, device="cpu", batch_size=2,
            mode=mode, budget_mib=16, train_indices=indices)
        torch.manual_seed(42)
        observed.append(list(loader) + list(val_loader))
        assert info["training_steps"] == 6 and info["original_training_steps"] == 7
        assert info["raw_training_steps"] == 12 and info["excluded_nonexpert_steps"] == 5
    for a, b in zip(*observed):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
    original = dataset_fingerprint(episodes)
    modified = deepcopy(episodes)
    modified[0][1]["segments"][0]["end"] -= 1
    assert dataset_fingerprint(modified) != original
    modified = deepcopy(episodes)
    modified[0][1]["correction"]["case_sha256"] = "e" * 64
    assert dataset_fingerprint(modified) != original
    assert dataset_fingerprint([episodes[1]]) == digest([{key: ordinary.manifest.get(key) for key in
        ("episode_id", "case_key", "split", "source", "steps", "contract", "chunks")}])


def test_legacy_paired_replay_cannot_relabel_correction_prefix(tmp_path, config):
    pytest.importorskip("torch")
    from valorant_lab.paired_replay import load_pair_bank
    writer = record(tmp_path / "data", config)
    bank = tmp_path / "pairs"
    bank.mkdir()
    (bank / "manifest.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="actual local history"):
        load_pair_bank(bank, [(writer.directory, writer.manifest)], config)


def test_rehearsal_batch_keeps_takeover_history_under_legacy_augmentation(tmp_path, config):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from valorant_lab.learning import OfflineSpaces, policy_kwargs
    from valorant_lab.online_learning import RehearsalPPO
    writer = record(tmp_path, config, human_steps=8)
    episodes = [(writer.directory, writer.manifest)]
    torch.set_num_threads(1)
    model = RehearsalPPO("CnnPolicy", OfflineSpaces(config), n_steps=2, batch_size=2,
                         policy_kwargs=policy_kwargs("normalized"), device="cpu", seed=5)
    try:
        model.configure_rehearsal(episodes, config, updates=1, batch_size=8,
                                  stationary_history_fraction=.5, idle_run_cap=2)
        assert not len(model._rehearsal_prefixes)
        assert len(model._rehearsal_indices) == 8 and len(model._rehearsal_dataset.actions) == 8
        frames = model._rehearsal_dataset.frames.clone()
        images, labels = model._rehearsal_batch()
        assert bool((labels[:, 0] == 2).all()) and bool((labels[:, 6] == 1).all())
        # Every frame in each history remains a different real local frame;
        # stationary augmentation must not repeat the newest takeover frame.
        values = images[:, ::3, 0, 0]
        assert bool(((values[:, 1:].int() - values[:, :-1].int()) == 1).all())
        assert torch.equal(frames, model._rehearsal_dataset.frames)
    finally:
        model.get_env().close()
