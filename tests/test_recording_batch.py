"""A frozen task must keep its split, source, configuration and saved progress."""
import json
from pathlib import Path
import shutil

import pytest

from valorant_lab.dataset import split_seed
from valorant_lab.env import ROOT
from valorant_lab.recording_batch import (
    completed_tasks, load_batch, save_receipt, selection_index, task_request,
)


@pytest.fixture
def batch_root(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    source = ROOT / "configs/recording_batch_normal_view_v1.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    for name in {t["scenario"] for t in manifest["tasks"]}:
        shutil.copyfile(ROOT / "configs" / f"{name}.json", configs / f"{name}.json")
    path = configs / source.name
    shutil.copyfile(source, path)
    return tmp_path, path


def save_example(root, batch, task, **overrides):
    directory = root / "runs/demonstrations-v215" / ("episode-" + task.id)
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(source="human", split=task.split, accepted=True, complete=True,
                engine_seed=split_seed(task.split, task.seed), scenario_hash=task.scenario_hash,
                recording_session_id=batch.session_prefix + "sample", steps=40,
                native_capture_id="example", quality_issues=[],
                collection={"alignment": "rendered_pre_action_v1"})
    meta.update(overrides)
    (directory / "episode.json").write_text(json.dumps(meta), encoding="utf-8")
    return directory


def test_fixed_tasks_are_normal_view_and_partitions_cannot_cross(batch_root):
    root, path = batch_root
    train, validation = [load_batch(path, root, s) for s in ("train", "validation")]
    assert len(train.tasks) == 48 and len(validation.tasks) == 12
    assert {t.seed for t in train.tasks} == set(range(801, 849))
    assert {t.seed for t in validation.tasks} == set(range(1801, 1813))
    for batch in (train, validation):
        for task in batch.tasks:
            request = task_request(batch, task, root, batch.session_prefix + "session")
            assert request["split"] == batch.split and request["case"] is None
    with pytest.raises(ValueError, match="partition"):
        task_request(train, validation.tasks[0], root, train.session_prefix + "session")
    with pytest.raises(ValueError, match="session"):
        task_request(validation, validation.tasks[0], root, train.session_prefix + "session")
    with pytest.raises(ValueError):
        load_batch(path, root, "dev")


def test_configuration_change_is_rejected_even_after_ui_loaded(batch_root):
    root, path = batch_root
    batch = load_batch(path, root)
    task = batch.tasks[0]
    target = root / "configs" / (task.scenario + ".json")
    data = json.loads(target.read_text())
    data["start_yaw"] += 5
    target.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="场景文件已变化"):
        task_request(batch, task, root, batch.session_prefix + "session")
    with pytest.raises(ValueError, match="场景文件已变化"):
        load_batch(path, root)


@pytest.mark.parametrize("override", [
    {"source": "script_test"}, {"split": "validation"}, {"complete": False},
    {"accepted": False}, {"quality_issues": ["window_lost_focus"]}, {"steps": 0},
    {"scenario_hash": "different"}, {"engine_seed": 100801},
    {"recording_session_id": "old-session"}, {"case_id": "old-model-failure"},
    {"collection": {"alignment": "old"}}, {"native_capture_id": None},
])
def test_failed_synthetic_or_foreign_records_do_not_complete_task(batch_root, override):
    root, path = batch_root
    batch = load_batch(path, root)
    save_example(root, batch, batch.tasks[0], **override)
    assert completed_tasks(batch, root) == set()
    assert selection_index(batch, completed_tasks(batch, root), batch.tasks[0].title) == 0


def test_saved_receipt_resume_and_validation_do_not_overwrite_original(batch_root):
    root, path = batch_root
    batch = load_batch(path, root)
    episode = save_example(root, batch, batch.tasks[0])
    original = (episode / "episode.json").read_bytes()
    receipt = save_receipt(batch, batch.tasks[0], episode, root)
    assert json.loads(receipt.read_text())["batch_sha256"] == batch.manifest_sha256
    assert (episode / "episode.json").read_bytes() == original
    resumed = load_batch(path, root)
    done = completed_tasks(resumed, root)
    assert done == {batch.tasks[0].id}
    assert selection_index(resumed, done, batch.tasks[0].title) == 1
    validation = load_batch(path, root, "validation")
    assert completed_tasks(validation, root) == set()
    with pytest.raises(ValueError, match="不一致"):
        save_receipt(validation, validation.tasks[0], episode, root)


@pytest.mark.parametrize("change", ["duplicate", "dev", "count", "source"])
def test_invalid_frozen_manifest_rejected(batch_root, change):
    root, path = batch_root
    data = json.loads(path.read_text(encoding="utf-8"))
    if change == "duplicate":
        data["tasks"][1] = data["tasks"][0]
    elif change == "dev":
        data["tasks"][0]["split"] = "dev"
    elif change == "count":
        data["counts"]["train"] = 49
    else:
        data["source_type"] = "model_rollout"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_batch(path, root)
