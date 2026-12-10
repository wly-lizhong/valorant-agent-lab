"""Lightweight admission checks for the two frozen human takeover assignments."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e8_entry", ROOT / "scripts/record_e8_corrections.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


@pytest.fixture
def recorder(tmp_path):
    receipt = ROOT / "configs/e8_corrections_preflight_v1.json"
    required = json.loads(receipt.read_text(encoding="utf-8"))["required_files"]
    files = set(required) | {"configs/e8_corrections_preflight_v1.json",
                            "configs/recording_batch_e8_corrections_v1.json"}
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return tmp_path


def test_frozen_tasks_load_without_counting_old_batch(recorder):
    batch = entry.verified_batch(recorder)
    assert [(t.id, t.seed, t.split) for t in batch.tasks] == [("E01", 2615, "train"), ("E02", 2613, "train")]
    assert batch.session_prefix == "e8-corrections-20261204-train-"
    assert entry.completed_tasks(batch, recorder) == set()
    cases = [json.loads((recorder / "runs/corrections-v215" / t.case_id / "case.json").read_text(encoding="utf-8")) for t in batch.tasks]
    assert [c["takeover_step"] for c in cases] == [3, 24]
    assert all(c["source_type"] == "model_rollout" and c["origin_split"] == "train" for c in cases)


def test_existing_local_case_is_preserved(recorder):
    batch = entry.verified_batch(recorder)
    marker = recorder / "runs/corrections-v215" / batch.tasks[0].case_id / "user-note.txt"
    marker.write_text("keep", encoding="utf-8")
    entry.verified_batch(recorder)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_changed_manifest_rejected_before_install(recorder):
    path = recorder / "configs/recording_batch_e8_corrections_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tasks"][0]["split"] = "validation"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="题单与验收"):
        entry.verified_batch(recorder)
    assert not (recorder / "runs/corrections-v215").exists()


def test_changed_prefix_rejected_before_install(recorder):
    path = recorder / "assets/e8-corrections/83c37be6c6b54ec5/replay-prefix.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="题包不匹配"):
        entry.verified_batch(recorder)
    assert not (recorder / "runs/corrections-v215").exists()
