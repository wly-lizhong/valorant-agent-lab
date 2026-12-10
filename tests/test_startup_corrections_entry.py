"""Admission boundaries for the actual two-question package, without an engine."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest
from valorant_lab.dataset import sha256, write_json

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('startup_entry', PROJECT/'scripts/record_startup_corrections.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


@pytest.fixture
def package(tmp_path):
    root = tmp_path/'recorder'
    root.mkdir()
    receipt_name = 'configs/startup_corrections_preflight_v1.json'
    manifest_name = 'configs/recording_batch_startup_corrections_v1.json'
    receipt = json.loads((PROJECT/receipt_name).read_text(encoding='utf-8'))
    for relative in [receipt_name, manifest_name, *receipt['data_files']]:
        target = root/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT/relative, target)
    return root, receipt_name, manifest_name


def test_existing_progress_and_old_question_are_preserved(package):
    root, _, _ = package
    old = root/'runs/corrections-v215/old-n01-progress.json'
    old.parent.mkdir(parents=True)
    old.write_text('already recorded', encoding='utf-8')
    batch = entry.verified_batch(root, PROJECT)
    assert [t.id for t in batch.tasks] == ['N02', 'N03']
    path = root/'runs/corrections-v215'/batch.tasks[0].case_id/'case.json'
    case = json.loads(path.read_text(encoding='utf-8'))
    case['status'] = 'demonstrated'
    write_json(path, case)
    entry.verified_batch(root, PROJECT)
    assert json.loads(path.read_text(encoding='utf-8'))['status'] == 'demonstrated'
    assert old.read_text(encoding='utf-8') == 'already recorded'


def test_modified_prefix_is_rejected_before_any_case_install(package):
    root, _, manifest_name = package
    data = json.loads((root/manifest_name).read_text(encoding='utf-8'))
    path = root/'assets/startup-coverage-corrections'/data['tasks'][1]['case_id']/'replay-prefix.json'
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='变化'):
        entry.verified_batch(root, PROJECT)
    assert not (root/'runs').exists()


def test_non_train_second_task_cannot_partially_install(package):
    root, receipt_name, manifest_name = package
    path = root/manifest_name
    data = json.loads(path.read_text(encoding='utf-8'))
    data['tasks'][1]['split'] = 'validation'
    write_json(path, data)
    receipt = json.loads((root/receipt_name).read_text(encoding='utf-8'))
    receipt['batch_sha256'] = sha256(path)
    write_json(root/receipt_name, receipt)
    with pytest.raises(ValueError, match='训练来源'):
        entry.verified_batch(root, PROJECT)
    assert not (root/'runs').exists()
