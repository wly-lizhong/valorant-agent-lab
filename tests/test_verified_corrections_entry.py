"""Train-only package admission and preservation, without models or game engines."""
import importlib.util
import json
from pathlib import Path
import shutil
import pytest
from valorant_lab.dataset import sha256,write_json

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('verified_corrections',PROJECT/'scripts/record_verified_corrections.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
PACKAGE='navigation_extension091'


@pytest.fixture
def package(tmp_path):
    root=tmp_path/'recorder';root.mkdir()
    receipt=f'configs/{PACKAGE}_preflight.json';manifest=f'configs/recording_batch_{PACKAGE}.json'
    data=json.loads((PROJECT/receipt).read_text(encoding='utf-8'))
    for name in [receipt,manifest,*data['data_files']]:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT/name,target)
    return root,receipt,manifest


def test_one_new_task_preserves_prior_progress(package):
    root,_,_=package
    prior=root/'runs/corrections-v215/prior-n02.txt';prior.parent.mkdir(parents=True);prior.write_text('accepted')
    batch=entry.verified_batch(root,PACKAGE,PROJECT)
    assert [t.id for t in batch.tasks]==['N04']
    path=root/'runs/corrections-v215'/batch.tasks[0].case_id/'case.json'
    case=json.loads(path.read_text(encoding='utf-8'));case['status']='demonstrated';write_json(path,case)
    entry.verified_batch(root,PACKAGE,PROJECT)
    assert json.loads(path.read_text(encoding='utf-8'))['status']=='demonstrated'
    assert prior.read_text()=='accepted'


def test_changed_prefix_rejected_before_install(package):
    root,_,manifest=package
    task=json.loads((root/manifest).read_text(encoding='utf-8'))['tasks'][0]
    (root/'assets/navigation-corrections'/PACKAGE/task['case_id']/'replay-prefix.json').write_text('{}')
    with pytest.raises(ValueError,match='变化'):entry.verified_batch(root,PACKAGE,PROJECT)
    assert not (root/'runs').exists()


def test_validation_cannot_enter_train_entry(package):
    root,receipt,manifest=package
    data=json.loads((root/manifest).read_text(encoding='utf-8'));data['tasks'][0]['split']='validation';write_json(root/manifest,data)
    data=json.loads((root/receipt).read_text(encoding='utf-8'));data['batch_sha256']=sha256(root/manifest);write_json(root/receipt,data)
    with pytest.raises(ValueError,match='训练来源'):entry.verified_batch(root,PACKAGE,PROJECT)
    assert not (root/'runs').exists()


@pytest.mark.parametrize('name',['../outside','C:/outside','',None])
def test_unsafe_package_rejected_before_read(tmp_path,name):
    with pytest.raises(ValueError,match='名称无效'):entry.verified_batch(tmp_path,name,PROJECT)
