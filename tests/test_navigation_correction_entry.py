import importlib.util
import json
from pathlib import Path
import shutil

import pytest
from valorant_lab.dataset import sha256,write_json
from valorant_lab.scenario import digest
from valorant_lab.takeover import load_takeover_case,immutable_identity
from test_quality_takeover import create

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('nav_entry',PROJECT/'scripts/record_navigation_correction.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


@pytest.fixture
def fixture(tmp_path):
    root=tmp_path/'data';source=tmp_path/'code';root.mkdir();source.mkdir()
    case,config,_,_=create(tmp_path/'origin');meta=load_takeover_case(case)
    asset=root/'assets/navigation-stall-correction'/meta['id'];asset.parent.mkdir(parents=True)
    shutil.copytree(case.parent,asset)
    sc=root/'configs/test_navigation.json';sc.parent.mkdir();write_json(sc,config)
    manifest=root/'configs/recording_batch_navigation_stall_v1.json'
    write_json(manifest,dict(schema='valorant-recording-batch-v1',id='nav-stall-test',title='synthetic QA',source_type='human_practice',counts={'train':1},tasks=[dict(id='N01',title='one',scenario='test_navigation',seed=42,split='train',instruction='synthetic',scenario_hash=digest(config),file_sha256=sha256(sc),case_id=meta['id'],case_identity=digest(immutable_identity(meta)))]))
    marker=source/'recorder.py';marker.write_text('# fixture only',encoding='utf-8')
    datafiles=[sc,*asset.iterdir()]
    receipt=dict(status='passed',linux_verified=True,windows_verified=True,batch_sha256=sha256(manifest),approved_task_ids=['N01'],source_files={'recorder.py':sha256(marker)},data_files={str(p.relative_to(root)).replace('\\','/'):sha256(p) for p in datafiles})
    write_json(root/'configs/navigation_stall_preflight_v1.json',receipt)
    return root,source,meta


def test_separate_code_and_data_root_preserves_existing_progress(fixture):
    root,source,meta=fixture
    batch=entry.verified_batch(root,source)
    assert batch.tasks[0].case_id==meta['id'] and len(batch.tasks)==1
    path=root/'runs/corrections-v215'/meta['id']/'case.json'
    saved=json.loads(path.read_text(encoding='utf-8'));saved['status']='demonstrated';write_json(path,saved)
    entry.verified_batch(root,source)
    assert json.loads(path.read_text(encoding='utf-8'))['status']=='demonstrated'
    assert not (source/'runs').exists()


@pytest.mark.parametrize('problem',['missing_windows','changed_source','changed_prefix','changed_manifest'])
def test_entry_rejects_incomplete_or_modified_receipts_before_install(fixture,problem):
    root,source,meta=fixture
    if problem=='changed_source':(source/'recorder.py').write_text('changed')
    elif problem=='changed_prefix':(root/'assets/navigation-stall-correction'/meta['id']/'replay-prefix.json').write_text('{}')
    elif problem=='changed_manifest':(root/'configs/recording_batch_navigation_stall_v1.json').write_text('{}')
    else:
        p=root/'configs/navigation_stall_preflight_v1.json';r=json.loads(p.read_text());r['windows_verified']=False;write_json(p,r)
    with pytest.raises(ValueError):entry.verified_batch(root,source)
    assert not (root/'runs').exists()
