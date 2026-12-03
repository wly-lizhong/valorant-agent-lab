import json,shutil
from pathlib import Path
import pytest
from valorant_lab.dataset import write_json
from valorant_lab.scenario import digest,load_scenario
from valorant_lab.takeover import load_takeover_case,immutable_identity
from valorant_lab.recording_batch import load_batch,task_request,completed_tasks
from test_recording_batch import batch_root,save_example
from test_takeover_cases import make_case

def prepared(batch_root,tmp_path):
    root,path=batch_root;m=json.loads(path.read_text(encoding='utf-8'));t=m['tasks'][0]
    cfg=load_scenario(root/'configs'/(t['scenario']+'.json'))
    case,_,_=make_case(tmp_path/'source',cfg)
    c=load_takeover_case(case);dest=root/'runs/corrections-v215'/c['id'];dest.parent.mkdir(parents=True)
    shutil.copytree(case.parent,dest)
    t.update(seed=42,case_id=c['id'],case_identity=digest(immutable_identity(c)))
    write_json(path,m)
    return root,path,dest/'case.json'

def test_batch_takeover_passes_full_prefix_and_tracks_saved_case(batch_root,tmp_path):
    root,path,case=prepared(batch_root,tmp_path)
    b=load_batch(path,root);t=b.tasks[0]
    r=task_request(b,t,root,b.session_prefix+'local')
    assert r['case']==case and r['split']=='train'
    save_example(root,b,t,case_id=t.case_id)
    assert t.id in completed_tasks(b,root)
    c=json.loads(case.read_text(encoding='utf-8'));c['status']='demonstrated';write_json(case,c)
    assert task_request(load_batch(path,root),t,root,b.session_prefix+'new')['case']==case

def test_takeover_cannot_change_source_or_become_validation(batch_root,tmp_path):
    root,path,case=prepared(batch_root,tmp_path)
    m=json.loads(path.read_text(encoding='utf-8'));m['tasks'][0]['split']='validation';write_json(path,m)
    with pytest.raises(ValueError):load_batch(path,root)

def test_prefix_and_synthetic_source_rejected(batch_root,tmp_path):
    root,path,case=prepared(batch_root,tmp_path)
    c=json.loads(case.read_text(encoding='utf-8'));c['source_model_hash']='b'*64;write_json(case,c)
    with pytest.raises(ValueError):load_batch(path,root)
