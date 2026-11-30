import copy
from types import SimpleNamespace
import pytest
from valorant_lab import data_comparison as dc
from valorant_lab.experiments import atomic_json, read_json


def test_shared_deadline_never_exceeds_session_or_batch_budget():
    m={'limits': {'total_seconds': 100}, 'deadline_utc': '2026-11-30T16:30:00+00:00'}
    end=dc.deadline_timestamp(m['deadline_utc'])
    assert dc.deadline_timestamp(dc.fixed_manifest(m,end-60)['deadline_utc'])==end
    assert dc.deadline_timestamp(dc.fixed_manifest(m,end-150)['deadline_utc'])==end-50


def test_failed_batch_does_not_retry_and_resume_checks_all_inputs(tmp_path,monkeypatch):
    m=read_json(dc.ROOT/'configs/ppo-comparison-mixed-v1.json')
    m['candidates']=m['candidates'][:1]
    manifest=tmp_path/'manifest.json'; atomic_json(manifest,m)
    args=SimpleNamespace(manifest=manifest,parent=tmp_path/'parent.zip',control_data='old',
        new_data='new',output=tmp_path/'out',device='cpu',gpu_display=False,resume=False)
    calls=[]
    class Fake:
        changed=False
        fail=True
        def __init__(self,root,data,parent,output,manifest,**kwargs):
            self.output,self.data=output,data
        def identity(self):
            return {'data': self.data, 'source': int(self.changed)}
        def run(self):
            calls.append(self.data)
            if self.fail: raise RuntimeError('first real error')
    monkeypatch.setattr(dc,'PPOComparison',Fake)
    with pytest.raises(RuntimeError,match='first real error'): dc.run(args)
    state=read_json(args.output/'batch-state.json')
    deadline=state['manifest']['deadline_utc']
    assert calls==['old'] and state['status']=='failed'
    args.resume=True; Fake.changed=True
    with pytest.raises(ValueError,match='changed'): dc.run(args)
    assert calls==['old']
    Fake.changed=False; Fake.fail=False
    result=dc.run(args)
    assert result['status']=='completed' and result['manifest']['deadline_utc']==deadline
    assert calls==['old','old','new']
