"""Synthetic tiny checkpoints; never copy a real model onto the recorder."""
import copy
import json
from dataclasses import asdict
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from test_plan_learning_torch import FakeSource,label
from test_plan_evaluation import provenance
from valorant_lab.sequence.plan_model import PlanPolicy
from valorant_lab.sequence.plan_training import PlanTrainConfig,train
from valorant_lab.sequence.plan_observation import FULL_PROJECTION,LEGACY_PROJECTION
from valorant_lab.dataset import sha256
from valorant_lab.scenario import digest

def parent(tmp_path,monkeypatch):
    import valorant_lab.sequence.plan_model as pm
    ref=tmp_path/'reference';ref.mkdir();(ref/'receipt.json').write_text('{}')
    model=PlanPolicy(FakeSource()).eval()
    with torch.no_grad():
        model.timing.weight.fill_(.03);model.timing.bias.fill_(.2)
        model.residual.bias.fill_(.07)
    p,f=provenance();p.update(model=model.state_dict(),expert_windows=640,
        optimizer={'must_not_be_resumed':True})
    source=tmp_path/'parent';source.mkdir()
    checkpoint=source/'checkpoint-000032.pt'
    (source/'frozen.json').write_text(json.dumps(f))
    torch.save(p,checkpoint)
    monkeypatch.setattr(pm,'load_source',lambda *a,**kw:(FakeSource(),{'artifacts':f['source_artifacts']}))
    return ref,checkpoint,sha256(checkpoint),model,p,f

def test_explicit_parent_preserves_all_heads_and_verifies_provenance(tmp_path,monkeypatch):
    from valorant_lab.sequence.plan_initialization import load_verified_plan
    ref,cp,wanted,model,_,f=parent(tmp_path,monkeypatch)
    loaded,receipt,identity=load_verified_plan(ref,cp,wanted,device='cpu',observation_projection=LEGACY_PROJECTION)
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
    assert identity['checkpoint_sha256']==wanted and identity['training_identity']==f['identity_sha256']
    assert identity['updates']==32 and identity['optimizer_resumed'] is False
    assert identity['observation_projection']==LEGACY_PROJECTION and sha256(cp)==wanted

@pytest.mark.parametrize('fault',['hash','missing_hash','projection','frozen','probe_schema'])
def test_wrong_parent_is_rejected_before_it_can_be_used(tmp_path,monkeypatch,fault):
    from valorant_lab.sequence.plan_initialization import load_verified_plan
    ref,cp,wanted,model,p,f=parent(tmp_path,monkeypatch)
    projection=LEGACY_PROJECTION
    if fault=='hash':wanted='0'*64
    elif fault=='missing_hash':wanted=None
    elif fault=='projection':projection=FULL_PROJECTION
    elif fault=='frozen':
        f['data']['clips']['train'][0]['split']='test'
        (cp.parent/'frozen.json').write_text(json.dumps(f))
    else:
        p['schema']='source-plan-timing-probe-v1';torch.save(p,cp);wanted=sha256(cp)
    with pytest.raises(ValueError):
        load_verified_plan(ref,cp,wanted,device='cpu',observation_projection=projection)

def test_parent_training_is_new_bounded_run_without_parent_optimizer_or_overwrite(tmp_path,monkeypatch):
    import valorant_lab.sequence.plan_training as pt
    ref,cp,wanted,original,p,f=parent(tmp_path,monkeypatch)
    class TinyData:
        identity={'sha256':'synthetic'}
        clips={'train':[dict(rows=[{}]*4,labels=[label(i+1) for i in range(4)],meta={'clip_id':'synthetic'})],'validation':[]}
        def __init__(self,*a,**kw):pass
        def chunk(self,split,index,start,length):
            return dict(frames=np.full((1,8,8,3),7,np.uint8),labels=[label()],roles=['human'],reset=start==0)
    monkeypatch.setattr(pt,'PlanDataset',TinyData)
    cfg=PlanTrainConfig(chunk_length=1,max_updates=2,max_epochs=1,max_seconds=30,
        checkpoint_interval=1,validation_interval=1)
    out=tmp_path/'child'
    result=train('synthetic',ref,out,cfg,device='cpu',initial_checkpoint=cp,initial_checkpoint_sha256=wanted)
    zero=torch.load(out/'checkpoint-000000.pt',weights_only=True)
    final=torch.load(out/result['last']['path'],weights_only=True)
    frozen=json.loads((out/'frozen.json').read_text())
    assert all(torch.equal(v,zero['model'][k]) for k,v in original.state_dict().items())
    assert zero['optimizer']['state']=={} and final['updates']==2 and result['updates']==2
    assert frozen['initialization']['checkpoint_sha256']==wanted
    assert frozen['initialization']['optimizer_resumed'] is False
    assert sha256(cp)==wanted and not torch.equal(final['model']['timing.bias'],zero['model']['timing.bias'])
    with pytest.raises(FileExistsError):
        train('synthetic',ref,out,cfg,device='cpu',initial_checkpoint=cp,initial_checkpoint_sha256=wanted)
    with pytest.raises(ValueError):
        train('synthetic',ref,cp.parent/'nested-child',cfg,device='cpu',initial_checkpoint=cp,initial_checkpoint_sha256=wanted)

def test_initialization_pair_required_without_creating_output(tmp_path):
    out=tmp_path/'candidate'
    for options in [dict(initial_checkpoint=tmp_path/'x.pt'),dict(initial_checkpoint_sha256='f'*64)]:
        with pytest.raises(ValueError):
            train('none','none',out,PlanTrainConfig(),device='cpu',**options)
        assert not out.exists()


def test_comparison_rejects_incomplete_parent_identity_before_creating_output(tmp_path):
    from valorant_lab.sequence.plan_evaluation import compare
    out=tmp_path/'comparison'
    for options in [dict(baseline_checkpoint=tmp_path/'x.pt'),dict(baseline_checkpoint_sha256='f'*64)]:
        with pytest.raises(ValueError):
            compare(root=tmp_path,reference=tmp_path,candidate=tmp_path/'candidate.pt',
                    candidate_sha256='a'*64,gate=tmp_path/'gate.json',output=out,device='cpu',**options)
        assert not out.exists()


def test_probe_accepts_checkpoint_string_from_cli_before_engine_start(tmp_path,monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    script=Path(__file__).resolve().parents[1]/'scripts/probe_source_plan_engineering.py'
    spec=importlib.util.spec_from_file_location('parent_probe_fixture',script)
    probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
    checkpoint=tmp_path/'parent.pt';checkpoint.write_bytes(b'checkpoint hash fixture')
    root=tmp_path/'engine';(root/'configs').mkdir(parents=True)
    (root/'configs/lotus_shooting.json').write_text('{}')
    monkeypatch.setattr(probe,'engineering_identity',lambda root:{'fixture':True})
    monkeypatch.setattr(probe,'load_plan',lambda *a,**k:(SimpleNamespace(observation_projection=LEGACY_PROJECTION),{'artifacts':{'fixture':True}}))
    class EngineBoundary(Exception):pass
    def stop_at_engine(*a,**k):raise EngineBoundary('stop before real engine')
    monkeypatch.setattr(probe,'PlanEnv',stop_at_engine)
    args=SimpleNamespace(root=str(root),reference='unused',checkpoint=str(checkpoint),output=str(tmp_path/'probe'))
    with pytest.raises(EngineBoundary):probe.run(args)
    report=json.loads((tmp_path/'probe/report.json').read_text())
    assert report['checkpoint_sha256']==sha256(checkpoint)

