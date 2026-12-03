import copy
import json
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.dataset import sha256,write_json
from valorant_lab.scenario import digest
from valorant_lab.sequence.coverage_pair import compose_coverage,compose_features

def dataset(path,items):
    path.mkdir();rows=[]
    for id,split,n in items:
        d=path/id;d.mkdir()
        for name,value in dict(frames=np.zeros((n,2,2,3),np.uint8),actions=np.zeros((n,8),np.int64),
                               expert=np.ones(n,bool),valid=np.ones(n,bool)).items():np.save(d/(name+'.npy'),value)
        rows.append(dict(id=id,split=split,steps=n,expert_steps=n,context_steps=0,
                         scenario={'id':id},engine_seed=1 if split=='train' else 100001,
                         recording_session_id=id,source_fingerprint=digest(id),
                         files={name:sha256(d/name) for name in ['frames.npy','actions.npy','expert.npy','valid.npy']}))
    m=dict(schema='valorant-sequence-shards-v1',episodes=rows)
    m['identity_sha256']=digest(m);write_json(path/'manifest.json',m)
    return m['identity_sha256']

def test_mixture_preserves_old_and_only_admitted_new_train(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new'
    a=dataset(old,[('episode-old','train',12),('episode-val','validation',3)])
    b=dataset(new,[('episode-new','train',4),('episode-newval','validation',8)])
    result=compose_coverage(old,new,tmp_path/'mixed',old_sha256=a,new_sha256=b,
                            approved_new_train_ids=['episode-new'])
    assert result['coverage']['new_expert_fraction']==.25
    assert {e['id'] for e in result['episodes']}=={'episode-old','episode-val','episode-new'}
    assert all(sha256(tmp_path/'mixed'/e['id']/name)==h for e in result['episodes'] for name,h in e['files'].items())
    assert json.loads((old/'manifest.json').read_text())['identity_sha256']==a
    with pytest.raises(FileExistsError):
        compose_coverage(old,new,tmp_path/'mixed',old_sha256=a,new_sha256=b,approved_new_train_ids=['episode-new'])

@pytest.mark.parametrize('case',['validation','old_sha','missing','too_much','duplicate'])
def test_no_leakage_or_unreviewed_mixture(tmp_path,case):
    old=tmp_path/'old';new=tmp_path/'new'
    a=dataset(old,[('episode-old','train',12),('episode-val','validation',3)])
    name='episode-old' if case=='duplicate' else 'episode-new'
    b=dataset(new,[(name,'train',40 if case=='too_much' else 4),('episode-newval','validation',8)])
    chosen=['episode-newval'] if case=='validation' else ['episode-missing'] if case=='missing' else [name]
    with pytest.raises(ValueError):
        compose_coverage(old,new,tmp_path/'mixed',old_sha256='0'*64 if case=='old_sha' else a,new_sha256=b,
                         approved_new_train_ids=chosen)
    assert not (tmp_path/'mixed').exists()

def cache(path,data_sha,ids,encoder='frozen-vision'):
    path.mkdir();entries={}
    for id in ids:
        p=path/(id+'.npy');np.save(p,np.ones((2,2),np.float32))
        entries[id]=dict(file=p.name,sha256=sha256(p))
    m=dict(schema='valorant-sequence-features-v1',dataset=data_sha,encoder={'sha256':encoder},episodes=entries)
    m['identity_sha256']=digest(m);write_json(path/'manifest.json',m)

def test_cached_features_rebind_dataset_but_never_encoder_or_pixels(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new'
    a=dataset(old,[('episode-old','train',12),('episode-val','validation',3)])
    b=dataset(new,[('episode-new','train',4)])
    m=compose_coverage(old,new,tmp_path/'mixed',old_sha256=a,new_sha256=b,approved_new_train_ids=['episode-new'])
    cache(tmp_path/'features-a',a,['episode-old']);cache(tmp_path/'features-b',b,['episode-new'])
    result=compose_features(tmp_path/'mixed',tmp_path/'features-a',tmp_path/'features-b',tmp_path/'mixed-features')
    assert result['dataset']==m['identity_sha256'] and set(result['episodes'])=={'episode-old','episode-new'}
    for entry in result['episodes'].values():assert sha256(tmp_path/'mixed-features'/entry['file'])==entry['sha256']
    cache(tmp_path/'wrong',b,['episode-new'],encoder='different')
    with pytest.raises(ValueError,match='Visual'):
        compose_features(tmp_path/'mixed',tmp_path/'features-a',tmp_path/'wrong',tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
