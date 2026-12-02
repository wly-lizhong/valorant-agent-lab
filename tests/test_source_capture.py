import copy
import gzip
import json
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.source_capture import (derive_window,validate_rows,finalize_clip,load_clip,
    observation_sequence,prepare_prefix,verify_handoff,validate_prefix,KEY_COLUMNS,RAW_SCHEMA)
from valorant_lab.sequence.source_runtime import X,Y,DEGREES_PER_UNIT,boundary
from valorant_lab.dataset import write_json


def state():
    return dict(position=[0,0,0],yaw=0.,pitch=0.,ammo=25,reserve=50,hp=100,shield=50,shots=0,hits=0,kills=0,
                waypoint=0,grounded=True,reloading=False,enemy_states=[],simulation_time=0.)


def row(index=0,yaw=0.,pitch=0.,role='human'):
    begin,end=boundary(index),boundary(index+1);ticks=[]
    for tick in range(begin,end):
        t=dict(tick=tick,keys=[False]*7,mouse_pixels=[yaw/(end-begin)/.028,-pitch/(end-begin)/.028],
               requested_yaw=yaw/(end-begin),requested_pitch=pitch/(end-begin),applied_yaw=yaw/(end-begin),
               applied_pitch=pitch/(end-begin),consume_wall=100+tick*.02+.01,input_events=[])
        ticks.append(t)
    before=state();before['simulation_time']=begin/60
    after=state();after['simulation_time']=end/60
    return dict(index=index,episode='test',control_generation=1,role=role,start_tick=begin,end_tick=end,
                before=before,after=after,ticks=ticks,timing={'sample_wall':100+begin*.02,
                'draw_wall':100+begin*.02+.001,'capture_wall':100+begin*.02+.002})


def raw_manifest(n=5,source='human'):
    return dict(schema=RAW_SCHEMA,engine_seed=26001,source=source,episode='test',steps=n,prefix_windows=0,
                sensitivity_degrees_per_pixel=.028,accepted=source=='human',complete=True,quality_issues=[])


def clip(tmp_path,n=5,source='human'):
    directory=tmp_path/'source-0123456789abcdef';directory.mkdir()
    rows=[row(i) for i in range(n)]
    write_json(directory/'native.json',raw_manifest(n,source))
    (directory/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    for i in range(n):
        with gzip.open(directory/f'frame-{i:06d}.rgb.gz','wb') as f:f.write(bytes([i])*(640*360*3))
    scenario=json.loads((Path(__file__).parents[1]/'configs/lotus_route.json').read_text())
    scenario.update(width=640,height=360,render_width=640,render_height=360,max_steps=10000)
    request=dict(split='train',engine_seed=26001,trial='01',recording_session='fixture',source_identity={'test':'fixture'})
    finalize_clip(directory,request,scenario)
    return directory


def test_small_source_mouse_and_fold_are_separate_from_old_bins():
    d=derive_window(row(yaw=2*DEGREES_PER_UNIT,pitch=-2*DEGREES_PER_UNIT))
    assert d['classes']==[X.index(2),Y.index(2)] and all(d['expert_mask'][13:51])
    extreme=derive_window(row(yaw=500*DEGREES_PER_UNIT,pitch=-100*DEGREES_PER_UNIT))
    assert extreme['raw_classes']==[X.index(500),Y.index(100)]
    assert extreme['classes']==[X.index(300),Y.index(50)] and extreme['saturated']==[True,True]
    assert not any(extreme['expert_mask'][13:51])


def test_buttons_edges_and_subtick_taps_are_not_filled_or_negative_labels():
    r=row();r['ticks'][1]['keys'][6]=True
    d=derive_window(r);assert d['labels'][11]==1 and not d['expert_mask'][11]
    for t in r['ticks']:t['keys'][6]=False
    r['ticks'][1]['input_events']=[{'kind':'key','key':6,'pressed':True},{'kind':'key','key':6,'pressed':False}]
    d=derive_window(r);assert d['subtick_buttons']==[6] and not d['expert_mask'][11]
    stable=derive_window(row());assert sum(stable['expert_mask'])==45
    assert all(not stable['expert_mask'][i] for i in (5,6,7,8,9,12,51))


def test_replay_prefix_never_has_expert_labels():
    assert not any(derive_window(row(yaw=.2,role='replay_context'))['expert_mask'])


@pytest.mark.parametrize('fault',['order','alignment','mouse','generation','role'])
def test_native_fact_contract_rejects_corruption(fault):
    r=row()
    if fault=='order':r['ticks'][1]['tick']=10
    if fault=='alignment':r['timing']['capture_wall']=1000
    if fault=='mouse':r['ticks'][0]['requested_yaw']=.25
    if fault=='generation':r['control_generation']=2
    if fault=='role':r['role']='replay_context'
    with pytest.raises(ValueError):validate_rows([r],raw_manifest(1))


def test_chronological_real_frames_and_learning_admission(tmp_path):
    p=clip(tmp_path);m,rs=load_clip(p,require_accepted=True)
    samples=list(observation_sequence(p))
    assert [s['rgb'][0,0,0] for s in samples]==list(range(5))
    assert [s['reset'] for s in samples]==[True,False,False,False,False]
    assert set(samples[0])=={'rgb','labels','expert_mask','role','reset','tick'}
    with pytest.raises(ValueError,match='not learning data'):load_clip(p,for_learning=True)
    m['split']='dev';write_json(p/'capture.json',m)
    with pytest.raises(ValueError):load_clip(p)


def test_technical_prefix_four_real_history_and_partition(tmp_path):
    p=clip(tmp_path,n=6);prefix=prepare_prefix(p,tmp_path/'prefix',windows=4)
    data=validate_prefix(prefix)
    assert data['windows']==4 and len(data['expected_history'])==4
    write_json(p/'handoff.json',{'state':row(4)['before'],'tick':boundary(4),'released_keys':[False]*7,'pending_mouse':[0,0]})
    (p/'handoff.rgb.gz').write_bytes((p/'frame-000004.rgb.gz').read_bytes())
    assert verify_handoff(prefix,p)['usable']
    assert verify_handoff(prefix,p,first_human=True)['usable']
    data['split']='dev';write_json(prefix,data)
    with pytest.raises(ValueError):validate_prefix(prefix)


def test_exchange_new_kind_roundtrip_and_reject_script_test(tmp_path,monkeypatch):
    from valorant_lab import exchange
    monkeypatch.setattr(exchange,'preflight',lambda *a,**kw:None)
    inp=tmp_path/'input';inp.mkdir();p=clip(inp)
    archive=exchange.pack(inp,'source-clips',tmp_path/'bundle.zip')
    result=exchange.unpack(archive,tmp_path/'output','source-clips')
    assert result['imported']==1
    assert exchange.unpack(archive,tmp_path/'output','source-clips')['skipped']==1
    bad=tmp_path/'bad';bad.mkdir();script=clip(bad,source='script_test')
    with pytest.raises(ValueError):exchange.validate_item(script,'source-clips')


def test_old_episode_schema_is_not_silently_reinterpreted(tmp_path):
    p=clip(tmp_path);meta=json.loads((p/'capture.json').read_text());meta['schema']='valorant-demo-v2'
    write_json(p/'capture.json',meta)
    with pytest.raises(ValueError,match='schema mismatch'):load_clip(p)


def test_handoff_bundle_preserves_local_picture_and_context_masks(tmp_path,monkeypatch):
    from valorant_lab import exchange
    monkeypatch.setattr(exchange,'preflight',lambda *a,**kw:None)
    source=tmp_path/'first';source.mkdir();original=clip(source,n=6)
    prefix=prepare_prefix(original,tmp_path/'prefix',windows=4)
    inp=tmp_path/'input';inp.mkdir();p=clip(inp,n=6)
    import shutil
    shutil.copy2(prefix,p/'prefix.json')
    for f in prefix.parent.glob('anchor-*.rgb.gz'):shutil.copy2(f,p/f.name)
    write_json(p/'handoff.json',{'state':row(4)['before'],'tick':boundary(4),'released_keys':[False]*7,'pending_mouse':[0,0]})
    shutil.copy2(p/'frame-000004.rgb.gz',p/'handoff.rgb.gz')
    rows=[row(i,role='replay_context' if i<4 else 'human_correction') for i in range(6)]
    for r in rows[4:]:r['control_generation']=2
    (p/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    native=raw_manifest(6);native['prefix_windows']=4;write_json(p/'native.json',native)
    write_json(p/'handoff-verification.json',verify_handoff(prefix,p))
    write_json(p/'first-human-verification.json',verify_handoff(prefix,p,first_human=True))
    meta=json.loads((p/'capture.json').read_text())
    finalize_clip(p,dict(split='train',engine_seed=26001,trial='06',recording_session='fixture',source_identity={'test':'fixture'}),meta['scenario'])
    archive=exchange.pack(inp,'source-clips',tmp_path/'handoff.zip')
    exchange.unpack(archive,tmp_path/'out','source-clips')
    target=tmp_path/'out'/p.name
    assert (target/'handoff.rgb.gz').read_bytes()==(p/'handoff.rgb.gz').read_bytes()
    samples=list(observation_sequence(target))
    assert not any(s['expert_mask'].any() for s in samples[:4])
    assert all(s['expert_mask'].any() for s in samples[4:])
    assert [s['rgb'][0,0,0] for s in samples]==list(range(6))
    assert not samples[4]['reset']
