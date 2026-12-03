"""Small real-format facts; no model files or engine required locally."""
import copy
import gzip
import json
from pathlib import Path
import pytest
from valorant_lab.dataset import write_json, sha256
from valorant_lab.plan_capture import make_request, load_plan_clip, finalize_plan_clip, derive_pairs
from valorant_lab.source_capture import validate_prefix, verify_handoff, read_json
from valorant_lab.sequence.source_runtime import boundary
from valorant_lab.plan_takeover import (write_model_case, load_case, make_correction_request,
                                      verify_replayed_prefix)
from test_source_capture import row, raw_manifest

ROOT = Path(__file__).parents[1]


def make_case(tmp_path, *, trial='T03', count=4):
    request = make_request(ROOT, trial)
    rows = [row(i, role='replay_context') for i in range(count)]
    for r in rows:
        r['before']['is_success']=False;r['after']['is_success']=False
        for t in r['ticks']:
            t.update(episode='test',epoch=1,decision=r['index']-1,expired_slot=False,
                     actual_yaw=t['applied_yaw'],actual_pitch=t['applied_pitch'])
    commands = []
    for i in range(count):
        n = boundary(i+2)-boundary(i+1)
        command = dict(schema='source-plan-v2', episode='test', epoch=1, observation=i, decision=i,
                       start=boundary(i+1), end=boundary(i+2), valid=[j<n for j in range(4)],
                       keys=[[False]*7 for _ in range(4)], yaw=0., pitch=0.)
        commands.append(dict(command=command, receipt={'disposition':'accepted'}))
    provenance = dict(checkpoint_sha256='1'*64, parent_sha256=None, model_schema='source-plan-bc-v2',
                      source_sha256='2'*64, runtime_sha256='3'*64, dataset_sha256='4'*64,
                      origin_clip_id='plan-0123456789abcdef', origin_capture_sha256='5'*64,
                      origin_request=request, origin_request_sha256='6'*64,
                      execution_source_identity=copy.deepcopy(request['source_identity']),
                      partition='train', policy_input='rgb_and_transport_only', expert_override=False)
    anchors = {i:bytes([i])*640*360*3 for i in range(count-3,count+1)}
    return write_model_case(tmp_path, rows=rows, commands=commands, anchors=anchors,
                            provenance=provenance, title='模型停住后的纠正',
                            instructions='先观察并瞄准敌人，停稳点射，击杀后继续到原终点。',
                            failure_reason='stopped_before_engagement')


def test_complete_actual_prefix_identity_and_pending_cancellation(tmp_path):
    path = make_case(tmp_path)
    case = load_case(path)
    prefix = validate_prefix(path.parent/'prefix.json')
    assert prefix['windows'] == 4 and len(prefix['rows']) == 4
    assert prefix['provenance']['checkpoint_sha256'] == '1'*64
    assert case['prefix_sha256'] == sha256(path.parent/'prefix.json')
    assert prefix['pending_cancelled']['observation'] == 3
    assert prefix['pending_cancelled']['start'] == boundary(4)
    request = make_correction_request(ROOT, path)
    assert request['engine_seed'] == 27003 and request['split'] == 'train'
    assert request['prefix_sha256'] == case['prefix_sha256']
    assert request['takeover_case_sha256'] == sha256(path)


@pytest.mark.parametrize('fault', ['tail_only','command','pending','state','identity','expert'])
def test_prefix_rejects_missing_facts_or_changed_actual_execution(tmp_path, fault):
    path = make_case(tmp_path); p = read_json(path.parent/'prefix.json')
    if fault == 'tail_only': p['rows'] = p['rows'][1:]
    elif fault == 'command': p['commands'][0]['command']['keys'][0][0] = True
    elif fault == 'pending': p['pending_cancelled']['observation'] = 2
    elif fault == 'state': p['expected_state']['position'][0] = 1.
    elif fault == 'identity': p['provenance']['checkpoint_sha256'] = 'latest'
    else: p['provenance']['expert_override'] = True
    write_json(path.parent/'prefix.json', p)
    with pytest.raises(ValueError): validate_prefix(path.parent/'prefix.json')


def test_validation_failure_cannot_be_promoted_to_correction(tmp_path):
    with pytest.raises(ValueError, match='train'):
        make_case(tmp_path, trial='V03')


def test_recording_origin_and_actual_execution_revision_are_distinct(tmp_path):
    from valorant_lab.plan_takeover import validate_model_prefix
    path=make_case(tmp_path);p=read_json(path.parent/'prefix.json')
    original=copy.deepcopy(p['provenance']['origin_request']['source_identity'])
    key='engine/overlay/AgentBridge.Source.cs'
    p['source_identity'][key]='9'*64
    with pytest.raises(ValueError):validate_model_prefix(p)
    p['provenance']['execution_source_identity']=copy.deepcopy(p['source_identity'])
    assert validate_model_prefix(p)
    assert p['provenance']['origin_request']['source_identity']==original


def correction_clip(tmp_path):
    case_path = make_case(tmp_path/'tasks'); case = load_case(case_path)
    request = make_correction_request(ROOT, case_path)
    directory = tmp_path/'plan-1234567890abcdef'; directory.mkdir()
    import shutil
    shutil.copyfile(case_path, directory/'case.json')
    for name in ['prefix.json', *case['anchor_files']]:
        shutil.copyfile(case_path.parent/name, directory/name)
    write_json(directory/'request.json', request)
    rows = [row(i, role='replay_context' if i<4 else 'human_correction') for i in range(10)]
    # Human begins stopped (model already approached), aims/shoots without a
    # ritual W tap, then releases fire and continues to the unchanged goal.
    for i,r in enumerate(rows):
        r['before']['is_success']=False;r['after']['is_success']=i==9
        if i>=4: r['control_generation']=2
        for t in r['ticks']:
            t['keys'][6] = i==5
            t['keys'][0] = i>=7
        for name in ('shots','hits','kills'):
            r['before'][name]=int(i>5); r['after'][name]=int(i>=5)
        if i>=4: r['before']['is_success']=False; r['after']['is_success']=i==9
    raw=raw_manifest(len(rows));raw.update(engine=request['engine'],visual_revision=request['visual_revision'],
        engine_seed=request['engine_seed'],recording_purpose=request['purpose'],
        request_sha256=sha256(directory/'request.json'),scenario_file_sha256=request['scenario_file_sha256'],
        horizontal_fov=103.,width=640,height=360,physics_hz=60,decision_hz_average=16,
        final=rows[-1]['after'],prefix_windows=4)
    write_json(directory/'native.json',raw)
    (directory/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    for i in range(len(rows)):
        with gzip.open(directory/f'frame-{i:06d}.rgb.gz','wb') as f:f.write(bytes([i])*640*360*3)
    with gzip.open(directory/'handoff.rgb.gz','wb') as f:f.write(bytes([4])*640*360*3)
    write_json(directory/'handoff.json',dict(state=rows[4]['before'],tick=boundary(4),released_keys=[False]*7,pending_mouse=[0,0]))
    for first in (False,True):
        verdict=verify_handoff(directory/'prefix.json',directory,first_human=first)
        assert verdict['usable']
        write_json(directory/('first-human-verification.json' if first else 'handoff-verification.json'),verdict)
    finalize_plan_clip(directory)
    return directory


def test_formal_correction_preserves_local_history_and_only_human_targets(tmp_path):
    from valorant_lab.plan_capture import observation_sequence
    path=correction_clip(tmp_path)
    meta,rows=load_plan_clip(path,require_accepted=True,for_learning=True)
    assert meta['train_eligible'] and meta['correction_case_id']
    samples=list(observation_sequence(path))
    assert [x['rgb'][0,0,0] for x in samples[:7]] == list(range(7))
    assert all(not x['expert'] for x in samples[:4])
    assert samples[4]['expert'] and samples[4]['label']['target_window']==5
    assert [x['reset'] for x in samples[:6]]==[True,False,False,False,False,False]
    assert verify_replayed_prefix(path/'prefix.json',rows)['passed']
    rows[2]['ticks'][0]['keys'][0]=True
    assert not verify_replayed_prefix(path/'prefix.json',rows)['passed']


def test_case_exchange_is_separate_and_recordings_still_use_formal_channel(tmp_path, monkeypatch):
    from valorant_lab import exchange
    monkeypatch.setattr(exchange,'preflight',lambda *a,**kw:None)
    case=make_case(tmp_path/'tasks')
    archive=exchange.pack(tmp_path/'tasks','source-plan-tasks',tmp_path/'tasks.zip')
    assert exchange.unpack(archive,tmp_path/'import','source-plan-tasks')['imported']==1
    assert load_case(tmp_path/'import'/case.parent.name/'case.json')['id']==case.parent.name
    with pytest.raises(ValueError):exchange.unpack(archive,tmp_path/'old','tasks')
    path=correction_clip(tmp_path/'capture')
    archive=exchange.pack(path.parent,'source-plans',tmp_path/'human.zip')
    assert exchange.unpack(archive,tmp_path/'human','source-plans')['imported']==1
    load_plan_clip(tmp_path/'human'/path.name,for_learning=True)


def test_collector_uses_actual_executed_previous_plan_and_visual_only_actor(tmp_path):
    from valorant_lab.sequence.plan_takeover import collect_model_case
    original=make_case(tmp_path/'fixture');prefix=read_json(original.parent/'prefix.json')
    class Env:
        def frame(self,i):
            state=copy.deepcopy(prefix['rows'][min(i,3)]['before'] if i<4 else prefix['expected_state'])
            return dict(protocol='source-plan-v2',episode='test',epoch=1,observation=i,tick=boundary(i),
                        width=640,height=360,_rgb_bytes=bytes([i])*640*360*3,
                        info=state,view={'horizontal_fov':103.,'targets':[{'secret':True}]},
                        events=prefix['rows'][i-1]['ticks'] if i else [],terminated=False,truncated=False)
        def reset(self,seed):assert seed==27003;self.i=0;return self.frame(0)
        def call(self,command,*,action):
            assert command=='source_plan_step' and action['observation']==self.i
            self.i+=1
            return {'receipt':{'disposition':'accepted'},'frame':self.frame(self.i)}
    class Actor:
        def reset(self,index,frame,seed):
            assert 'info' not in frame and 'targets' not in frame['view'];self.calls=0
        def act(self,indices,frames):
            assert indices==[0] and 'info' not in frames[0] and 'targets' not in frames[0]['view']
            command=prefix['commands'][self.calls]['command'];self.calls+=1;return [command]
    actor=Actor()
    case=collect_model_case(Env(),actor,tmp_path/'collected',provenance=prefix['provenance'],windows=4,
                            title='真实接管',instructions='停稳并击杀，继续到终点。',failure_reason='stopped',max_seconds=5)
    assert actor.calls==4
    actual=validate_prefix(case.parent/'prefix.json')
    assert actual['rows'][0]['ticks'][0]['keys']==[False]*7
    assert actual['pending_cancelled']['observation']==3
    assert actual['expected_history']==prefix['expected_history']


def test_two_distinct_train_corrections_share_origin_without_leaking_or_duplication(tmp_path):
    from valorant_lab.sequence.plan_training import PlanDataset,DATASET_SCHEMA
    first=correction_clip(tmp_path/'a');second=correction_clip(tmp_path/'b')
    renamed=second.with_name('plan-2222222222222222');second.rename(renamed);second=renamed
    rows=[json.loads(x) for x in (second/'steps.jsonl').read_text().splitlines()]
    # A distinct human correction trajectory; original context stays untouched.
    for t in rows[7]['ticks']:t['keys'][0]=False
    (second/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    finalize_plan_clip(second)
    manifest=tmp_path/'dataset.json'
    write_json(manifest,dict(schema=DATASET_SCHEMA,train=[str(first),str(second)],validation=[]))
    data=PlanDataset(manifest)
    assert len(data.clips['train'])==2 and data.clips['train'][0]['labels'][:4]==[None]*4
    assert data.chunk('train',0,2,4)['roles']==['replay_context']*2+['human_correction']*2
    write_json(manifest,dict(schema=DATASET_SCHEMA,train=[str(first),str(first)],validation=[]))
    with pytest.raises(ValueError,match='Duplicate'):PlanDataset(manifest)
    write_json(manifest,dict(schema=DATASET_SCHEMA,train=[str(first)],validation=[str(second)]))
    with pytest.raises(ValueError,match='partition'):PlanDataset(manifest)


def test_failed_finalization_cannot_leave_accepted_marker_or_block_retake(tmp_path):
    from test_plan_capture import formal_clip
    path=formal_clip(tmp_path)
    raw_before=(path/'native.json').read_bytes()
    (path/'frame-000002.rgb.gz').write_bytes(b'not gzip')
    with pytest.raises((ValueError,OSError,EOFError)):finalize_plan_clip(path)
    assert read_json(path/'capture.json')['accepted'] is False
    assert (path/'finalization-error.json').is_file()
    assert (path/'native.json').read_bytes()==raw_before


def test_stale_accepted_manifest_is_checked_before_gui_marks_done(tmp_path):
    import importlib.util
    spec=importlib.util.spec_from_file_location('recorder_ui',ROOT/'scripts/record_source_plan.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from test_plan_capture import formal_clip
    path=formal_clip(tmp_path)
    (path/'frame-000002.rgb.gz').write_bytes(b'changed')
    done,errors=module.completed_recordings(tmp_path)
    assert 'T01' not in done and len(errors)==1
    assert read_json(path/'capture.json')['accepted'] is False
    assert (path/'capture-before-rejection.json').is_file()


@pytest.mark.parametrize('fault',['expired','decision','epoch','episode','actual_angles'])
def test_model_tick_ownership_and_actual_rotation_are_required(tmp_path,fault):
    path=make_case(tmp_path);p=read_json(path.parent/'prefix.json')
    if fault=='actual_angles':
        rows=[copy.deepcopy(r) for r in p['rows']]
        rows[1]['ticks'][0]['applied_yaw']+=.1
        rows[1]['ticks'][1]['applied_yaw']-=.1
        assert not verify_replayed_prefix(path.parent/'prefix.json',rows)['passed']
        return
    tick=p['rows'][1]['ticks'][0]
    if fault=='expired':tick['expired_slot']=True
    elif fault=='decision':tick['decision']=-1
    elif fault=='epoch':tick['epoch']=0
    else:tick['episode']='old'
    write_json(path.parent/'prefix.json',p)
    with pytest.raises(ValueError):validate_prefix(path.parent/'prefix.json')


def test_starter_cannot_claim_correction_sharing_with_metadata_only(tmp_path):
    from test_plan_capture import formal_clip
    path=formal_clip(tmp_path);meta=read_json(path/'capture.json')
    meta.update(correction_case_id='plan-case-'+'1'*16,correction_origin={'clip_id':'plan-'+'2'*16,'capture_sha256':'3'*64})
    write_json(path/'capture.json',meta)
    with pytest.raises(ValueError,match='Starter'):load_plan_clip(path,for_learning=True)


def test_case_is_not_published_when_final_identity_check_fails(tmp_path):
    from valorant_lab.plan_takeover import publish_model_case
    case=make_case(tmp_path/'private-run');published=tmp_path/'selectable'
    def fail():raise ValueError('checkpoint changed')
    with pytest.raises(ValueError,match='checkpoint changed'):publish_model_case(case,published,verify_inputs=fail)
    assert not list(published.glob('plan-case-*/case.json')) and case.is_file()
    final=publish_model_case(case,published,verify_inputs=lambda:None)
    assert final.is_file() and not case.is_file()


def test_case_builder_rejects_different_declared_root_before_project_import(tmp_path):
    import importlib.util
    spec=importlib.util.spec_from_file_location('builder_ui',ROOT/'scripts/build_source_plan_case.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with pytest.raises(ValueError,match='script'):module.require_source_root(tmp_path)
    assert module.require_source_root(ROOT)==ROOT.resolve()


def test_truncated_handoff_still_exits_at_deadline_and_preserves_first_error(tmp_path,monkeypatch):
    from valorant_lab import native_plan
    case=make_case(tmp_path/'tasks');prefix=read_json(case.parent/'prefix.json')
    capture=tmp_path/'capture';capture.mkdir();job=tmp_path/'job';job.mkdir()
    (capture/'handoff.json').write_text('{')
    for i in range(1,4):(capture/f'frame-{i:06d}.rgb.gz').write_bytes(b'present')
    clock=iter([0.,1.,3.])
    monkeypatch.setattr(native_plan.time,'monotonic',lambda:next(clock))
    monkeypatch.setattr(native_plan.time,'sleep',lambda _:None)
    class Process:
        def poll(self):return None
    with pytest.raises(TimeoutError):
        native_plan.wait_for_capture(Process(),capture,job,deadline=3.,prefix_path=case.parent/'prefix.json',
                                     prefix=prefix,case_path=case)
    assert 'JSONDecodeError' in read_json(job/'first-handoff-read-error.json')['error']
