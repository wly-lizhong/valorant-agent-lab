import json
import numpy as np
import pytest
from valorant_lab import source_replay as replay
from valorant_lab.sequence.source_runtime import boundary


def state():
    return dict(position=[0.,0.,0.],yaw=0.,pitch=0.,shots=0,is_success=False,
                ammo=25,reserve=50,hp=100,shield=50,hits=0,kills=0,waypoint=0,
                grounded=True,reloading=False,crouching=False)


def facts(n=6,prefix=4):
    rows=[]
    for i in range(n):
        ticks=[dict(keys=[False]*7,requested_yaw=.028,requested_pitch=0.)
               for _ in range(boundary(i+1)-boundary(i))]
        rows.append(dict(index=i,role='replay_context' if i<prefix else 'human_correction',
                         start_tick=boundary(i),end_tick=boundary(i+1),ticks=ticks,
                         before=state(),after=state()))
    return rows


def test_midtrajectory_drift_cannot_be_hidden_by_final_cancellation():
    rows=facts(n=2,prefix=0)
    track=[dict(position_error=0.,yaw_error=0.,pitch_error=p,shot_error=0,
                actual_before=state(),actual_after=state()) for p in (7.67,0.)]
    result=replay.assess_replay_behavior(rows,track)
    assert not result['passed']
    assert result['issues']==['intermediate_angle_exceeds_final_tolerance']


def test_extra_shot_and_lost_task_success_require_review():
    rows=facts(n=1,prefix=0);rows[0]['after'].update(shots=1,is_success=True)
    after=state();after['shots']=2
    track=[dict(position_error=0.,yaw_error=0.,pitch_error=0.,shot_error=1,
                actual_before=state(),actual_after=after)]
    result=replay.assess_replay_behavior(rows,track)
    assert not result['passed'] and result['actual_shots']==2 and result['expected_shots']==1
    assert result['issues']==['shot_count_changed','original_task_success_lost']


@pytest.mark.parametrize('delay',[0,25])
def test_context_uses_actual_ticks_and_expert_suffix_uses_derived_control(tmp_path,monkeypatch,delay):
    rows=facts();calls=[];directory=tmp_path/'clip';directory.mkdir()
    (directory/'capture.json').write_text('{}')
    meta=dict(clip_id='fixture',scenario={'height':4,'width':4},engine_seed=26004,purpose='technical_qa')
    monkeypatch.setattr(replay,'load_replay_clip',lambda p:(meta,rows))
    monkeypatch.setattr(replay,'frame_at',lambda *args:np.zeros((4,4,3),np.uint8))

    class Client:
        def call(self,command,**kwargs):
            calls.append((command,kwargs))
            frame=dict(info=state(),episode='test',epoch=1,_rgb_bytes=bytes(48),events=[])
            if command=='source_advance':frame['events']=[{'kind':'delay_event'}]
            return dict(frame=frame,receipt={'disposition':'accepted'})

    class Env:
        def __init__(self,*args,**kwargs):self.client=Client()
        def close(self):pass

    monkeypatch.setattr(replay,'ValorantEnv',Env)
    output=tmp_path/'replay'
    report=replay.replay_clip(directory,output,mode='derived',delay_ms=delay)
    native=[args for name,args in calls if name=='source_replay_ticks']
    derived=[args['action'] for name,args in calls if name=='source_step']
    assert [args['facts'] for args in native]==[r['ticks'] for r in rows[:4]]
    assert [a['decision'] for a in derived]==[4,5]
    assert len([name for name,_ in calls if name=='source_advance'])==(2 if delay else 0)
    track=json.loads((output/'trajectory.json').read_text())
    assert all(t['execution_role']=='native_context' for t in track[:4])
    assert report['context_review']['passed']
    assert report['context_review']['history_indices']==[1,2,3,4]
    assert len(report['context_review']['images'])==4
    if delay:assert track[4]['events']==[{'kind':'delay_event'}]


def test_engine_error_preserves_completed_prefix_trace(tmp_path,monkeypatch):
    rows=facts(n=2,prefix=0);directory=tmp_path/'clip';directory.mkdir()
    (directory/'capture.json').write_text('{}')
    meta=dict(clip_id='fixture',scenario={'height':4,'width':4},engine_seed=26004,purpose='technical_qa')
    monkeypatch.setattr(replay,'load_replay_clip',lambda p:(meta,rows))
    monkeypatch.setattr(replay,'frame_at',lambda *args:np.zeros((4,4,3),np.uint8))

    class Client:
        steps=0
        def call(self,command,**kwargs):
            if command=='source_replay_ticks':
                self.steps+=1
                if self.steps==2:raise RuntimeError('first engine error')
            return {'frame':dict(info=state(),episode='test',epoch=1,_rgb_bytes=bytes(48))}

    class Env:
        def __init__(self,*args,**kwargs):self.client=Client()
        def close(self):pass

    monkeypatch.setattr(replay,'ValorantEnv',Env)
    output=tmp_path/'replay'
    with pytest.raises(RuntimeError,match='first engine error'):
        replay.replay_clip(directory,output)
    report=json.loads((output/'report.json').read_text())
    assert report['status']=='failed' and report['windows_replayed']==1
    assert len(json.loads((output/'trajectory.json').read_text()))==1


@pytest.mark.parametrize('protocol,reset_command', [('csgo-full-v1','source_reset'),
                                                  ('source-plan-v2','source_plan_reset')])
def test_raw_replay_uses_matching_clock_and_rejects_lost_completion(tmp_path,monkeypatch,protocol,reset_command):
    rows=facts(n=1,prefix=0);rows[0]['after']['is_success']=True
    directory=tmp_path/'clip';directory.mkdir();(directory/'capture.json').write_text('{}')
    meta=dict(clip_id='fixture',scenario={'height':4,'width':4},engine_seed=26004,
              purpose='supervised_demonstration',protocol=protocol)
    calls=[]
    monkeypatch.setattr(replay,'load_replay_clip',lambda p:(meta,rows))
    monkeypatch.setattr(replay,'frame_at',lambda *args:np.zeros((4,4,3),np.uint8))
    class Client:
        def call(self,command,**kwargs):
            calls.append(command)
            return {'frame':dict(info=state(),episode='test',epoch=1,_rgb_bytes=bytes(48))}
    class Env:
        def __init__(self,*args,**kwargs):self.client=Client()
        def close(self):pass
    monkeypatch.setattr(replay,'ValorantEnv',Env)
    report=replay.replay_clip(directory,tmp_path/'replay',mode='raw')
    assert calls[0]==reset_command
    assert not report['passed'] and not report['native_state_matches']
    assert 'is_success' in report['first_differences'][0]['after']['errors']
