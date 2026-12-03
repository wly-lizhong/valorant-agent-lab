import contextlib
import json
import socketserver
import threading

import pytest

from valorant_lab.plan_metrics import execution_audit
from valorant_lab.plan_replay import audit_window
from valorant_lab.protocol import RpcClient


def row():
    return dict(index=1,ticks=[dict(keys=[False]*7,requested_yaw=.02,requested_pitch=-.01) for _ in range(4)])


def events():
    return [dict(tick=i,keys=[False]*7,requested_yaw=.02,requested_pitch=-.01) for i in range(3,7)]


def test_neutral_and_missing_event_records_cannot_pass_coverage():
    r=row();e=events();assert audit_window(r,e,7)['coverage_passed']
    assert not audit_window(r,e[:-1],7)['coverage_passed']
    assert not audit_window(r,e+[e[0]],7)['coverage_passed']
    assert not audit_window(r,e[::-1],7)['coverage_passed']


def test_terminal_does_not_consume_remaining_angle():
    result=audit_window(row(),events()[:2],5,terminal=True)
    assert result['coverage_passed'] and result['integrated_fraction']==.5
    assert result['requested_angle_error']==0
    with pytest.raises(ValueError,match='Incomplete'):audit_window(row(),events()[:2],5)
    doubled=events()[:2]
    for e in doubled:e['requested_yaw']*=2
    assert audit_window(row(),doubled,5,terminal=True)['requested_angle_error']==pytest.approx(.04)


def test_plan_binary_transport_whitelist_and_byte_alignment():
    payload=bytes([0,10,13,255,123,125,12,14,32,7,8,11])
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while line:=self.rfile.readline():
                request=json.loads(line)
                frame=dict(protocol='source-plan-v2',rgb_transport='raw-bytes-v1',width=2,height=2)
                header=dict(id=request['id'],ok=True,frame=frame,binary_rgb_bytes=12)
                self.wfile.write(json.dumps(header).encode()+b'\n'+payload)
    server=socketserver.TCPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        client=RpcClient(server.server_address[1]);client.allow_binary_rgb=True
        try:
            for _ in range(2):assert client.call('source_observe')['frame']['_rgb_bytes']==payload
        finally:client.close()
    finally:server.shutdown();server.server_close();thread.join(2)


def sample():
    c=dict(epoch=2,decision=0,start=3,end=7,keys=[[False]*7 for _ in range(4)],yaw=.08,pitch=-.04)
    r=dict(command=c,sample_wall=10.,phase='healthy',receipt=dict(disposition='accepted',started_wall=10.,submit_wall=10.02))
    e=[dict(x,epoch=2,decision=0,wall=10.+(x['tick']+1)/60,expired_slot=False) for x in events()]
    return r,e


def test_receipts_do_not_prove_execution_and_expired_slots_are_not_hidden():
    r,e=sample();good=execution_audit([r],e)
    assert good['groups']['all']['full_execution']==1
    assert good['groups']['all']['sample_to_first_slot_ms']['count']==1
    e[1].update(expired_slot=True,requested_yaw=0.,requested_pitch=0.)
    bad=execution_audit([r],e)['groups']['all']
    assert bad['accepted_partial']==1 and bad['expired_slots']==1 and bad['miss_rate']==1
    assert execution_audit([r],[])['groups']['all']['accepted_unexecuted']==1
    r['receipt']['disposition']='late'
    assert execution_audit([r],e)['groups']['all']['rejected_but_executed']==1


def test_missing_observations_and_generations_are_accounted_separately():
    r,e=sample();later={**r,'command':{**r['command'],'decision':3}}
    a=execution_audit([r,later],e)['groups']['all']
    assert a['skipped_observations']==2
    later['command']['epoch']=3
    assert execution_audit([r,later],e)['groups']['all']['skipped_observations']==0


def test_incompatible_bootstrap_keeps_neutral_execution_collects_suffix_and_fails(tmp_path,monkeypatch):
    from valorant_lab import plan_replay as replay
    from valorant_lab.sequence.source_runtime import boundary
    def state(yaw=0.,pitch=0.):
        return dict(position=[0.,0.,0.],yaw=yaw,pitch=pitch,shots=0,is_success=False)
    rows=[]
    for i in range(2):
        n=boundary(i+1)-boundary(i)
        rows.append(dict(index=i,role='human',
            before=state(),after=state(-.252+(.04 if i else 0),-.14),
            ticks=[dict(tick=boundary(i)+j,keys=[False]*7,
                        requested_yaw=-.252/n if i==0 else .04/n,
                        requested_pitch=-.14/n if i==0 else 0.) for j in range(n)]))
    clip=tmp_path/'clip';clip.mkdir();(clip/'capture.json').write_text('{}')
    meta=dict(clip_id='fixture',scenario=dict(width=4,height=4),engine_seed=26005)
    monkeypatch.setattr(replay,'load_replay_clip',lambda *a,**k:(meta,rows))
    calls=[]
    class Env:
        def __init__(self,*a,**k):self.tick=0;self.yaw=0.;self.pending=None
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def frame(self,events=None):
            return dict(info=state(self.yaw),tick=self.tick,observation=(self.tick*16+15)//60,
                        episode='e',epoch=1,_rgb_bytes=bytes(48),events=events or [],terminated=False,truncated=False)
        def reset(self,seed):return self.frame()
        def call(self,command,**kw):
            calls.append((command,kw))
            if command=='source_plan_step':
                self.pending=kw['action'];count=self.pending['start']-self.tick
            elif command=='source_advance':count=kw['ticks']
            else:raise AssertionError('No raw expert bootstrap is allowed')
            events=[]
            for _ in range(count):
                active=self.pending and self.pending['start']<=self.tick<self.pending['end']
                yaw=self.pending['yaw']/(self.pending['end']-self.pending['start']) if active else 0.
                events.append(dict(tick=self.tick,keys=[False]*7,requested_yaw=yaw,requested_pitch=0.))
                self.yaw+=yaw;self.tick+=1
            return dict(frame=self.frame(events),receipt=dict(disposition='accepted'))
    monkeypatch.setattr(replay,'PlanEnv',Env)
    report=replay.replay_plan(clip,tmp_path/'result',root=tmp_path,delay_ms=25)
    assert report['status']=='completed' and report['windows_replayed']==2
    assert report['passed'] is False and report['usable'] is False
    evidence=report['bootstrap_incompatibility'][0]
    assert evidence['lost_requested_angles']==pytest.approx([-.252,-.14])
    assert evidence['lost_pressed_key_ticks']==[0]*7
    commands=[kw['action'] for c,kw in calls if c=='source_plan_step']
    assert len(commands)==1 and commands[0]['start']==3 and commands[0]['yaw']==pytest.approx(.04)
    trajectory=json.loads((tmp_path/'result/trajectory.json').read_text())
    assert all(e['requested_yaw']==e['requested_pitch']==0 for e in trajectory[0]['events'])
    assert trajectory[1]['execution_audit']['requested_angle_error']<1e-10
