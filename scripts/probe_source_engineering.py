"""Bounded full-source engineering gate. Control probes are not scored gameplay."""
import argparse,contextlib,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from valorant_lab.cloud import gpu_display
from valorant_lab.dataset import write_json,sha256
from valorant_lab.sequence.initialization import verify_torch_parity
from valorant_lab.sequence.full_source import FullSourceEnv,FullSourceBatch,load_source,raw_frame
from valorant_lab.sequence.source_runtime import DEGREES_PER_UNIT,boundary,projection,control_execution_audit


def run(a):
    duration=getattr(a,'realtime_seconds',10.)
    if not 10<=duration<=60:raise ValueError('Realtime probe must be 10..60 seconds')
    out=Path(a.output);out.mkdir(exist_ok=False,parents=True);root=Path(a.root)
    report={'status':'running','learning_updates':0,'control_probe_not_model_score':True,'started':time.time()}
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        report['forward_parity']=verify_torch_parity(a.reference,out/'parity.json',device='cuda')
        model,receipt=load_source(a.reference);report['model_identity']=receipt['artifacts']
        cfg=json.loads((root/'configs/lotus_shooting.json').read_text())
        cfg.update(id='source-engineering-v1',width=640,height=360,render_width=640,render_height=360,
                   start_jitter=0,yaw_jitter=0,max_steps=1400)
        path=out/'scenario.json';write_json(path,cfg)
        def command(frame,angle=2*DEGREES_PER_UNIT,walk=False):
            d=frame['decision'];return dict(schema='csgo-full-v1',episode=frame['episode'],epoch=frame['epoch'],decision=d,observation=frame['observation'],
                start=boundary(d),end=boundary(d+1),keys=[walk,False,False,False,False,False,False],yaw=angle,pitch=0.)
        with FullSourceEnv(path,root=root,verify_rgb=True) as env:
            frame=env.reset(12042);initial=frame;start_yaw=frame['info']['yaw']
            from PIL import Image
            rgb=raw_frame(frame);Image.fromarray(rgb).save(out/'raw.png')
            assert hashlib.sha256(rgb.tobytes()).hexdigest()==frame['rgb_sha256'],'Raw transport changed pixels'
            report['transport']={'mode':frame['rgb_transport'],'sha256':frame['rgb_sha256'],'bytes':rgb.nbytes,'pixel_integrity_passed':True}
            transformed,transform=projection(rgb,horizontal_fov=frame['view']['horizontal_fov']);Image.fromarray(transformed).save(out/'policy.png')
            report['projection']=transform
            # Independent actual engine geometry vs known-angle camera projection.
            target=frame['view']['targets'][0];expected_x=320+320/np.tan(np.deg2rad(frame['view']['horizontal_fov']/2))*np.tan(np.deg2rad(target['yaw_error']))
            report['projection']['engine_pixel_error']=abs(expected_x-target['head_pixel'][0])
            assert report['projection']['engine_pixel_error']<2,'Actual camera projection mismatch'
            for _ in range(16):
                r=env.step(command(frame));assert r['receipt']['disposition']=='accepted';frame=r['frame']
            assert frame['tick']==60
            measured=frame['info']['yaw']-start_yaw;expected=32*DEGREES_PER_UNIT
            assert abs(measured-expected)<.0005,(measured,expected)
            report['angle_clock']={'passed':True,'ticks':60,'actual_yaw':measured,'expected_yaw':expected}
            c=command(frame,angle=0);c['pitch']=-2*DEGREES_PER_UNIT
            frame=env.step(c)['frame']
            assert abs(frame['info']['pitch']+2*DEGREES_PER_UNIT)<.0005,'Pitch sign or small angle lost'
            report['angle_clock']['actual_pitch']=frame['info']['pitch']
            frame=env.reset(12042);c=command(frame,walk=True)
            assert env.call('source_submit',action=c)['receipt']['disposition']=='accepted'
            assert env.call('source_submit',action=c)['receipt']['disposition']=='duplicate'
            frame=env.call('source_advance',ticks=3)['frame'];later=command(frame)
            frame=env.call('source_advance',ticks=4)['frame']
            assert env.call('source_submit',action=later)['receipt']['disposition']=='late'
            frame=env.call('source_advance',ticks=1)['frame'];assert not any(frame['events'][-1]['keys'])
            displacement=float(np.linalg.norm(np.array(frame['info']['position'])-np.array(initial['info']['position'])))
            assert displacement<=5.4*(8/60)+.1,'Control throughput multiplied movement speed'
            frame=env.reset(12042);assert env.call('source_submit',action=c)['receipt']['disposition']=='stale_epoch'
            env.call('source_pause')
            try:env.call('source_submit',action=command(frame))
            except (RuntimeError,ValueError):pass
            else:raise AssertionError('Paused generation accepted action')
            report['execution_faults']={'passed':True,'checks':['duplicate','late','deadline release','reset epoch','pause invalidation']}
            frame=env.reset(12042)
            batch=FullSourceBatch(model);single=FullSourceBatch(model)
            for i in range(4):batch.reset(i,frame,'network_only',12042+i);single.reset(i,frame,'network_only',12042+i)
            commands,actions,_=batch.act(list(range(4)),[frame]*4)
            errors=[]
            for i in range(4):
                c2,a2,_=single.act([i],[frame]);assert commands[i]==c2[0]
                errors.append(float(np.max(np.abs(np.array(actions[i].probabilities)-np.array(a2[0].probabilities)))))
                assert errors[-1]<2e-4
                for x,y in zip(batch.memories[i].state,single.memories[i].state):torch.testing.assert_close(x,y,atol=5e-4,rtol=2e-4)
            report['source_batch_parity']={'passed':True,'max_abs':max(errors),'environments':4}
        # Separate realtime load test: network inference is real, scripted actuator
        # commands isolate execution timing. These results are NOT source gameplay.
        with FullSourceEnv(path,root=root,realtime=True) as env:
            frame=env.reset(12042);actor=FullSourceBatch(model)
            # Warm kernels before starting the real physics clock, without advancing actor state.
            warm=FullSourceBatch(model);warm.reset(0,frame,'network_only',12042);warm.act([0],[frame]);del warm
            startup=time.perf_counter();frame=env.start();report['control_startup_seconds']=time.perf_counter()-startup
            actor.reset(0,frame,'network_only',12042)
            begin=time.monotonic();rows=[];samples={};phases={};frames=[]
            while time.monotonic()-begin<duration:
                elapsed=time.monotonic()-begin;phase='slow' if 4<=elapsed<6 else 'healthy'
                samples[frame['decision']]=frame['sample_wall'];phases[frame['decision']]=phase
                frame_rpc=dict(env.env.client.last_timing);frame_transport=env.last_transport
                at=time.perf_counter();actor.act([0],[frame]);inference_end=time.perf_counter();inference_ms=(inference_end-at)*1000
                if phase=='slow':time.sleep(.12)
                c=command(frame,angle=DEGREES_PER_UNIT*2,walk=True)
                reply=env.call('source_exchange',action=c)
                rows.append({'decision':frame['decision'],'phase':phase,'inference_ms':inference_ms,'receipt':reply['receipt'],
                    'frame_timing':{k:frame[k] for k in ('sample_wall','draw_wall','capture_wall','encode_wall')},
                    'frame_rpc':frame_rpc,'frame_transport':frame_transport,'submit_rpc':dict(env.env.client.last_timing),
                    'inference_start_wall':at,'inference_end_wall':inference_end})
                next_frame=reply['frame'];frames.append(next_frame)
                if next_frame['terminated'] or next_frame['truncated']:break
                assert next_frame['observation']>frame['observation'];frame=next_frame
            env.call('source_pause')
            trace=sorted(env.env.run_dir.glob('source-ticks-*.jsonl'))[-1]
            events=[json.loads(line) for line in trace.read_text().splitlines()]
            first={}
            for e in events:
                if e['decision'] in samples and (abs(e['requested_yaw'])>0 or any(e['keys'])):first.setdefault(e['decision'],e['wall'])
            delays=[(first[k]-samples[k])*1000 for k in first if phases[k]=='healthy']
            healthy=[r for r in rows if r['phase']=='healthy'];slow=[r for r in rows if r['phase']=='slow']
            # Missed capture windows count, not only the subset which produced submissions.
            missed=sum(max(0,b['decision']-a1['decision']-1) for a1,b in zip(rows,rows[1:]) if a1['phase']==b['phase']=='healthy')
            late=sum(r['receipt']['disposition']!='accepted' for r in healthy)
            stats={'healthy_submissions':len(healthy),'healthy_late':late,'healthy_skipped_windows':missed,
                   'slow_late':sum(r['receipt']['disposition']=='late' for r in slow),
                   'p95_ms':float(np.percentile(delays,95)) if delays else None,
                   'p99_ms':float(np.percentile(delays,99)) if delays else None,
                   'max_tick_yaw':max(abs(e['actual_yaw']) for e in events),
                   'max_speed':max(f['info']['speed'] for f in frames),
                   'simulation_seconds':frame['info']['simulation_time'],'wall_seconds':time.monotonic()-begin,
                   'first_effects':len(delays),'render_fps_limit':frame['render_fps_limit'],
                   'probe_duration_seconds':duration,'timing_load':'one full source policy, one 640x360 engine; scripted control'}
            stats.update(control_execution_audit(rows,events,2*DEGREES_PER_UNIT))
            stats['passed']=bool(delays and stats['p95_ms']<50 and stats['miss_rate']<.01 and stats['slow_late']>0 and stats['max_speed']<=5.41)
            write_json(out/'realtime-rows.json',rows);write_json(out/'realtime-events.json',events)
            report['realtime']=stats
        report['status']='passed' if report['realtime']['passed'] else 'realtime_gate_failed'
    except BaseException as e:
        report.update(status='failed',error=repr(e),traceback=traceback.format_exc());raise
    finally:
        report['finished']=time.time();write_json(out/'report.json',report)

if __name__=='__main__':
    import os
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p.add_argument('--realtime-seconds',type=float,default=10);a=p.parse_args()
    with gpu_display() as env:os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1';run(a)
