"""F0: fixed 6 train diagnostic scenes x 2 source runtimes, zero updates."""
import argparse,concurrent.futures as futures,contextlib,dataclasses,json,os,signal,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from valorant_lab.cloud import gpu_display
from valorant_lab.dataset import write_json,sha256
from valorant_lab.sequence.full_source import FullSourceEnv,FullSourceBatch,load_source,raw_frame

SCENES=('lotus_route','lotus_shooting','lotus_close_engagement','lotus_capture_left','lotus_capture_right','lotus_reload')

def run(a):
    gate=json.loads(Path(a.gate).read_text())
    if gate.get('status')!='passed':raise ValueError('F0 requires actual engineering and realtime gates passed')
    if gate.get('realtime',{}).get('execution_audit_version',0)<2:
        raise ValueError('F0 requires actual execution and angle-completion audit, not submission-only acceptance')
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False);root=Path(a.root)
    report={'status':'running','learning_updates':0,'split':'train/diagnostic','expected_episodes':12,
            'episodes':[],'started':time.time(),'gate_sha256':sha256(Path(a.gate)),'parallelism':4}
    def save():write_json(output/'summary.json',report)
    def expired(*_):raise TimeoutError('F0 20-minute wall budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1200)
    try:
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model,identity=load_source(a.reference);report['model_identity']=identity['artifacts'];save()
        scenarios=[]
        for name in SCENES:
            c=json.loads((root/'configs'/f'{name}.json').read_text());c.update(width=640,height=360,render_width=640,render_height=360)
            path=output/(name+'.json');write_json(path,c);scenarios.append(path)
        for mode in ('network_only','author_runtime'):
            for start in (0,4):
                with contextlib.ExitStack() as stack,futures.ThreadPoolExecutor(max_workers=4) as pool:
                    actor=FullSourceBatch(model);active={}
                    for slot,path in enumerate(scenarios[start:start+4]):
                        env=stack.enter_context(FullSourceEnv(path,root=root));frame=env.reset(12042)
                        actor.reset(slot,frame,mode,12042);directory=output/(mode+'-'+path.stem);directory.mkdir()
                        active[slot]=dict(env=env,frame=frame,path=path,directory=directory,started=time.monotonic(),
                            stream=stack.enter_context((directory/'trace.jsonl').open('w')),
                            video=[Image.fromarray(raw_frame(frame)).resize((480,270))],overrides={},resets=0,
                            false_shots=0,stationary=0,after_kill_distance=0.,last=np.array(frame['info']['position']),
                            inference=[],zero_actions=0)
                    for _ in range(480):
                        if not active:break
                        slots=list(active);before=time.perf_counter()
                        commands,actions,meta=actor.act(slots,[active[s]['frame'] for s in slots]);seconds=time.perf_counter()-before
                        jobs=[pool.submit(active[s]['env'].step,c) for s,c in zip(slots,commands)]
                        for slot,command,action,job in zip(slots,commands,actions,jobs):
                            item=active[slot];old=item['frame'];reply=job.result();frame=reply['frame'];info=frame['info']
                            if reply['receipt']['disposition']!='accepted':raise ValueError('Lockstep source action rejected')
                            distance=float(np.linalg.norm(np.array(info['position'])-item['last']));item['last']=np.array(info['position'])
                            item['stationary']+=int(distance<.001);item['zero_actions']+=int(not any(action.buttons) and command['yaw']==command['pitch']==0)
                            if old['info']['kills']>0:item['after_kill_distance']+=distance
                            visible=any(t.get('exists') and not t.get('dead') and t.get('head_line_of_sight') and t.get('head_in_viewport') for t in old['view']['targets'])
                            if not visible:item['false_shots']+=max(0,info['shots']-old['info']['shots'])
                            for reason in action.overrides:item['overrides'][reason]=item['overrides'].get(reason,0)+1
                            item['resets']+=len(action.resets);item['inference'].append(seconds);item['frame']=frame
                            item['stream'].write(json.dumps({'observation':old['observation'],'sample_wall':old['sample_wall'],
                                'prediction':dataclasses.asdict(action),'command':command,'receipt':reply['receipt'],'events':frame['events'],
                                'info':info,'view':frame['view']})+'\n')
                            if frame['decision']%4==0:item['video'].append(Image.fromarray(raw_frame(frame)).resize((480,270)))
                            if frame['terminated'] or frame['truncated'] or frame['tick']>=1800:
                                item['video'][0].save(item['directory']/'rollout.webp',save_all=True,append_images=item['video'][1:],duration=250,loop=0)
                                report['episodes'].append(dict(mode=mode,scene=item['path'].stem,engine_seed=12042,final=info,
                                    strict_success=bool(info['is_success']),decisions=frame['decision'],simulation_seconds=frame['tick']/60,
                                    seconds=time.monotonic()-item['started'],no_visible_target_shots=item['false_shots'],
                                    stationary_decisions=item['stationary'],zero_actions=item['zero_actions'],post_kill_distance=item['after_kill_distance'],
                                    overrides=item['overrides'],memory_resets=item['resets'],inference_p95_ms=float(np.percentile(item['inference'],95)*1000)))
                                del active[slot];save()
        report['status']='completed'
    except BaseException as e:report.update(status='failed',error=repr(e),traceback=traceback.format_exc());raise
    finally:signal.alarm(0);report['finished']=time.time();save()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--reference',required=True)
    p.add_argument('--gate',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    with gpu_display() as env:os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1';run(a)
