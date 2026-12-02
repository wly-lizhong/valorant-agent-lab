"""Fixed distance/yaw matrix. Inference only; no training or success-rule changes."""
from __future__ import annotations
import argparse
import base64
import concurrent.futures as futures
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
import numpy as np
from PIL import Image
from ..dataset import sha256, write_json
from ..env import ValorantEnv, ROOT
from .diagnostic_batch import BatchedSequenceActor
from .contract import NOOP

MODELS = {"B003": "66a00c9d5461a9c2ec5af9ddce7f3c714e40c1e46bc00c76f45616768819908a",
          "B009": "69abf1a16814b30f807551c331e1e19da78c85a531809050fed1aaa56643e3d1"}


def cases(template):
    direction = np.array(template['start']) - np.array(template['enemies'][0])
    direction[1] = 0
    direction /= np.linalg.norm(direction)
    result = []
    for distance in (3, 6, 9, 13):
        for offset in (-2, -1, 0, 1, 2):
            c = copy.deepcopy(template)
            c.update(id=f"diagnostic-distance-{distance}-yaw-{offset}", start_jitter=0,
                     yaw_jitter=0, start_pitch=0, enemy_probability=1, enemy_fire=False,
                     max_steps=200, start=(np.array(c['enemies'][0])+distance*direction).tolist())
            c['start_yaw'] = math.degrees(math.atan2(-direction[0], direction[2]))+offset
            result.append({'distance': distance, 'offset': offset, 'seed': 12042, 'scenario': c})
    return result


def view(response):
    return response['diagnostic']['view'] if response.get('diagnostic') else response['view']


def evidence(directory, index, frame, response):
    Image.fromarray(frame).save(directory/f'input-{index:04d}.png')
    raw = response.get('diagnostic')
    if raw:
        pixels = np.frombuffer(base64.b64decode(raw['rgb']), np.uint8).reshape(raw['height'], raw['width'], 3)
        Image.fromarray(pixels).save(directory/f'render-{index:04d}.jpg', quality=92)
    write_json(directory/f'state-{index:04d}.json', {'info':response['info'], 'view':view(response)})


def call(env, command, **kwargs):
    response = env.client.call(command, **kwargs)
    return env._observation(response), response


def run(args):
    import torch
    from .training import load_policy
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'started_unix':time.time(), 'learning_updates':0, 'split':'train/diagnostic',
              'prechecks':[], 'profiles':[], 'episodes':[], 'models':{}, 'status':'running',
              'expected_episodes':40, 'maximum_seconds':3600, 'precision':'FP32',
              'target_pixels':'Projected head/feet and manual rendered-image inspection, not segmentation'}
    def save(): write_json(output/'summary.json', report)
    def expired(*_): raise TimeoutError('Fixed A wall-clock budget exhausted')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(3600)
    try:
        for name in MODELS:
            path = Path(getattr(args, name.lower()))
            digest = sha256(path)
            if digest != MODELS[name]: raise ValueError('Wrong model identity: '+name)
            report['models'][name] = {'sha256':digest, 'path':str(path)}
        template = json.loads((Path(args.root)/'configs/lotus_shooting.json').read_text())
        matrix = cases(template)
        for case in matrix:
            path = output/(case['scenario']['id']+'.json')
            write_json(path, case['scenario']); case['path'] = str(path)
        write_json(output/'frozen-matrix.json', matrix)
        model, _ = load_policy(args.b003, 'cuda')
        with contextlib.ExitStack() as stack, futures.ThreadPoolExecutor(max_workers=4) as pool:
            checks = [c for c in matrix if c['offset']==0]
            envs = [stack.enter_context(ValorantEnv(c['path'],root=args.root)) for c in checks]
            frames=[]
            for index,(case,env) in enumerate(zip(checks,envs)):
                directory=output/f"precheck-{case['distance']}"; directory.mkdir()
                frame,response=call(env,'reset',seed=case['seed'],diagnostic=True)
                evidence(directory,0,frame,response)
                start=np.array(response['info']['position'])
                # Control-only check: same seed, five forward then five backward ticks.
                for step in range(13):
                    action=list(NOOP)
                    if step>=3: action[0]=1 if step<8 else 2
                    frame,last=call(env,'step',action=action)
                    if step==7: moved=float(np.linalg.norm(np.array(last['info']['position'])-start))
                target=view(response)['targets'][0]
                valid=bool(target['head_line_of_sight'] and not target['behind_camera'] and
                           target['head_in_viewport'] and last['info']['grounded'] and moved>.1)
                report['prechecks'].append({'distance':case['distance'],'valid':valid,'moved':moved,
                                            'initial':response['info'],'target':target})
                frames.append(frame)
                save()
            # Small deterministic numerical/state gate before using batches.
            at=time.monotonic()
            single=BatchedSequenceActor(model); batched=BatchedSequenceActor(model)
            for slot in range(4): single.reset(slot);batched.reset(slot)
            maximum=0.
            for _ in range(3):
                ba,bp=batched.act(list(range(4)),frames)
                for slot in range(4):
                    sa,sp=single.act([slot],[frames[slot]])
                    if not np.array_equal(ba[slot],sa[0]): raise ValueError('Batch action parity failed')
                    error=max(float(np.max(np.abs(np.array(x)-np.array(y)))) for x,y in zip(bp[slot],sp[0]))
                    maximum=max(maximum,error)
                    if error>2e-4: raise ValueError('Batch probability parity failed')
                    for x,y in zip(single.states[slot],batched.states[slot]):
                        torch.testing.assert_close(x,y,atol=5e-4,rtol=2e-4)
                    single.acknowledge(slot,sa[0]);batched.acknowledge(slot,ba[slot])
            report['batch_parity']={'passed':True,'max_probability_abs':maximum,'steps':3,'seconds':time.monotonic()-at}
            # Reuse only the four control checks, never score these as model episodes.
            for n in (1,2,4):
                actor=BatchedSequenceActor(model)
                for i in range(n): actor.reset(i)
                gpu=[];engine=[];at=time.monotonic();count=0
                while count<20 and time.monotonic()-at<35:
                    before=time.perf_counter();actions,_=actor.act(list(range(n)),frames[:n]);gpu.append(time.perf_counter()-before)
                    before=time.perf_counter()
                    jobs=[pool.submit(call,envs[i],'step',action=actions[i].tolist()) for i in range(n)]
                    for i,job in enumerate(jobs):
                        frames[i],r=job.result();actor.acknowledge(i,r['info']['action_applied'])
                    engine.append(time.perf_counter()-before);count+=1
                seconds=time.monotonic()-at
                report['profiles'].append({'environments':n,'frames':n*count,'seconds':seconds,
                    'frames_per_second':n*count/seconds,'inference_batch_seconds':sum(gpu),
                    'engine_batch_seconds':sum(engine),'precheck_context_only':True})
                save()
        # Four is the scene-precheck cap; do not create extra unscored probe scenes for eight.
        report['parallelism']=max(report['profiles'],key=lambda x:x['frames_per_second'])['environments']
        report['eight_not_sampled']='Four scene/control prechecks already consumed; preserve fixed budget.'
        del model
        for name in MODELS:
            model,_=load_policy(getattr(args,name.lower()),'cuda')
            n=report['parallelism']
            valid_dist={c['distance'] for c in report['prechecks'] if c['valid']}
            for pos in range(0,len(matrix),n):
                group=matrix[pos:pos+n]
                with contextlib.ExitStack() as stack, futures.ThreadPoolExecutor(max_workers=n) as pool:
                    actor=BatchedSequenceActor(model);active={}
                    for slot,case in enumerate(group):
                        if case['distance'] not in valid_dist:
                            report['episodes'].append({'model':name,'distance':case['distance'],'offset':case['offset'],'valid':False});continue
                        env=stack.enter_context(ValorantEnv(case['path'],root=args.root))
                        directory=output/f"{name}-{case['scenario']['id']}";directory.mkdir()
                        frame,response=call(env,'reset',seed=case['seed'],diagnostic=True)
                        evidence(directory,0,frame,response);actor.reset(slot)
                        stream=stack.enter_context((directory/'trace.jsonl').open('w'))
                        active[slot]={'env':env,'case':case,'dir':directory,'frame':frame,'response':response,
                                      'video':[Image.fromarray(frame)],'stream':stream,'first_shot':None,
                                      'zero_steps':0,'stationary_steps':0,'position':np.array(response['info']['position']),
                                      'started':time.monotonic(),'inference':[]}
                    for step in range(200):
                        if not active:break
                        slots=list(active);before=time.perf_counter()
                        actions,probs=actor.act(slots,[active[i]['frame'] for i in slots])
                        seconds=time.perf_counter()-before
                        jobs=[pool.submit(call,active[s]['env'],'step',action=a.tolist(),diagnostic=(step+1)%25==0) for s,a in zip(slots,actions)]
                        for index,(slot,job) in enumerate(zip(slots,jobs)):
                            item=active[slot];frame,r=job.result();info=r['info'];actor.acknowledge(slot,info['action_applied'])
                            item['inference'].append(seconds);item['frame']=frame;item['response']=r
                            if info['shots'] and item['first_shot'] is None:item['first_shot']=info['simulation_time']
                            item['zero_steps']+=int(info['action_applied']==list(NOOP))
                            position=np.array(info['position']);item['stationary_steps']+=int(np.linalg.norm(position-item['position'])<.001);item['position']=position
                            item['stream'].write(json.dumps({'step':step,'probabilities':probs[index], 'requested':actions[index].tolist(),'info':info,'view':view(r)})+'\n')
                            if (step+1)%5==0:item['video'].append(Image.fromarray(frame))
                            if r.get('diagnostic'):evidence(item['dir'],step+1,frame,r)
                            if r['terminated'] or r['truncated'] or step==199:
                                item['video'][0].save(item['dir']/'rollout.webp',save_all=True,append_images=item['video'][1:],duration=250,loop=0)
                                report['episodes'].append({'model':name,'distance':item['case']['distance'],'offset':item['case']['offset'],
                                    'valid':True,'steps':step+1,'final':info,'first_shot':item['first_shot'],
                                    'zero_steps':item['zero_steps'],'stationary_steps':item['stationary_steps'],
                                    'seconds':time.monotonic()-item['started'],'inference_p95_ms':float(np.percentile(item['inference'],95)*1000)})
                                del active[slot];save()
            del model
        report['status']='completed'
    except BaseException as error:
        report.update(status='failed',error=repr(error),first_traceback=traceback.format_exc());raise
    finally:
        signal.alarm(0);report['seconds']=time.monotonic()-started;save()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--b003',required=True);parser.add_argument('--b009',required=True)
    parser.add_argument('--root',default=str(ROOT));parser.add_argument('--output',required=True)
    args=parser.parse_args()
    from ..cloud import gpu_display
    with gpu_display() as env:
        os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1';run(args)

if __name__=='__main__':main()
