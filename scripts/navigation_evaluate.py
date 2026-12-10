"""Same public visual loop for verification, approved A demonstrations and B.

Scenario/truth ownership stays in this runner, outside the controller. Diagnostics
are stored separately from the observation/action arrays supplied to learning.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.cloud import gpu_display,graphics_check
from valorant_lab.navigation.observation import public_from_response,NOOP,lockstep_execution
from valorant_lab.navigation.localization import MinimapLocalizer
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.controller import VisualFollower
from valorant_lab.navigation.scoring import NavigationScore,SCORING_VERSION,SELECTION_VERSION


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=900);p.add_argument('--engineering',action='store_true')
    p.add_argument('--record',action='store_true');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--graph',default='configs/navigation_graph_lotus_a_v1.json')
    p.add_argument('--without-shared-recovery',action='store_true')
    p.add_argument('--model-sha');p.add_argument('--device',default='cuda');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[];error=None
    try:
        import cv2
        cv2.setNumThreads(1)
        panel=json.loads(a.panel.read_text(encoding='utf-8'));graph=CorridorGraph(a.root/a.graph,engineering=a.engineering)
        model=None;model_sha=None
        if a.checkpoint:
            from valorant_lab.navigation.learned import load_navigation_policy,LearnedFollower
            import torch
            torch.set_num_threads(4)
            model,model_sha=load_navigation_policy(a.checkpoint,a.device,a.model_sha)
        if len(panel['tasks'])>256:raise ValueError('Trajectory count bound')
        context=nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()
        with context as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for task in panel['tasks']:
                    if time.monotonic()-began>a.seconds:raise TimeoutError('Batch wall limit')
                    directory=a.output/task['id'];directory.mkdir()
                    loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
                    actor=(VisualFollower(loc,graph,shared_recovery=not a.without_shared_recovery) if model is None
                           else LearnedFollower(loc,graph,model,a.device,shared_recovery=not a.without_shared_recovery))
                    actor.set_goal(task['goal'])
                    score=NavigationScore(graph.data['nodes'][task['goal']]['point'],graph.data['arrival_radius'])
                    response=env.client.call('reset',seed=task['seed'],nav_spawn=task['start'],nav_yaw=task['yaw'])
                    previous=NOOP;actor_rows=[];capture=[];times=[]
                    limit=min(1200,int(task.get('max_sim_seconds',60)*20))
                    if limit<20:raise ValueError('Invalid episode time budget')
                    for step in range(limit):
                        if time.monotonic()-began>a.seconds:raise TimeoutError('Batch wall limit')
                        obs=public_from_response(response,previous)
                        at=time.perf_counter();action,decision=actor.decide(obs);ms=(time.perf_counter()-at)*1000;times.append(ms)
                        if score.route is None and actor.path and decision.get('pose'):
                            pose=decision['pose'];score.set_route([[pose.x,pose.z],*actor.path])
                        decision={k:(asdict(v) if k=='pose' else v.tolist() if isinstance(v,np.ndarray) else v) for k,v in decision.items()}
                        actor_rows.append({'frame_id':obs.frame_id,'capture_time':obs.capture_time,'action':action,'decision':decision,'ms':ms})
                        if a.record:
                            capture.append((obs.rgb.copy(),obs.minimap.copy(),obs.previous_action,action,
                                decision.get('features',[0.]*12),obs.capture_time,obs.frame_id,obs.dt,
                                bool('features' in decision and actor.state not in ('failed','recovery','relocalize_before_recovery'))))
                        if step==0 or step%40==0:
                            Image.fromarray(obs.rgb).save(directory/f'rgb-{step:04d}.png')
                        # Outcome is checked after actual execution, never label by intended motion.
                        before=response;response=env.client.call('step',action=list(action))
                        previous=lockstep_execution(response,before,action)
                        actor_rows[-1]['execution']=response['nav_execution']
                        score.add(response['info'],previous,actor.state)
                        if actor.state in ('arrived','failed') or response['terminated'] or response['truncated']:break
                    result=score.result(actor.state=='arrived',actor.reason or actor.state)
                    result.update(id=task['id'],split=task['split'],goal=task['goal'],steps=step+1,
                        recovery_count=actor.recoveries,recovery_seconds=actor.recovery_total,
                        recovery_events=actor.recovery_events,shared_recovery_enabled=not a.without_shared_recovery,
                        actor_ms=dict(zip(['p50','p95','p99','max'],np.percentile(times,[50,95,99,100]).tolist())),
                        train_eligible=False,teacher_source=('learned-B' if model is not None else 'rule-A-unapproved' if a.engineering else 'rule-A'),
                        model_sha256=model_sha,shared_safety_steps=getattr(actor,'shared_safety_steps',0),
                        group_id=task.get('group_id'),family=task.get('family'),epoch_reset=True)
                    (directory/'diagnostics.json').write_text(json.dumps(score.rows))
                    (directory/'actor.json').write_text(json.dumps(actor_rows))
                    if a.record:
                        # No truth fields here. Quality approval is a separate audit.
                        np.savez_compressed(directory/'public-trajectory.npz',
                            rgb=np.stack([x[0] for x in capture]),minimap=np.stack([x[1] for x in capture]),
                            previous_actions=np.array([x[2] for x in capture],np.int64),actions=np.array([x[3] for x in capture],np.int64),
                            goals=np.array([x[4] for x in capture],np.float32),capture_time=np.array([x[5] for x in capture]),
                            frame_id=np.array([x[6] for x in capture],np.int64),dt=np.array([x[7] for x in capture],np.float32),
                            label_eligible=np.array([x[8] for x in capture],bool),phase=np.zeros(len(capture),np.uint8),
                            expert=np.zeros(len(capture),bool),valid=np.ones(len(capture),bool))
                    (directory/'result.json').write_text(json.dumps(result,indent=2));rows.append(result)
                    (a.output/'progress.json').write_text(json.dumps({'completed':len(rows),'total':len(panel['tasks']),'success':sum(x['strict_success'] for x in rows)}))
    except BaseException as e:
        error=str(e);(a.output/'first-error.txt').write_text(traceback.format_exc())
    result={'status':'failed' if error else 'complete','error':error,'episodes':rows,'completed':len(rows),
            'success':sum(x['strict_success'] for x in rows),'false_arrivals':sum(x['false_arrival'] for x in rows),
            'elapsed_seconds':time.monotonic()-began,'learning_updates':0,'engineering':a.engineering,
            'controller':'B' if a.checkpoint else 'A','model_sha256':model_sha}
    result.update(scoring_version=SCORING_VERSION,selection_version=SELECTION_VERSION)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
    return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
