"""Bounded REAL 60Hz/20Hz navigation, factual timestamps and whole tick history.

An inference/deadline failure stays a failure. No repeated frames, fake actions,
or conversion of this realtime stream into expert training data.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json,os,time,traceback
from contextlib import nullcontext
import numpy as np
from PIL import Image
from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.cloud import graphics_check,gpu_display
from valorant_lab.navigation.localization import MinimapLocalizer
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.controller import VisualFollower
from valorant_lab.navigation.realtime import NavigationRealtimeClient,public_from_realtime,factual_actions
from valorant_lab.navigation.scoring import NavigationScore,SCORING_VERSION
from valorant_lab.sequence.realtime_client import previous_executed_action
from valorant_lab.sequence.realtime_audit import audit_execution,append_pause_history


def main():
    p=argparse.ArgumentParser()
    for name in ('root','output','panel'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=300);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--graph',default='configs/navigation_graph_lotus_a_v1.json')
    p.add_argument('--scenario',default='configs/navigation_lotus_v1.json')
    p.add_argument('--engineering',action='store_true');p.add_argument('--record-replay',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();results=[];error=None;model=None;model_sha=None
    try:
        # Resolve optional artifact dependencies before opening the engine. A
        # missing source file must not discard a completed real-time episode.
        if a.record_replay:
            from valorant_lab.navigation.replay import save_replay
        import cv2
        cv2.setNumThreads(1)
        if a.checkpoint:
            import torch
            from valorant_lab.navigation.learned import load_navigation_policy,LearnedFollower
            torch.set_num_threads(4);model,model_sha=load_navigation_policy(a.checkpoint,a.device)
        graph=CorridorGraph(a.root/a.graph,engineering=a.engineering)
        panel=json.loads(a.panel.read_text(encoding='utf-8'))
        if len(panel['tasks'])>12:raise ValueError('Realtime batch limited to12 tasks')
        context=nullcontext(os.environ.copy()) if os.name=='nt' or graphics_check()['ok'] else gpu_display()
        with context as display:
            os.environ.update(display)
            if os.name!='nt':os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            os.environ['VALORANT_LAB_SEQUENCE_PIPELINE']='1'
            with ValorantNavigationEnv(a.root/a.scenario,root=a.root,timeout=10,realtime=True) as env:
                for task in panel['tasks']:
                    if time.monotonic()-began>a.seconds:raise TimeoutError('Realtime batch deadline')
                    d=a.output/task['id'];d.mkdir();client=NavigationRealtimeClient(env.client)
                    client.reset_scenario(task['seed'],task['start'],task['yaw'])
                    # Template construction is setup, not repeated on every frame.
                    loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
                    actor=VisualFollower(loc,graph) if model is None else LearnedFollower(loc,graph,model,a.device)
                    # Warm global registration on the real reset image before clock.
                    loc.locate(public_from_realtime(client.frame))
                    if model is None:
                        actor.set_goal(task['goal']);actor.decide(public_from_realtime(client.frame))
                        actor=VisualFollower(loc,graph) # discard unexecuted preparation state
                    if model is not None:
                        warm_actor=LearnedFollower(loc,graph,model,a.device);warm_actor.set_goal(task['goal'])
                        warm_actor.decide(public_from_realtime(client.frame))
                        actor=LearnedFollower(loc,graph,model,a.device) # discard warm memory and actions
                    actor.set_goal(task['goal']);frame=client.start();previous=None
                    score=NavigationScore(graph.data['nodes'][task['goal']]['point'],graph.data['arrival_radius'])
                    history=[];receipts={};frames=[];replay=[];diagnostic_images=[];episode_error=None;start=time.monotonic();closure=None
                    first_tick=frame['tick'];max_ticks=int(task.get('max_sim_seconds',60)*60)
                    try:
                        for i in range(1200):
                            if frame['tick']-first_tick>=max_ticks:
                                episode_error='Simulation time limit';break
                            if time.monotonic()-began>a.seconds or time.monotonic()-start>task.get('max_sim_seconds',60)+5:
                                raise TimeoutError('Realtime episode deadline')
                            obs=public_from_realtime(frame,previous)
                            if a.record_replay:replay.append((frame['capture_wall'],obs.rgb.copy(),obs.minimap.copy()))
                            t=time.perf_counter();action,decision=actor.decide(obs);end=time.perf_counter()
                            if score.route is None and actor.path and decision.get('pose'):
                                pose=decision['pose'];score.set_route([[pose.x,pose.z],*actor.path])
                            # PNG encoding in the command deadline path caused
                            # periodic late actions. Buffer <=120 tiny frames and
                            # encode only after releasing the controls.
                            if i%10==0:diagnostic_images.append((i,obs.rgb.copy()))
                            row={'observation':frame['observation'],'tick':frame['tick'],'capture':frame['capture_wall'],
                                'sample':frame['sample_wall'],'decide_begin':t,'decide_end':end,'action':action,
                                'state':actor.state,'pose':asdict(decision['pose']) if 'pose' in decision else None,
                                'features':decision.get('features',np.zeros(12)).tolist(),'actual_previous_action':obs.previous_action,
                                'actual_execution_actions':obs.execution_actions}
                            previous=frame;frame=client.exchange(action);row['receipt']=client.last_receipt;frames.append(row)
                            receipts[client.last_receipt['action_id']]=client.last_receipt;history.extend(frame['history'])
                            actual,executed=factual_actions(frame);dt=(frame['tick']-previous['tick'])/60
                            score.add(frame['info'],actual,actor.state,dt,execution_actions=executed)
                            if actor.state in ('failed','arrived') or frame['terminated'] or frame['truncated']:break
                    except BaseException as exc:
                        episode_error=str(exc);(d/'first-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                    finally:
                        # Include actual trailing ticks and explicit unfinished
                        # commands; never pretend the final NOOP was executed.
                        reply=client.pause()
                        (d/'stop-reply.json').write_text(json.dumps(reply))
                        try:history,closure=append_pause_history(frame,history,reply)
                        except Exception as exc:
                            episode_error=episode_error or str(exc)
                            (d/'stop-error.txt').write_text(str(exc))
                    for image_index,rgb in diagnostic_images:
                        Image.fromarray(rgb).save(d/f'rgb-{image_index:04d}.png')
                    result=score.result(actor.state=='arrived' and episode_error is None,episode_error or actor.reason or actor.state)
                    result.update(id=task['id'],controller='B' if model else 'A',model_sha256=model_sha,
                        observed_images=len(frames),wall_seconds=time.monotonic()-start,
                        skipped_observations=client.skipped_observations,shared_safety_steps=getattr(actor,'shared_safety_steps',0),
                        recovery_count=actor.recoveries,recovery_seconds=actor.recovery_total,recovery_events=actor.recovery_events,
                        last_rgb_tick=frame['tick'],final_executed_tick=closure['final_tick'] if closure else None,
                        platform='windows' if os.name=='nt' else 'linux',
                        render_size=[env.config['render_width'],env.config['render_height']],scenario=a.scenario,
                        train_eligible=False,error=episode_error)
                    if frames:
                        capture=np.array([f['capture'] for f in frames]);period=np.diff(capture)
                        result['independent_observation_hz']=(len(capture)-1)/(capture[-1]-capture[0]) if len(capture)>1 else 0
                        result['cycle_ms']=np.percentile(period*1000,[50,95,99]).tolist() if len(period) else None
                        result['image_age_at_decision_ms']=np.percentile([(f['decide_begin']-f['capture'])*1000 for f in frames],[50,95,99]).tolist()
                    if history and receipts:
                        try:result['execution']=audit_execution(receipts,history,final_tick=closure['final_tick'] if closure else frame['tick'],terminal=frame['terminated'] or frame['truncated'],closure=closure)
                        except Exception as exc:result['execution_audit_error']=str(exc);result['strict_success']=False
                        effective={h['action_id']:h['begin_wall'] for h in reversed(history) if h['action_id']}
                        latencies=[(effective[f['receipt']['action_id']]-f['sample'])*1000 for f in frames if f['receipt']['action_id'] in effective]
                        result['observation_to_effect_ms']=np.percentile(latencies,[50,95,99]).tolist() if latencies else None
                    (d/'actor.json').write_text(json.dumps(frames));(d/'actual-ticks.json').write_text(json.dumps(history))
                    (d/'diagnostics.json').write_text(json.dumps(score.rows))
                    result['replay_status']='pending' if a.record_replay else 'not_requested'
                    (d/'result.json').write_text(json.dumps(result,indent=2))
                    if a.record_replay:
                        result['replay']=save_replay(d/'replay.webp',replay,label=('B' if model else 'A')+' / '+task['id'])
                        result['replay_status']='complete'
                    (d/'result.json').write_text(json.dumps(result,indent=2));results.append(result)
                    (a.output/'progress.json').write_text(json.dumps({'completed':len(results),'success':sum(x['strict_success'] for x in results)}))
    except BaseException as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    result={'status':'failed' if error else 'complete','error':error,'episodes':results,'completed':len(results),
        'success':sum(x['strict_success'] for x in results),'false_arrivals':sum(x['false_arrival'] for x in results),
        'elapsed_seconds':time.monotonic()-began,'learning_updates':0,'train_eligible':False}
    result['scoring_version']=SCORING_VERSION
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='episodes'}))
    return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
