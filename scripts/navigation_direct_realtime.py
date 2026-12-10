"""Small real-clock diagnostic; no gameplay success or BC claim from slow playback."""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
from dataclasses import asdict
import numpy as np


def main():
    p=argparse.ArgumentParser()
    for key in ('root','panel','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--model-sha');p.add_argument('--seconds',type=int,default=150)
    a=p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.task import GoalSpec,NavigationTask
    from valorant_lab.navigation.continuous_teacher import ContinuousTeacher
    from valorant_lab.navigation.direct_actor import DirectGoalActor,load_direct_policy
    from valorant_lab.navigation.realtime import NavigationRealtimeClient,public_from_realtime,factual_actions
    from valorant_lab.navigation.scoring import NavigationScore
    from valorant_lab.sequence.realtime_audit import audit_execution,append_pause_history
    from valorant_lab.navigation.replay import save_replay
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();results=[];error=None
    try:
        panel=json.loads(a.panel.read_text(encoding='utf-8'))
        if len(panel['tasks'])>4 or any(t.get('events') for t in panel['tasks']):
            raise ValueError('This realtime probe covers <=4 un-switched tasks; event timing is a separate gate')
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');model=None
        if a.checkpoint:
            import torch
            torch.set_num_threads(4);model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_SEQUENCE_PIPELINE']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root,realtime=True,timeout=10) as env:
                for case in panel['tasks']:
                    if time.monotonic()-began>a.seconds:raise TimeoutError('Realtime wall budget')
                    setup_started=time.monotonic()
                    directory=a.output/case['id'];directory.mkdir()
                    client=NavigationRealtimeClient(env.client);client.reset_scenario(case['seed'],case['start'],case['yaw'])
                    goal=GoalSpec(*case['goal'],graph.layer,graph.data['map_art_sha256'],1).validate_supported(
                        map_version=graph.data['map_art_sha256'],layer=graph.layer,static_region=graph.static)
                    loc=MinimapLocalizer(a.root/'nav-assets/lotus.png');loc.static_region=graph.visible_region or graph.static;loc.static_layer=graph.layer
                    def create_actor():
                        task=NavigationTask(client.frame['episode'],goal)
                        return (ContinuousTeacher(loc,graph,goal) if model is None else DirectGoalActor(loc,task,model,'cuda')),task
                    actor,task=create_actor();actor.decide(public_from_realtime(client.frame))
                    prepared_path=[v.copy() for v in actor.path] if model is None else None
                    prepared_names=list(actor.route_names) if model is None else None
                    # Discard the warm state/action, as in the established RT runner.
                    actor,task=create_actor()
                    if model is None:
                        # Static route from the real reset image is a setup
                        # product, not an unexecuted action or visual memory.
                        actor.path=prepared_path;actor.route_names=prepared_names;actor.episode=client.frame['episode']
                    frame=client.start();previous=None;setup_seconds=time.monotonic()-setup_started
                    score=NavigationScore([goal.x,0,goal.z],goal.radius)
                    rows=[];ticks=[];receipts={};replay=[];closure=None;episode_error=None;start=time.monotonic();first_tick=frame['tick']
                    try:
                        for i in range(600):
                            if time.monotonic()-began>a.seconds or time.monotonic()-start>case.get('max_sim_seconds',25)+5:raise TimeoutError('Realtime task wall bound')
                            if frame['tick']-first_tick>=int(case.get('max_sim_seconds',25)*60):break
                            obs=public_from_realtime(frame,previous);at=time.perf_counter();action,decision=actor.decide(obs);end=time.perf_counter()
                            state=actor.state if model is None else task.state
                            row=dict(frame=obs.frame_id,capture=frame['capture_wall'],sample=frame['sample_wall'],decide_begin=at,decide_end=end,
                                actual_previous_action=obs.previous_action,actual_ticks=obs.execution_actions,action=action,state=state)
                            replay.append((frame['capture_wall'],obs.rgb.copy(),obs.minimap.copy()))
                            previous=frame;frame=client.exchange(action);row['receipt']=client.last_receipt;rows.append(row)
                            receipts[client.last_receipt['action_id']]=client.last_receipt;ticks.extend(frame['history'])
                            canonical,actual=factual_actions(frame);score.add(frame['info'],canonical,state,(frame['tick']-previous['tick'])/60,actual)
                            if state in ('failed','arrived') or frame['terminated'] or frame['truncated']:break
                    except BaseException as exc:
                        episode_error=str(exc);(directory/'first-error.txt').write_text(traceback.format_exc())
                    finally:
                        reply=client.pause();(directory/'terminal-reply.json').write_text(json.dumps(reply))
                        try:ticks,closure=append_pause_history(frame,ticks,reply)
                        except Exception as exc:episode_error=episode_error or str(exc)
                    state=actor.state if model is None else task.state
                    result=score.result(state=='arrived' and episode_error is None,episode_error or actor.reason or state)
                    result.update(id=case['id'],error=episode_error,clock='realtime',controller='A-continuous' if model is None else 'N1-independent',
                        model_sha256=a.model_sha,train_eligible=False,observed_images=len(rows),wall_seconds=time.monotonic()-start,
                        setup_seconds=setup_seconds,skipped_observations=client.skipped_observations,terminal_closure=closure)
                    if rows:
                        times=np.array([r['capture'] for r in rows]);period=np.diff(times)
                        result['independent_observation_hz']=(len(rows)-1)/(times[-1]-times[0]) if len(rows)>1 else 0.
                        result['cycle_ms']=np.percentile(period*1000,[50,95,99]).tolist() if len(period) else None
                        result['image_age_ms']=np.percentile([(r['decide_begin']-r['capture'])*1000 for r in rows],[50,95,99]).tolist()
                        result['inference_ms']=np.percentile([(r['decide_end']-r['decide_begin'])*1000 for r in rows],[50,95,99]).tolist()
                    if ticks and receipts:
                        try:result['execution']=audit_execution(receipts,ticks,final_tick=closure['final_tick'] if closure else frame['tick'],
                            terminal=frame['terminated'] or frame['truncated'],closure=closure)
                        except Exception as exc:result['audit_error']=str(exc);result['strict_success']=False
                        effective={h['action_id']:h['begin_wall'] for h in reversed(ticks) if h['action_id']}
                        latency=[(effective[r['receipt']['action_id']]-r['sample'])*1000 for r in rows if r['receipt']['action_id'] in effective]
                        result['observation_to_effect_ms']=np.percentile(latency,[50,95,99]).tolist() if latency else None
                    (directory/'actor.json').write_text(json.dumps(rows));(directory/'actual-ticks.json').write_text(json.dumps(ticks))
                    (directory/'diagnostics.json').write_text(json.dumps(score.rows))
                    if replay:save_replay(directory/'replay.webp',replay,label=result['controller']+' / REALTIME')
                    (directory/'result.json').write_text(json.dumps(result,indent=2));results.append(result)
    except BaseException as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc())
    result=dict(status='failed' if error else 'complete',error=error,episodes=results,completed=len(results),
        success=sum(r['strict_success'] for r in results),seconds=time.monotonic()-began,learning_updates=0,train_eligible=False)
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='episodes'}))
    return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
