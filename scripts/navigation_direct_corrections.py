"""Replay real model train prefix -> neutral handoff -> actually verified A suffix.

Uses continuous final goals, not old waypoint-B data. Runtime teacher sees only
public pixels/known map. Truth verifies replay and scores, never chooses actions.
"""
import argparse,json,os,time,traceback
from pathlib import Path
from dataclasses import asdict
import numpy as np


def main():
    p=argparse.ArgumentParser()
    for k in ('root','panel','contexts','old-manifest','qualification','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--original-rollouts',type=Path,
        help='Required for legacy early-divergence selection; actual premature NOOP needs no reference trajectory')
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--collection-id',help='Explicit namespace for a later append-only aggregation round')
    p.add_argument('--premature-stop-only',action='store_true',
        help='Correct only an actually failed policy episode with visible premature NOOP; preserve legacy selection by default')
    p.add_argument('--stall-recovery-only',action='store_true',
        help='Failed train episodes only: first actual blocked-movement or premature-stop cut; ground-only teacher suffix')
    p.add_argument('--observed-history-return',action='store_true',
        help='Opt-in offline teacher return along verified public approach before ordinary conservative-grid planning')
    p.add_argument('--continuous-return-handoff',action='store_true',
        help='Versioned offline teacher v2: continue on the same observation without an artificial internal NOOP')
    p.add_argument('--post-backward-only',action='store_true',
        help='Failed train only: first actual >=3-window retreat followed by a non-backward action')
    p.add_argument('--supported-atomic-handoff',action='store_true',
        help='Offline v3 only: use supported current ground and switch owners at an acknowledged lockstep boundary without an extra tick')
    p.add_argument('--atomic-control-handoff',action='store_true',
        help='Conservative teacher only: switch at a fully acknowledged offline boundary without an artificial NOOP')
    p.add_argument('--stationary-turn-loop',action='store_true',
        help='Failed TRAIN only: include the first stationary alternating-turn loop among recoverable stalls')
    p.add_argument('--qualification-only',action='store_true',
        help='Verify the return teacher on held-out train sources without adding any expert labels')
    p.add_argument('--return-qualification',type=Path,
        help='Successful return-teacher qualification result from separate source groups')
    p.add_argument('--include-long-stall',action='store_true',
        help='With premature-stop-only, also include actual successful rollouts that stalled over the fixed 3s limit')
    p.add_argument('--localization-region',type=Path);p.add_argument('--localization-region-sha')
    a=p.parse_args()
    if not 0<a.seconds<=1200:raise ValueError('Bounded correction collection required')
    if a.include_long_stall and not a.premature_stop_only:raise ValueError('Explicit premature-stop selection required')
    if a.stall_recovery_only and (a.premature_stop_only or a.include_long_stall):
        raise ValueError('Select one explicit failure-cut contract')
    if a.observed_history_return and not a.stall_recovery_only:
        raise ValueError('Observed return requires explicit failed-train/ground-only contract')
    if a.continuous_return_handoff and not a.observed_history_return:
        raise ValueError('Continuous handoff requires the versioned return teacher')
    if a.post_backward_only and not (a.stall_recovery_only and a.continuous_return_handoff):
        raise ValueError('Post-backward collection requires failed-train continuous return teacher')
    if a.supported_atomic_handoff and not a.continuous_return_handoff:
        raise ValueError('Atomic supported handoff requires the versioned continuous teacher')
    if a.atomic_control_handoff and (a.observed_history_return or not a.stall_recovery_only):
        raise ValueError('Conservative atomic handoff requires explicit failed-train stall collection')
    if a.stationary_turn_loop and not a.stall_recovery_only:
        raise ValueError('Turn-loop selection requires failed-train stall collection')
    atomic_switch=a.supported_atomic_handoff or a.atomic_control_handoff
    strategy=('observed-history-return-v3' if a.supported_atomic_handoff else
              'observed-history-return-v2' if a.continuous_return_handoff else
              'observed-history-return-v1' if a.observed_history_return else 'conservative-grid-A')
    if (a.qualification_only or a.return_qualification) and not a.observed_history_return:
        raise ValueError('Return qualification flags require the explicit return teacher')
    if a.observed_history_return and not a.qualification_only and a.return_qualification is None:
        raise ValueError('Return teacher must first qualify on separate train sources')
    if a.original_rollouts is None and not (a.premature_stop_only or a.stall_recovery_only):
        raise ValueError('Early-divergence selection requires original teacher rollouts')
    if bool(a.localization_region)!=bool(a.localization_region_sha):raise ValueError('Paired region path and SHA required')
    a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();rows=[]
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.observation import NOOP,public_from_response,lockstep_execution
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.continuous_teacher import ContinuousTeacher
    from valorant_lab.navigation.task import GoalSpec,direct_goal_features
    from valorant_lab.navigation.scoring import NavigationScore
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_correction import correction_cuts,correction_id,replay_difference,select_premature_cuts,verify_context_region,recoverable_stall_cuts,post_backward_cuts,atomic_teacher_handoff,oscillation_recovery_cuts
    import cv2
    cv2.setNumThreads(1)
    try:
        contexts=json.loads((a.contexts/'result.json').read_text());panel=json.loads(a.panel.read_text())
        verify_context_region(contexts,a.localization_region_sha)
        tasks=panel['tasks'];old=NavigationDataset(a.old_manifest)
        if (contexts['status']!='complete' or contexts['model_sha256']!=a.model_sha
                or contexts.get('recorded_data_kind')!='unsupervised-policy-context'
                or not 1<=len(tasks)<=8 or any(t['split']!='train' for t in tasks)):
            raise ValueError('Wrong source context identity/split')
        qualified=json.loads(a.qualification.read_text())
        if (qualified['controller']!='A-continuous-teacher' or qualified['status']!='complete'
                or qualified['success']!=qualified['completed'] or qualified['completed']<16
                or qualified['false_arrivals']):raise ValueError('Teacher not independently qualified')
        if a.return_qualification:
            rq=json.loads(a.return_qualification.read_text())
            rqf=json.loads(a.return_qualification.with_name('frozen.json').read_text())
            groups={v['source_group_id'] for v in rq['teacher_suffix_results']}
            if (rq['status']!='complete' or not rq.get('qualification_only') or rq['completed']<1
                    or rq.get('qualified')!=rq['completed'] or rq['accepted']!=0
                    or rqf['teacher_strategy']!=strategy
                    or rqf['source_model_sha256']!=a.model_sha
                    or rqf['localization_region_sha256']!=a.localization_region_sha
                    or rqf['graph_sha256']!=file_sha(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
                    or rqf['return_teacher_sha256']!=file_sha(a.root/'src/valorant_lab/navigation/observed_return_teacher.py')
                    or any(t['group_id'] in groups for t in tasks)):
                raise ValueError('Return qualification is incomplete, incompatible, or overlaps collection sources')
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        recognition=None
        if a.localization_region:
            from valorant_lab.navigation.localization_region import load_region
            recognition=load_region(a.localization_region,a.localization_region_sha,graph=graph)
        frozen=dict(source_model_sha256=a.model_sha,source_context_result_sha256=file_sha(a.contexts/'result.json'),
            old_manifest_sha256=file_sha(a.old_manifest),qualification_sha256=file_sha(a.qualification),panel_sha256=file_sha(a.panel),
            graph_sha256=file_sha(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json'),
            max_cases=16,max_suffix_steps=500,max_seconds=a.seconds,prefix_expert=False,collection_id=a.collection_id,
            localization_region_sha256=a.localization_region_sha,include_actual_long_stall=a.include_long_stall,
            selection='first action divergence +4 executed windows; first10 continuous premature NOOP, train only',
            goal='current public goal at cut; future scripted goal changes not replayed after takeover',
            replay_tolerances=dict(pixel_position_m=.10,pixel_yaw_deg=1,rgb_mean=2,minimap_mean=1,truth_position_m=.01,truth_yaw_deg=.01))
        if a.premature_stop_only:
            frozen['selection']='failed policy episode only; first10 actual premature NOOP; no synthetic pause or successful-policy early-divergence correction'
            if a.include_long_stall:
                frozen['selection']='failed or actual translation stall>3s; first10 premature NOOP; no synthetic pause'
        if a.stall_recovery_only:
            frozen.update(selection='failed train only; earliest real blocked-motion20windows or premature-stop10windows',
                movement_window=20,min_moving_windows=10,max_visible_excursion_m=.12,ground_suffix_max_height_m=.4)
        if a.post_backward_only:
            frozen.update(selection='failed train only; first >=3 actual backward windows then non-backward, public retreat .15..1.5m, same goal and valid history',
                post_backward_only=True)
        if a.stationary_turn_loop:
            frozen.update(selection='failed train only: earliest real stall or stationary alternating-turn loop',
                turn_loop_window=20,turn_loop_min_reversals=6,turn_loop_min_degrees=60,
                turn_loop_max_excursion_m=.12,turn_loop_min_visible_distance_m=.5)
        frozen['teacher_strategy']=strategy
        frozen['qualification_only']=a.qualification_only
        frozen['control_handoff']=('offline-lockstep-owner-switch-v1' if atomic_switch else 'one-neutral-executed-window')
        frozen['return_qualification_sha256']=file_sha(a.return_qualification) if a.return_qualification else None
        frozen['return_teacher_sha256']=(file_sha(a.root/'src/valorant_lab/navigation/observed_return_teacher.py')
            if a.observed_history_return else None)
        context_rows={r['id']:r for r in contexts['episodes']}
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2))
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for case in tasks:
                folder=a.contexts/case['id'];actors=json.loads((folder/'actor.json').read_text())
                truth=json.loads((folder/'diagnostics.json').read_text())
                teacher_original=(json.loads((a.original_rollouts/case['id']/'actor.json').read_text())
                    if a.original_rollouts is not None else [])
                with np.load(folder/'trajectory.npz',allow_pickle=False) as f:source={k:f[k] for k in f.files}
                if source['expert'].any() or len(actors)!=len(source['actions']) or len(truth)!=len(actors):
                    raise ValueError('Incomplete or incorrectly supervised original prefix')
                selected=correction_cuts(case,actors,teacher_original)
                if a.stall_recovery_only:
                    selected=[] if context_rows[case['id']]['strict_success'] else recoverable_stall_cuts(case,actors)
                if a.stationary_turn_loop:
                    selected=[] if context_rows[case['id']]['strict_success'] else oscillation_recovery_cuts(case,actors)
                if a.post_backward_only:
                    selected=[] if context_rows[case['id']]['strict_success'] else post_backward_cuts(case,actors)
                if a.premature_stop_only:
                    selected=select_premature_cuts(selected,context_rows[case['id']],include_long_stall=a.include_long_stall)
                (a.output/(case['id']+'-cuts.json')).write_text(json.dumps(dict(source_context_sha256=file_sha(folder/'trajectory.npz'),cuts=selected)))
                for why,cut in selected:
                    name=correction_id(case['id'],why,a.collection_id)
                    if name in {e['id'] for e in old.episodes}:raise ValueError('Correction identity already exists; no overwrite/relabel')
                    dest=a.output/name;dest.mkdir()
                    response=env.client.call('reset',seed=case['seed'],nav_spawn=case['start'],nav_yaw=case['yaw'])
                    loc=MinimapLocalizer(a.root/'nav-assets/lotus.png');loc.static_region=recognition or graph.visible_region or graph.static;loc.static_layer=graph.layer
                    active=GoalSpec(**actors[cut]['goal']);teacher=None;previous=NOOP;capture=[];trace=[];checks=[];frames=[];suffix_start=None;handoff=None
                    score=NavigationScore([active.x,0,active.z],active.radius);whole=NavigationScore([active.x,0,active.z],active.radius)
                    for i in range(cut+1+500):
                        if time.monotonic()-start>=a.seconds:raise TimeoutError('Correction collection wall limit')
                        obs=public_from_response(response,previous)
                        goal=GoalSpec(**actors[i]['goal']) if i<cut else active
                        teacher_window=i>=cut if atomic_switch else i>cut
                        if i<=cut and not teacher_window:
                            pose,_=loc.locate(obs)
                        if i==cut and atomic_switch:
                            handoff=atomic_teacher_handoff(obs,source,cut,response)
                        if teacher_window:
                            if teacher is None:
                                if a.observed_history_return:
                                    from valorant_lab.navigation.observed_return_teacher import ObservedReturnTeacher
                                    teacher=ObservedReturnTeacher(loc,graph,active,actors[:cut+1],continuous_handoff=a.continuous_return_handoff,
                                        supported_entry=a.supported_atomic_handoff)
                                else:
                                    teacher=ContinuousTeacher(loc,graph,active,preserve_localization_region=recognition is not None)
                                suffix_start=response['info']['simulation_time']
                            action,decision=teacher.decide(obs);pose=decision['pose']
                            if pose.frame_id!=obs.frame_id or pose.capture_time!=obs.capture_time:
                                raise ValueError('Teacher localization does not belong to action-before observation')
                            phase=2;state=teacher.state
                        if i<=cut:
                            difference=replay_difference(obs,pose,source,i,actual_truth=response['info'] if i else None,source_truth=truth[i-1] if i else None)
                            checks.append(difference)
                            if not difference['passed']:raise ValueError(f'Unreproducible prefix {name} frame {i}: {difference}')
                        if i<cut:action=tuple(int(v) for v in source['actions'][i]);phase=0;state='policy-prefix'
                        elif i==cut and not atomic_switch:action=NOOP;phase=1;state='handoff'
                        eligible=phase==2 and pose.valid and state in ('following','parking','arrived')
                        if a.observed_history_return and phase==2 and pose.valid and state=='observed_return':eligible=True
                        capture.append(dict(rgb=obs.rgb.copy(),minimap=obs.minimap.copy(),actions=action,previous_actions=previous,
                            goals=direct_goal_features(pose,goal,.05) if pose.valid else np.zeros(16,np.float32),
                            capture_time=obs.capture_time,frame_id=obs.frame_id,dt=obs.dt,phase=phase,valid=pose.valid,
                            expert=False,label_eligible=eligible,public_pose=[pose.x,pose.z,pose.yaw,pose.confidence,pose.yaw_confidence],
                            goal_coordinates=[goal.x,goal.z,goal.radius],goal_revision=goal.revision))
                        if i%4==0 and len(frames)<180:frames.append((time.perf_counter(),obs.rgb.copy(),obs.minimap.copy()))
                        before=response;response=env.client.call('step',action=list(action));previous=lockstep_execution(response,before,action)
                        row=dict(frame=obs.frame_id,goal=asdict(goal),goal_revision=goal.revision,pose=asdict(pose),action=action,
                            actual_previous_action=obs.previous_action,phase=phase,execution=response['nav_execution'])
                        trace.append(row);whole.add(response['info'],previous,state)
                        if phase==2:score.add(response['info'],previous,state)
                        if teacher and teacher.state in ('arrived','failed'):break
                        if response['terminated'] or response['truncated']:break
                    before=response;response=env.client.call('step',action=list(NOOP));lockstep_execution(response,before,NOOP)
                    result=score.result(bool(teacher and teacher.state=='arrived'),teacher.reason if teacher and teacher.reason else teacher.state if teacher else 'no_teacher')
                    result.update(id=name,source_id=case['id'],source_group_id=case['group_id'],family=case['family'],cut=cut,trigger=why,
                        prefix_frames=cut,handoff_frames=0 if atomic_switch else 1,control_handoff=handoff,
                        source_model_sha256=a.model_sha,source_context_sha256=file_sha(folder/'trajectory.npz'),
                        whole_episode=whole.result(False,'contains_unexpert_policy_prefix'),teacher_recoveries=teacher.recoveries if teacher else None,
                        suffix_elapsed_seconds=(response['info']['simulation_time']-suffix_start) if suffix_start is not None else None,
                        terminal_release=response['nav_execution'],replay_verified=all(x['passed'] for x in checks),expert_admitted=False)
                    result['localization_region_sha256']=a.localization_region_sha
                    result['teacher_strategy']=frozen['teacher_strategy']
                    result['observed_return']=teacher.report() if a.observed_history_return and teacher else None
                    result['maximum_suffix_height_metres']=max((abs(v['position'][1]) for v in score.rows),default=0.)
                    arrays={k:np.asarray([c[k] for c in capture]) for k in capture[0]}
                    np.savez_compressed(dest/'raw.npz',**arrays)
                    (dest/'actor.json').write_text(json.dumps(trace));(dest/'diagnostics.json').write_text(json.dumps(score.rows));(dest/'replay-checks.json').write_text(json.dumps(checks))
                    (dest/'result.json').write_text(json.dumps(result,indent=2));rows.append(result)
                    if frames:
                        from valorant_lab.navigation.replay import save_replay
                        save_replay(dest/'replay.webp',frames,label='model prefix / actual rule correction, NOT model success')
                    (a.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),teacher_success=sum(x['strict_success'] for x in rows))))
        dataset=a.output/'dataset';dataset.mkdir();episodes=[];rejected=[]
        for e in old.episodes:
            target=dataset/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],target)
            episodes.append({**e,'file':target.name})
        for row in rows:
            dest=a.output/row['id']
            with np.load(dest/'raw.npz',allow_pickle=False) as f:data={k:f[k] for k in f.files}
            eligible=data['label_eligible']&data['valid']&(data['phase']==2)
            good=(row['replay_verified'] and row['strict_success'] and not row['false_arrival'] and row['teacher_recoveries']==0
                and row['longest_no_progress_seconds']<=3 and row['stationary_oscillation_seconds']==0 and data['valid'].all() and eligible.sum()>=10)
            if a.stall_recovery_only:good=good and row['maximum_suffix_height_metres']<=.4
            if a.observed_history_return:good=good and row['observed_return']['completed'] and row['observed_return']['seconds']<=3.000001
            row['teacher_quality_passed']=bool(good)
            (dest/'result.json').write_text(json.dumps(row,indent=2))
            if not good:
                rejected.append({'id':row['id'],'reason':row['reason'],'strict_success':row['strict_success'],
                    'ground_scope_passed':not a.stall_recovery_only or row['maximum_suffix_height_metres']<=.4})
                continue
            if a.qualification_only:
                row['qualification_only']=True
                (dest/'result.json').write_text(json.dumps(row,indent=2))
                continue
            row['expert_admitted']=True
            (dest/'result.json').write_text(json.dumps(row,indent=2))
            data['expert']=eligible;target=dataset/(row['id']+'.npz');np.savez_compressed(target,**data)
            episodes.append(dict(id=row['id'],split='train',group_id=row['source_group_id'],family=row['family'],approved=True,
                source='verified_rule_A',quality=row,file=target.name,sha256=file_sha(target),frames=len(data['actions']),
                expert_frames=int(eligible.sum()),source_model_sha256=a.model_sha,source_context_sha256=row['source_context_sha256'],
                raw_sha256=file_sha(dest/'raw.npz'),automatic_prefix_frames=row['prefix_frames']))
            episodes[-1]['localization_region_sha256']=a.localization_region_sha
        manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
        manifest.update(episodes=episodes,rejected=rejected,parent_manifest_sha256=file_sha(a.old_manifest),correction_identity=frozen)
        path=dataset/'manifest.json';path.write_text(json.dumps(manifest,indent=2));checked=NavigationDataset(path)
        for i in range(len(checked.episodes)):checked.episode(i)
        result=dict(status='complete',completed=len(rows),accepted=len(episodes)-len(old.episodes),rejected=rejected,
            qualified=sum(bool(r.get('teacher_quality_passed')) for r in rows),qualification_only=a.qualification_only,
            total_expert_frames=sum(e['expert_frames'] for e in episodes),manifest_sha256=file_sha(path),elapsed_seconds=time.monotonic()-start,
            model_independent_success=None,teacher_suffix_results=rows,learning_updates=0)
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='teacher_suffix_results'}));return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        (a.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(e),completed=len(rows),elapsed_seconds=time.monotonic()-start)))
        return 1


if __name__=='__main__':raise SystemExit(main())
