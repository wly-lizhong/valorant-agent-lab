"""Actual-engine direct-goal collection/evaluation. Truth stays in scoring."""
from dataclasses import asdict
from pathlib import Path
import json,time
import numpy as np
from .observation import NOOP,public_from_response,lockstep_execution
from .task import GoalSpec,NavigationTask,direct_goal_features,FEATURE_VERSION
from .localization import MinimapLocalizer
from .scoring import NavigationScore
from .direct_metrics import DIRECT_SELECTION_VERSION


def run_episode(env,root,graph,case,output,deadline,*,model=None,device='cuda',collect=False,history_context=None,observation_probe=None,angular_context=None,localization_region=None,record_train_context=False):
    from .direct_correction import validate_region_capture
    validate_region_capture(has_region=localization_region is not None,has_model=model is not None,
        collect=collect,record_context=record_train_context,split=case['split'])
    if angular_context is not None:
        if model is not None or case['split']!='train' or case.get('events') or history_context is not None or observation_probe is not None:
            raise ValueError('Angular intervention is isolated to train teacher collection')
        angular_context.validate_case(case)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    diagnostic=bool(getattr(model,'diagnostic_only',False))
    diagnostic_label=getattr(model,'controller_label','diagnostic-only')
    if history_context is not None and (case['split']!='train' or case.get('events')):
        raise ValueError('History probes require train tasks without scripted events')
    prefix_checks=[]
    def goal(point,revision):
        return GoalSpec(float(point[0]),float(point[1]),graph.layer,graph.data['map_art_sha256'],revision).validate_supported(
            map_version=graph.data['map_art_sha256'],layer=graph.layer,static_region=graph.static)
    current=goal(case['goal'],1)
    # Initialization is owned by this harness, never supplied to the actor.
    response=env.client.call('reset',seed=case['seed'],nav_spawn=case['start'],nav_yaw=case['yaw'])
    task=NavigationTask(response['nav']['episode_id'],current)
    loc=MinimapLocalizer(Path(root)/'nav-assets/lotus.png')
    loc.static_region=localization_region if localization_region is not None else (graph.visible_region or graph.static);loc.static_layer=graph.layer
    if model is None:
        from .continuous_teacher import ContinuousTeacher
        actor=ContinuousTeacher(loc,graph,current)
    else:
        from .direct_actor import DirectGoalActor
        actor=DirectGoalActor(loc,task,model,device)
    previous=NOOP;rows=[];captured=[];frames=[];controls=[];segments=[];goal_start=0.;diagnostics=[]
    score=NavigationScore([current.x,0,current.z],current.radius)
    # Goal-local scoring is reset on replacement. Keep a separate full-episode
    # movement clock and immutable trace so a new goal cannot hide prior stalls.
    whole_score=NavigationScore([current.x,0,current.z],current.radius)
    events={e['step']:e for e in case.get('events',[])};pending=None
    start=time.monotonic();timings=[];release=None;steps=0
    def transition(event):
        nonlocal current,score,goal_start
        operation=event['kind'];old_version=task.goal.revision
        if operation=='goal':
            segments.append(dict(goal_revision=task.goal.revision,result=score.result(False,'goal_replaced')))
            current=goal(event['goal'],task.goal.revision+1);task.replace_goal(current)
            if model is None:actor.change_goal(current)
            score=NavigationScore([current.x,0,current.z],current.radius)
            goal_start=response['info']['simulation_time']
        elif operation in ('pause','takeover'):
            task.suspend('pause' if operation=='pause' else 'manual-test')
            if model is None:actor.pause()
        elif operation=='resume':
            task.resume()
            if model is None:actor.resume()
        elif operation=='cancel':
            task.cancel()
            if model is None:actor.cancel()
        else:raise ValueError('Unsupported control event')
        controls.append(dict(event=event,old_goal_revision=old_version,goal_revision=task.goal.revision,
            episode=response['nav']['episode_id'],generation=task.generation,release=release,
            frame=response['nav']['frame_id'],tick=response['nav_execution']['to_tick']))
    for step in range(int(case.get('max_sim_seconds',25)*20)):
        if time.monotonic()>=deadline:raise TimeoutError('Direct rollout wall budget')
        at=time.perf_counter();obs=public_from_response(response,previous)
        event=events.get(step)
        if event:
            # Invalidate queued ownership before a real neutral window. Apply
            # the next goal only to the new post-release observation.
            task.generation+=1;pending=event
        if model is None:
            suggested,decision=actor.decide(obs)
            pose=decision.get('pose')
            if pose is None:pose,_=loc.locate(obs)
        else:
            suggested,decision=actor.decide(obs)
            from .localization import PoseEstimate
            pose=PoseEstimate(**decision['pose'])
        forced=None
        if history_context is not None:
            checked=history_context.check(obs,pose,step,response['info'])
            if checked is not None:prefix_checks.append(checked)
            forced=history_context.forced_action(step)
        if angular_context is not None:
            forced=angular_context.choose(step,suggested,pose,current,actor.state)
        if not pose.valid:
            action=NOOP;phase=0
        elif forced is not None:
            action=forced;phase=0
        elif event or task.state=='suspended':
            action=NOOP;phase=1 if event else 0
            if not event and task.owner=='manual-test':
                # Explicit test intervention, not a policy or expert label.
                active=[e for e in case.get('events',[]) if e['step']<step and e['kind']=='takeover']
                if active:action=tuple(active[-1].get('action',NOOP))
        else:action=suggested;phase=2
        command=task.issue(action,obs) if task.state in ('running','suspended') else None
        if command is not None and not task.accepts(command,obs):raise ValueError('Old goal/owner action rejected')
        features=direct_goal_features(pose,current,obs.dt) if pose.valid else np.zeros(16,np.float32)
        row=dict(frame=obs.frame_id,goal=asdict(current),goal_revision=current.revision,pose=asdict(pose),
                 actual_previous_action=previous,action=action,owner=task.owner,generation=task.generation,phase=phase,
                 controller=diagnostic_label if diagnostic else ('continuous-rule-teacher' if model is None else 'independent-direct-model'))
        if history_context is not None:
            row['controller']='controlled-history-teacher' if model is None else 'controlled-history-model-diagnostic'
            row['history_controlled']=forced is not None
        if angular_context is not None:row['angular_controlled']=forced is not None
        if collect:
            captured.append(dict(rgb=obs.rgb.copy(),minimap=obs.minimap.copy(),goals=features,
                previous_actions=previous,actions=action,capture_time=obs.capture_time,frame_id=obs.frame_id,dt=obs.dt,
                # Autonomous frames may be saved for a real failure prefix, but
                # are never relabelled expert simply because the run succeeds.
                phase=0 if model is not None and phase==2 else phase,
                expert=bool(model is None and phase==2 and pose.valid and actor.state in ('following','parking','arrived')),
                valid=bool(pose.valid),public_pose=[pose.x,pose.z,pose.yaw,pose.confidence,pose.yaw_confidence],
                goal_coordinates=[current.x,current.z,current.radius],goal_revision=current.revision))
        if step%4==0 and len(frames)<180:frames.append((time.perf_counter(),obs.rgb.copy(),obs.minimap.copy()))
        before=response;response=env.client.call('step',action=list(action))
        previous=lockstep_execution(response,before,action)
        if observation_probe is not None:
            # Read-only shadow inference on the real action-before-observation
            # tuple. Its output NEVER becomes an engine command. No truth from
            # response/diagnostics is provided and no expert dataset is written.
            observation_probe.observe(obs,features,previous,valid=bool(pose.valid),
                label_valid=bool(model is None and phase==2 and pose.valid and
                                 actor.state in ('following','parking','arrived')))
        execution=response['nav_execution'];row['execution']=execution
        state=actor.state if model is None else task.state
        score.add(response['info'],previous,state)
        whole_score.add(response['info'],previous,state)
        diagnostics.append({**score.rows[-1],'goal_revision':current.revision,
            'observation_frame_id':obs.frame_id,'execution_from_tick':execution['from_tick'],
            'execution_to_tick':execution['to_tick']})
        rows.append(row);steps=step+1
        timings.append((time.perf_counter()-at)*1000)
        if event:
            release=execution;transition(pending);pending=None
        arrived=(actor.state=='arrived') if model is None else task.state=='arrived'
        failed=(actor.state=='failed') if model is None else task.state=='failed'
        if task.state=='cancelled' or failed:break
        if arrived and not any(s>step for s in events):break
        if response['terminated'] or response['truncated']:break
    # A factual final release, not an invented terminal previous action.
    before=response;response=env.client.call('step',action=list(NOOP))
    terminal=lockstep_execution(response,before,NOOP)
    release=response['nav_execution']
    claimed=(actor.state=='arrived') if model is None else task.state=='arrived'
    result=score.result(claimed,actor.reason or ('arrived' if claimed else 'budget_or_control_end'))
    whole=whole_score.result(False,'whole_episode_movement_only')
    result['trace_schema']='direct-goal-trace-v2'
    result['selection_version']=DIRECT_SELECTION_VERSION
    result['whole_episode']={key:whole[key] for key in ('first_move_seconds','longest_no_progress_seconds',
        'longest_no_displacement_seconds','path_metres','turn_reversals','total_absolute_turn_degrees',
        'movement_releases','stationary_oscillation_seconds','elapsed_sim_seconds')}
    result['max_segment_no_progress_seconds']=max([result['longest_no_progress_seconds'],
        *[s['result']['longest_no_progress_seconds'] for s in segments]])
    result.update(id=case['id'],split=case['split'],family=case['family'],controller=diagnostic_label if diagnostic else ('A-continuous-teacher' if model is None else 'N1-independent'),
        steps=steps,goal_revision=current.revision,segments=segments,controls=controls,terminal_release=release,
        independent_observation_hz=steps/max(time.monotonic()-start,1e-8),wall_seconds=time.monotonic()-start,
        cycle_ms=np.percentile(timings,[50,95,99]).tolist() if timings else [],clock='lockstep-unpaced',realtime_passed=False,
        recovery_interventions=actor.recoveries if model is None else actor.recovery_steps,
        learning_updates=0,train_eligible=False,elapsed_goal_sim_seconds=response['info']['simulation_time']-goal_start,
        first_move_goal_seconds=None if score.first_move is None else score.first_move-goal_start)
    if diagnostic:result.update(diagnostic_only=True,not_full_visual_candidate=True)
    if history_context is not None:
        result.update(history_context=history_context.receipt(),replay_verified=all(x['passed'] for x in prefix_checks),
            controller='controlled-history-teacher' if model is None else 'controlled-history-model-diagnostic',
            diagnostic_only=True,model_independent_success=None)
        (output/'prefix-checks.json').write_text(json.dumps(prefix_checks),encoding='utf-8')
    if angular_context is not None:
        result.update(angular_context=angular_context.receipt(),controller='angular-context-teacher',
            diagnostic_only=True,model_independent_success=None)
    (output/'actor.json').write_text(json.dumps(rows),encoding='utf-8')
    (output/'diagnostics.json').write_text(json.dumps(diagnostics),encoding='utf-8')
    (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    if collect and captured:
        arrays={k:np.asarray([c[k] for c in captured]) for k in captured[0]}
        np.savez_compressed(output/'trajectory.npz',**arrays)
    if frames:
        from .replay import save_replay
        save_replay(output/'replay.webp',frames,label=(diagnostic_label+' / lockstep') if diagnostic else ('A teacher' if model is None else 'N1 independent / lockstep'))
    return result
