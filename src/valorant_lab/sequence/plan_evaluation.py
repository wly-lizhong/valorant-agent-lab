"""Paired, bounded gameplay comparison for source-plan-v2; never a learning loop."""
from __future__ import annotations
from collections import deque
import json
import math
from pathlib import Path
import re
import time
import traceback

import numpy as np

from ..dataset import sha256, split_seed, validate_seed_split, write_json
from ..scenario import digest, load_scenario
from ..plan_metrics import execution_audit, percentiles
from .source_plan import SCHEMA, LABEL_VERSION
from .source_runtime import boundary
from .plan_observation import LEGACY_PROJECTION,checkpoint_projection,validate_projection

PLAN_SCHEMA = 'source-plan-comparison-v2'
SCENES = ('lotus_route', 'lotus_shooting', 'lotus_close_engagement',
          'lotus_capture_left', 'lotus_capture_right', 'lotus_reload')
EXECUTION_MODULES = ('src/valorant_lab/sequence/plan_model.py',
    'src/valorant_lab/sequence/plan_observation.py',
    'src/valorant_lab/sequence/source_plan.py', 'src/valorant_lab/sequence/source_runtime.py',
    'src/valorant_lab/sequence/full_source.py', 'src/valorant_lab/plan_rpc.py',
    'src/valorant_lab/protocol.py')


def engineering_identity(root, *, runtime=None):
    """Bind a prospective gate to actual runtime and policy execution code.

    Call before and after the real probe; never add this to an old receipt and
    infer that the changed runtime already passed.
    """
    if runtime is None:
        from ..correction_finetune import _engine_runtime_identity
        runtime = _engine_runtime_identity(root)
    root=Path(root)
    return dict(schema='source-plan-engineering-identity-v2',runtime_sha256=digest(runtime),
                policy_execution_source={name:sha256(root/name) for name in EXECUTION_MODULES})


def require_engineering_gate(gate, source_artifacts, identity, *, allow_offline_only=False,
                             observation_projection=LEGACY_PROJECTION):
    """A timing waiver never waives execution integrity or frozen identities."""
    if (gate.get('schema')!='source-plan-engineering-v2'
            or gate.get('source_model')!=source_artifacts):
        raise ValueError('Source-plan engineering gate with matching source identity required')
    if gate.get('verification_identity')!=identity:
        raise ValueError('Engineering gate lacks matching actual runtime/decoder identity; revalidation required')
    if (validate_projection(gate.get('observation_projection',LEGACY_PROJECTION))
            !=validate_projection(observation_projection)):
        raise ValueError('Engineering gate observation projection mismatch; revalidation required')
    passed=gate.get('status')=='passed_engineering'
    if not passed and not (allow_offline_only
            and gate.get('status')=='engineering_gate_failed'
            and gate.get('execution_integrity_passed') is True
            and gate.get('normal_availability_passed') is False):
        raise ValueError('Passed source-plan engineering gate required, or explicit offline-only admission for a timing-only failure')
    return dict(scope='lockstep_with_realtime_gate' if passed else 'offline_lockstep_only',
                realtime_gate_passed=passed,gate_status=gate['status'],
                offline_only_requested=bool(allow_offline_only))


def comparison_execution_validity(audit, *, final_tick, terminal):
    """Only a genuinely terminal future suffix can be absent from execution."""
    faults=[]; cancelled=[]
    for row in audit['commands']:
        expected=row['expected_ticks']
        should_exist=[tick for tick in expected if tick<final_tick] if terminal else expected
        cancelled_suffix=bool(terminal and len(should_exist)<len(expected))
        reasons=[]
        if row['mismatch_slots']:reasons.append('mismatched_slots')
        if row['expired_ticks']:reasons.append('expired_slots')
        if row['rejected_but_executed']:reasons.append('rejected_but_executed')
        if not row['accepted']:reasons.append('rejected_plan')
        if row['observed_ticks']!=should_exist:reasons.append('execution_coverage')
        if not cancelled_suffix and not row['full_execution']:reasons.append('nonterminal_incomplete_plan')
        if reasons:
            faults.append(dict(epoch=row['epoch'],decision=row['decision'],reasons=reasons,
                               required_ticks=should_exist,observed_ticks=row['observed_ticks']))
        elif cancelled_suffix:
            cancelled.append(dict(epoch=row['epoch'],decision=row['decision'],
                                  cancelled_ticks=[tick for tick in expected if tick>=final_tick]))
    return dict(valid=not faults,faults=faults,terminal_cancellations=cancelled)


def default_plan():
    return dict(schema=PLAN_SCHEMA, split='dev', max_simulation_seconds=30, max_seconds=1200,
                cases=[dict(scene=scene, seed_index=seed) for seed in (27081, 27082) for scene in SCENES])


def validate_plan(plan):
    if (set(plan) != {'schema', 'split', 'max_simulation_seconds', 'max_seconds', 'cases'}
            or plan['schema'] != PLAN_SCHEMA or plan['split'] != 'dev'):
        raise ValueError('Explicit dev-only comparison required; final test stays sealed')
    for key, maximum in (('max_simulation_seconds', 30), ('max_seconds', 1200)):
        if type(plan[key]) is not int or not 1 <= plan[key] <= maximum:
            raise ValueError(f'Invalid bounded {key}')
    if not isinstance(plan['cases'], list) or not 1 <= len(plan['cases']) <= 12:
        raise ValueError('At most 12 paired cases / 24 total episodes')
    seen = set()
    for case in plan['cases']:
        if set(case) != {'scene', 'seed_index'} or case['scene'] not in SCENES:
            raise ValueError('Only existing fixed course configs are accepted')
        seed = split_seed('dev', case['seed_index'])
        key = (case['scene'], seed)
        if key in seen:
            raise ValueError('Duplicate comparison case')
        seen.add(key)
    return plan


def validate_candidate_provenance(payload, frozen):
    """Read-only admission; a file named latest is not automatically eligible."""
    from .plan_training import RUN_SCHEMA, DATASET_SCHEMA, PlanTrainConfig
    body={k:v for k,v in frozen.items() if k!='identity_sha256'}
    if (payload.get('schema')!='source-plan-checkpoint-v2' or payload.get('protocol')!=SCHEMA
            or payload.get('label_version')!=LABEL_VERSION or frozen.get('schema')!=RUN_SCHEMA
            or frozen.get('protocol')!=SCHEMA or frozen.get('label_version')!=LABEL_VERSION
            or frozen.get('identity_sha256')!=digest(body) or payload.get('frozen_identity')!=frozen['identity_sha256']
            or payload.get('source_artifacts')!=frozen.get('source_artifacts')
            or not frozen.get('source_artifacts')
            or type(payload.get('updates')) is not int or payload['updates']<1):
        raise ValueError('Candidate lacks verified bounded adaptation provenance')
    config=PlanTrainConfig(**frozen['config']);config.validate()
    if (checkpoint_projection(payload)!=config.observation_projection
            or frozen.get('observation_projection',LEGACY_PROJECTION)!=config.observation_projection):
        raise ValueError('Frozen observation projection mismatch')
    if payload.get('config')!=frozen['config'] or payload['updates']>config.max_updates:
        raise ValueError('Checkpoint update/config identity mismatch')
    data=frozen['data'];data_body={k:v for k,v in data.items() if k!='sha256'}
    if data.get('schema')!=DATASET_SCHEMA or data.get('sha256')!=digest(data_body):
        raise ValueError('Frozen data identity mismatch')
    if set(data.get('clips',{}))!={'train','validation'} or not data['clips']['train']:
        raise ValueError('Candidate requires formal train data; dev/test are not admitted')
    seen=set()
    for split,clips in data['clips'].items():
        for clip in clips:
            validate_seed_split(split,clip['engine_seed'])
            if (clip.get('split')!=split or not re.fullmatch('plan-[0-9a-f]{16}',str(clip.get('clip_id')))
                    or clip['clip_id'] in seen or type(clip.get('expert_windows')) is not int
                    or clip['expert_windows']<1):
                raise ValueError('Missing/duplicate formal expert clip identity')
            seen.add(clip['clip_id'])
            for key in ('capture_sha256','request_sha256','scenario_hash'):
                if not re.fullmatch('[0-9a-f]{64}',str(clip.get(key))):
                    raise ValueError('Formal data provenance hash missing')
    return frozen['identity_sha256']


def metrics(initial, transitions, *, terminal, scene):
    """Diagnostics may see state; actor input remains raw RGB and its own memory."""
    final = transitions[-1]['after'] if transitions else initial
    info = final['info']; first_shot = None; first_shot_interval = None
    no_visible = stationary = no_action_ticks = move_ticks = tick_count = blocked = 0
    after_kill_distance = 0.; kill_position = None; kill_time = moved_time = None
    longest_idle = current_idle = 0; tail = deque(); angles = []
    for row in transitions:
        old, new = row['before'], row['after']; a, b = old['info'], new['info']; events = new['events']
        expected = list(range(old['tick'], new['tick']))
        if [e['tick'] for e in events] != expected:
            raise ValueError('Actual physics-event coverage missing, duplicated or out of order')
        shots = b['shots']-a['shots']
        if shots < 0 or b['hits'] < a['hits'] or b['kills'] < a['kills']:
            raise ValueError('Gameplay counters regressed inside one episode')
        if shots and first_shot is None:
            first_shot = new['tick']/60
            first_shot_interval = [old['tick']/60, new['tick']/60]
        targets = old['view'].get('targets', [])
        visible = any(t.get('exists') and not t.get('dead') and t.get('head_line_of_sight')
                      and t.get('head_in_viewport') for t in targets)
        if not visible:
            no_visible += shots
        distance = math.dist(a['position'], b['position'])
        stationary += int(distance < .001)
        if b['kills'] > a['kills']:
            kill_position = b['position']; kill_time = new['tick']/60; moved_time = None
            after_kill_distance = 0.
        elif kill_position is not None:
            after_kill_distance += distance
            if moved_time is None and math.dist(kill_position, b['position']) >= .1:
                moved_time = new['tick']/60
        moving = 0
        for event in events:
            move = any(event['keys'][:4]); moving += int(move); move_ticks += int(move)
            idle = not any(event['keys']) and abs(event['requested_yaw']) < 1e-10 and abs(event['requested_pitch']) < 1e-10
            no_action_ticks += int(idle); tick_count += 1
            current_idle = current_idle+1 if idle else 0; longest_idle = max(longest_idle, current_idle)
        tail.append((old['tick'], new['tick'], a['position'], b['position'], moving))
        while tail and tail[0][0] < new['tick']-120:
            tail.popleft()
        if tail and tail[0][0] == new['tick']-120 and sum(t[4] for t in tail) > .7*120:
            origin = tail[0][2]
            blocked += int(max(math.dist(origin, t[3]) for t in tail) < .5)
        pitch = b.get('view_pitch', b.get('pitch'))
        if isinstance(pitch, (int, float)) and math.isfinite(pitch):
            angles.append(abs(float(pitch)))
    for key in ('shots', 'hits', 'kills'):
        if type(info.get(key)) is not int or info[key] < initial['info'][key]:
            raise ValueError('Missing/invalid actual gameplay counter')
    success = bool(terminal and info.get('is_success') is True)
    # All allowed six courses use the engine's unchanged strict goal-and-target
    # criterion. Recovery is deliberately not in this batch's scene allowlist.
    return dict(strict_success=success, scene=scene, shots=info['shots']-initial['info']['shots'],
                hits=info['hits']-initial['info']['hits'], kills=info['kills']-initial['info']['kills'],
                first_shot_seconds_upper_bound=first_shot, first_shot_window_seconds=first_shot_interval,
                never_shot=first_shot is None,
                no_target_shots=(info['shots']-initial['info']['shots']) if info.get('enemies_spawned') == 0 else None,
                no_visible_head_target_shots=no_visible, stationary_observations=stationary,
                zero_action_ticks=no_action_ticks, total_ticks=tick_count, movement_ticks=move_ticks,
                longest_zero_action_seconds=longest_idle/60, blocked_windows=blocked,
                blocked_definition='2 simulated seconds, movement on >70% integrated ticks, sampled displacement <0.5m; overlapping windows',
                post_last_kill_distance=after_kill_distance,
                post_last_kill_move_seconds=moved_time-kill_time if moved_time is not None else None,
                post_kill_definition='First sampled displacement >=0.1m after last kill; not proof of deliberate navigation',
                final_pitch=info.get('view_pitch', info.get('pitch')), max_abs_pitch=max(angles, default=None),
                look_limit_observations=sum(v>70 for v in angles),
                no_visible_definition='Head line-of-sight and viewport at the start of each integrated window; diagnostic, not perfect visibility truth')


def run_episode(env, actor, case, output, *, max_ticks, deadline, save_frame=None):
    """Lockstep advances one window while queuing only the following window.

    The last forecast is flushed without inventing another prediction or going
    beyond max_ticks. No teacher action/state is supplied to the actor.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    frame = env.reset(case['engine_seed']); actor.reset(0, policy_frame(frame), case['engine_seed'])
    initial = frame; transitions = []; commands = []; events = []; inference = []
    began = time.monotonic(); terminal = False; stop_reason = 'simulation_budget'
    last_end = frame['tick']
    if save_frame:
        save_frame(frame, output/'start.png')
    with (output/'trace.jsonl').open('w', encoding='utf-8') as stream:
        while frame['tick'] < max_ticks and not terminal:
            if time.monotonic() >= deadline:
                stop_reason = 'wall_budget'; break
            old = frame
            # Do not create a command extending beyond the frozen episode cap.
            if boundary(frame['observation']+2) <= max_ticks:
                at = time.perf_counter(); command = actor.act([0], [policy_frame(frame)])[0]
                inference.append((time.perf_counter()-at)*1000)
                if (command['schema'] != SCHEMA or command['episode'] != frame['episode']
                        or command['epoch'] != frame['epoch'] or command['observation'] != frame['observation']
                        or command['start'] != boundary(frame['observation']+1)
                        or command['end'] != boundary(frame['observation']+2)):
                    raise ValueError('Model violated the causal next-window contract')
                reply = env.call('source_plan_step', action=command)
                if reply['receipt']['disposition'] != 'accepted':
                    raise ValueError('Lockstep forecast rejected: '+reply['receipt']['disposition'])
                commands.append(dict(command=command, receipt=reply['receipt'], sample_wall=old['sample_wall'], phase='healthy'))
                last_end = command['end']; frame = reply['frame']
                record = dict(command=command, receipt=reply['receipt'], flush=False)
            else:
                # A pending plan may remain after the last returned observation.
                end = min(last_end, max_ticks)
                if end <= frame['tick']:
                    break
                frame = env.call('source_advance', ticks=end-frame['tick'])['frame']
                record = dict(command=None, receipt=None, flush=True)
            if not old['tick'] < frame['tick'] <= max_ticks or frame['episode'] != initial['episode']:
                raise ValueError('Noncausal, overlapping or over-budget game advance')
            terminal = bool(frame['terminated'] or frame['truncated'])
            # Keep small diagnostic traces; do not retain 480 full RGB frames.
            transitions.append(dict(before=_diagnostic_frame(old), after=_diagnostic_frame(frame)))
            events.extend(frame['events'])
            record.update(observation=old['observation'], from_tick=old['tick'], to_tick=frame['tick'],
                          info=frame['info'], view=frame['view'], events=frame['events'])
            stream.write(json.dumps(record)+'\n'); stream.flush()
            if save_frame and len(transitions)%64 == 0:
                save_frame(frame, output/f'frame-{frame["tick"]:06d}.png')
            if terminal:
                stop_reason = 'engine_terminal'
    if save_frame:
        save_frame(frame, output/'final.png')
    score = metrics(initial, transitions, terminal=terminal, scene=case['scene'])
    audit = execution_audit(commands, events)
    execution_validity=comparison_execution_validity(audit,final_tick=frame['tick'],terminal=terminal)
    score['raw_engine_success']=score['strict_success']
    score['valid_for_comparison']=execution_validity['valid']
    score['strict_success']=score['strict_success'] and execution_validity['valid']
    # Latency against a target wall clock is meaningless in lockstep. Keep all
    # failure/execution counts but omit those latency numbers from this report.
    count_keys = ('submissions','accepted','skipped_observations','late','accepted_unexecuted',
                  'accepted_partial','rejected_but_executed','expired_slots','mismatched_slots','full_execution','miss_rate')
    score.update(case_key=case['case_key'], engine_seed=case['engine_seed'], final=frame['info'],
                 terminated=terminal, completed_diagnostic=terminal or frame['tick']==max_ticks,
                 stop_reason=stop_reason, simulation_seconds=frame['tick']/60,
                 wall_seconds=time.monotonic()-began, inference_ms=percentiles(inference),
                 execution={k:audit['groups']['all'][k] for k in count_keys},
                 execution_validity=execution_validity,
                 pending_cancelled_at_terminal=sum(c['command']['end']>frame['tick'] for c in commands) if terminal else 0,
                 clock='lockstep', realtime_timing_pass=False, hidden_info_in_policy=False,
                 artifact_directory=output.name)
    write_json(output/'execution-audit.json', dict(commands=[{k:v for k,v in c.items() if not k.endswith('_ms')}
                                                           for c in audit['commands']], lockstep=True))
    write_json(output/'result.json', score)
    return score


def policy_frame(frame):
    """Only public visual input plus transport/generation metadata reaches actor."""
    keys=('protocol','episode','epoch','observation','tick','height','width','rgb_transport','_rgb_bytes','rgb')
    result={key:frame[key] for key in keys if key in frame}
    result['view']={'horizontal_fov':frame['view']['horizontal_fov']}
    return result


def _diagnostic_frame(frame):
    return {key:frame[key] for key in ('tick','info','view','events')}


def _save_frame(frame, destination):
    from PIL import Image
    shape = (frame['height'], frame['width'], 3)
    data = frame['_rgb_bytes']
    if len(data) != math.prod(shape):
        raise ValueError('Frame byte size mismatch')
    Image.fromarray(np.frombuffer(data, np.uint8).reshape(shape)).resize((480,270)).save(destination)


def aggregate(episodes, planned_cases):
    result = {}
    for model in ('baseline', 'candidate'):
        rows = [r for r in episodes if r['model']==model]
        valid_rows=[r for r in rows if r['valid_for_comparison']]
        result[model] = dict(episodes=len(rows), strict_successes=sum(r['strict_success'] for r in rows),
                             success_rate=(sum(r['strict_success'] for r in rows)/len(rows)
                                           if rows and len(valid_rows)==len(rows) else None),
                             complete=len(rows)==planned_cases and all(r['completed_diagnostic'] and r['valid_for_comparison'] for r in rows),
                             invalid_episodes=sum(not r['valid_for_comparison'] for r in rows),
                             **{key:sum(r[key] or 0 for r in rows) for key in
                                ('shots','hits','kills','no_target_shots','no_visible_head_target_shots',
                                 'zero_action_ticks','blocked_windows')},
                             never_shot_episodes=sum(r['never_shot'] for r in rows),
                             moved_after_last_kill=sum(r['post_last_kill_move_seconds'] is not None for r in rows),
                             per_scene={name:dict(episodes=sum(r['scene']==name for r in rows),
                                                 successes=sum(r['scene']==name and r['strict_success'] for r in rows))
                                        for name in SCENES})
    pairs = []
    for key in sorted({r['case_key'] for r in episodes}):
        pair = {r['model']:r for r in episodes if r['case_key']==key}
        if set(pair)=={'baseline','candidate'}:
            valid=all(r['valid_for_comparison'] for r in pair.values())
            pairs.append(dict(case_key=key,valid_for_comparison=valid,baseline_success=pair['baseline']['strict_success'],
                              candidate_success=pair['candidate']['strict_success'],
                              regression=(pair['baseline']['strict_success'] and not pair['candidate']['strict_success']) if valid else None))
    return dict(models=result,paired_cases=len(pairs),pairs=pairs,regressions=sum(p['regression'] is True for p in pairs),
                complete=len(pairs)==planned_cases and all(r['complete'] for r in result.values()),
                automatic_promotion=False)


def compare(*, root, reference, candidate, candidate_sha256, gate, output, plan=None, device='cuda',
            allow_offline_only=False, baseline_checkpoint=None, baseline_checkpoint_sha256=None):
    """Exactly one baseline and one explicitly identified candidate, no updates."""
    import torch
    from ..correction_finetune import _engine_runtime_identity
    from ..plan_rpc import PlanEnv
    from .plan_model import load_plan, PlanBatch
    from .plan_initialization import checkpoint_request, load_verified_plan

    baseline_path=checkpoint_request(baseline_checkpoint,baseline_checkpoint_sha256)
    plan=validate_plan(default_plan() if plan is None else plan)
    root=Path(root).resolve(); candidate=Path(candidate).resolve(); output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous comparison')
    if not re.fullmatch('[0-9a-f]{64}',candidate_sha256) or sha256(candidate)!=candidate_sha256:
        raise ValueError('Candidate must match the explicit frozen SHA-256')
    output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();deadline=began+plan['max_seconds'];episodes=[]
    report=dict(schema=PLAN_SCHEMA,status='running',learning_updates=0,expected_episodes=2*len(plan['cases']),
                episodes=episodes,clock='lockstep',realtime_certification=False,hidden_info_in_policy=False)
    try:
        # Verify candidate generation and full source identity before any engine.
        candidate_model,receipt=load_plan(reference,candidate,device=device)
        payload=torch.load(candidate,map_location='cpu',weights_only=True)
        frozen_path=candidate.parent/'frozen.json';frozen=json.loads(frozen_path.read_text())
        validate_candidate_provenance(payload,frozen)
        if sha256(candidate)!=candidate_sha256:raise ValueError('Candidate changed during loading')
        del payload
        gate_value=json.loads(Path(gate).read_text())
        runtime=_engine_runtime_identity(root)
        verification_identity=engineering_identity(root,runtime=runtime)
        report['engineering_admission']=require_engineering_gate(
            gate_value,receipt['artifacts'],verification_identity,allow_offline_only=allow_offline_only,
            observation_projection=candidate_model.observation_projection)
        if baseline_path is None:
            baseline,base_receipt=load_plan(reference,device=device)
            baseline_identity=dict(kind='full_source_zero_auxiliary')
        else:
            baseline,base_receipt,baseline_identity=load_verified_plan(reference,baseline_path,
                baseline_checkpoint_sha256,device=device,
                observation_projection=candidate_model.observation_projection)
        if base_receipt['artifacts']!=receipt['artifacts']:raise ValueError('Comparison initialization differs')
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        cases=[]
        for item in plan['cases']:
            original=root/'configs'/(item['scene']+'.json');cfg=load_scenario(original)
            cfg.update(width=640,height=360,render_width=640,render_height=360)
            seed=split_seed('dev',item['seed_index']);key=f"{item['scene']}-{seed}"
            path=output/(key+'.json');write_json(path,cfg)
            cases.append(dict(scene=item['scene'],case_key=key,engine_seed=seed,path=path,
                              scenario_sha256=sha256(path),original_config_sha256=sha256(original)))
        report.update(plan=plan,source_artifacts=receipt['artifacts'],candidate_sha256=candidate_sha256,
                      candidate_frozen_sha256=sha256(frozen_path),candidate_training_identity=frozen['identity_sha256'],
                      runtime_identity=runtime,verification_identity=verification_identity,gate_sha256=sha256(Path(gate)),
                      cases=[{k:str(v) if isinstance(v,Path) else v for k,v in c.items()} for c in cases],
                      baseline=('full source with zero auxiliary heads' if baseline_path is None
                                else 'explicit verified parent checkpoint'),
                      baseline_identity=baseline_identity,precision='FP32',parallelism=1,
                      observation_projections=dict(baseline=baseline.observation_projection,
                                                   candidate=candidate_model.observation_projection),
                      data_boundary='dev only; neither side updates weights or labels')
        report['evaluation_source']={name:sha256(root/name) for name in (
            'src/valorant_lab/sequence/plan_evaluation.py','src/valorant_lab/sequence/plan_model.py',
            'src/valorant_lab/sequence/source_plan.py','src/valorant_lab/plan_rpc.py',
            'src/valorant_lab/plan_metrics.py','scripts/evaluate_source_plan.py')}
        write_json(output/'frozen.json',{k:v for k,v in report.items() if k not in ('status','episodes')})
        for name,model in (('baseline',baseline),('candidate',candidate_model)):
            if _engine_runtime_identity(root)!=runtime:raise ValueError('Runtime changed between model conditions')
            if engineering_identity(root,runtime=runtime)!=verification_identity:
                raise ValueError('Policy execution code changed between model conditions')
            if sha256(candidate)!=candidate_sha256:raise ValueError('Candidate file changed')
            if baseline_path is not None and (sha256(baseline_path)!=baseline_checkpoint_sha256
                    or sha256(baseline_path.parent/'frozen.json')!=baseline_identity['frozen_sha256']):
                raise ValueError('Baseline changed during comparison')
            for case in cases:
                if time.monotonic()>=deadline:raise TimeoutError('Comparison wall budget exhausted')
                if sha256(case['path'])!=case['scenario_sha256']:raise ValueError('Frozen scenario changed')
                actor=PlanBatch(model,device=device)
                with PlanEnv(case['path'],root=root,realtime=False) as env:
                    result=run_episode(env,actor,case,output/(name+'-'+case['case_key']),
                                       max_ticks=60*plan['max_simulation_seconds'],deadline=deadline,save_frame=_save_frame)
                    result['engine_metadata']=dict(env.env.engine_metadata)
                result['model']=name;episodes.append(result)
                report['comparison']=aggregate(episodes,len(cases));write_json(output/'summary.json',report)
                if not result['valid_for_comparison']:
                    raise ValueError('Physics execution failed comparison validity; retained score is not a valid model result')
                if result['stop_reason']=='wall_budget':raise TimeoutError('Partial episode retained at wall budget')
        if engineering_identity(root)!=verification_identity:
            raise ValueError('Runtime/decoder identity changed during comparison')
        if baseline_path is not None and (sha256(baseline_path)!=baseline_checkpoint_sha256
                or sha256(baseline_path.parent/'frozen.json')!=baseline_identity['frozen_sha256']):
            raise ValueError('Baseline changed during comparison')
        report['status']='completed'
    except BaseException as error:
        report.update(status='failed',first_error=repr(error),traceback=traceback.format_exc())
        write_json(output/'first-error.json',dict(error=repr(error),traceback=traceback.format_exc(),completed_episodes=len(episodes)))
        raise
    finally:
        report['wall_seconds']=time.monotonic()-began
        report['comparison']=aggregate(episodes,len(plan['cases']))
        write_json(output/'summary.json',report)
    return report
