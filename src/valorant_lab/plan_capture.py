"""Predeclared formal data for source-plan-v2; old technical clips stay QA.

The native recorder binds request.json before observing human inputs. Loading
never edits facts, promotes QA, or interprets old quantized actions as raw input.
"""
from __future__ import annotations
import json
import hashlib
import math
from pathlib import Path
import re
import time
import uuid
from .dataset import sha256, split_seed, validate_seed_split, write_json
from .scenario import digest, load_scenario, validate_scenario
from .source_capture import (RAW_SCHEMA, read_json, validate_rows, frame_at,
                             validate_prefix, verify_handoff, state_difference)
from .sequence.source_plan import SCHEMA as PROTOCOL, LABEL_VERSION, derive_plan, supervised_pair
from .sequence.source_runtime import projection

SCHEMA = 'valorant-source-plan-clip-v2'
REQUEST_SCHEMA = 'valorant-source-plan-request-v2'
BATCH_VERSION = 'source-plan-starter-v2'
ENGINE = 'ca-val-aim-v2.15.0-lab-v3'
VISUAL_REVISION = 'fixed-step-visuals-v4'
CAPTURE_WINDOWS = 480
# A 300 ms response allowance after the window containing the kill. This is an
# admission tolerance, not extra firing advice; all post-kill fire is reported.
POST_KILL_RELEASE_TICKS = 18
PURPOSES = {'train': 'supervised_demonstration', 'validation': 'independent_validation'}
TASKS = {
    'walk': ('无人走转', 'lotus_route.json',
             '沿 A Root 前进，在拐角用小幅鼠标调整转向，继续到 A 入口终点。中间自然松开 W 停一次，再继续；全程不射击。'),
    'near_left': ('近距向左瞄准', 'lotus_capture_left.json',
                  '先向前走约0.5秒并松开移动键，向左小幅瞄准可见敌人。优先瞄头，短点射，敌人倒下后松开左键，再沿通道走到 A 入口。'),
    'near_right': ('近距向右瞄准', 'lotus_capture_right.json',
                   '先向前走约0.5秒并松开移动键，向右小幅瞄准可见敌人。优先瞄头，短点射，敌人倒下后松开左键，再沿通道走到 A 入口。'),
    'mid': ('行走接敌与继续走', 'lotus_shooting.json',
            '先沿 A Root 走约1秒，看到敌人后松开移动键，调整准星并短点射。优先瞄头，没打中就修正后继续；击杀后停止开火，继续走到 A 入口。'),
}


def trials():
    """Eight train and four separate validation seeds; no dev/test capture."""
    result = {}
    keys = list(TASKS)
    for i in range(8):
        result[f'T{i+1:02d}'] = {'split': 'train', 'task': keys[i % 4], 'engine_seed': 27001+i}
    for i in range(4):
        result[f'V{i+1:02d}'] = {'split': 'validation', 'task': keys[i], 'engine_seed': split_seed('validation', 27021+i)}
    return result


def make_request(root, trial, *, recording_session=None, capture_windows=CAPTURE_WINDOWS):
    from .native_source import source_identity
    spec = trials().get(trial)
    if spec is None:
        raise ValueError('请使用 T01–T08 或 V01–V04，分区不能手动互换。')
    root = Path(root)
    scenario = load_scenario(root/'configs'/TASKS[spec['task']][1])
    scenario.update(width=640, height=360, render_width=640, render_height=360, max_steps=10000)
    request = dict(schema=REQUEST_SCHEMA, batch_version=BATCH_VERSION,
                   protocol=PROTOCOL, label_version=LABEL_VERSION, trial=trial, **spec,
                   purpose=PURPOSES[spec['split']], capture_windows=capture_windows,
                   scenario=scenario, scenario_hash=digest(scenario), source_identity=source_identity(root),
                   scenario_file_sha256=hashlib.sha256(scenario_bytes(scenario)).hexdigest(),
                   recording_session=recording_session or 'plan-session-'+uuid.uuid4().hex[:16],
                   declaration_nonce=uuid.uuid4().hex, declared_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   engine=ENGINE, visual_revision=VISUAL_REVISION, prefix_sha256=None)
    validate_request(request)
    return request


def scenario_bytes(scenario):
    """Stable LF UTF-8 bytes used for the actual engine config on both OSes."""
    return json.dumps(scenario, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def validate_request(request):
    from .plan_takeover import BATCH_VERSION as CORRECTION_BATCH
    correction = request.get('batch_version') == CORRECTION_BATCH
    if (request.get('schema') != REQUEST_SCHEMA or request.get('batch_version') not in (BATCH_VERSION,CORRECTION_BATCH)
            or request.get('protocol') != PROTOCOL or request.get('label_version') != LABEL_VERSION
            or request.get('engine') != ENGINE or request.get('visual_revision') != VISUAL_REVISION):
        raise ValueError('Formal recording request version mismatch')
    spec = trials().get(request.get('source_trial') if correction else request.get('trial'))
    if spec is None or any(request.get(k) != v for k, v in spec.items()):
        raise ValueError('Formal task/seed/partition differs from the predeclared starter set')
    if correction:
        case_id=request.get('takeover_case_id','')
        if (request.get('split')!='train' or not re.fullmatch('plan-case-[0-9a-f]{16}',str(case_id))
                or request.get('trial')!='C-'+case_id[10:]
                or any(not re.fullmatch('[0-9a-f]{64}',str(request.get(k,''))) for k in ('prefix_sha256','takeover_case_sha256'))):
            raise ValueError('Missing train correction case/predeclared prefix identity')
    elif request.get('prefix_sha256') is not None or any(k in request for k in ('takeover_case_id','takeover_case_sha256','source_trial')):
        raise ValueError('Starter requests cannot silently become correction data')
    validate_seed_split(request['split'], request['engine_seed'])
    if request.get('purpose') != PURPOSES[request['split']]:
        raise ValueError('QA/evaluation cannot be promoted to formal train')
    if type(request.get('capture_windows')) is not int or not 240 <= request['capture_windows'] <= 480:
        raise ValueError('Formal capture is bounded to 15–30 seconds')
    if not re.fullmatch('[0-9a-f]{32}', str(request.get('declaration_nonce', ''))):
        raise ValueError('Missing declaration identity')
    if not isinstance(request.get('recording_session'), str) or not request['recording_session']:
        raise ValueError('Missing recording session')
    identity = request.get('source_identity')
    if not isinstance(identity, dict) or not identity or any(not re.fullmatch('[0-9a-f]{64}', str(v)) for v in identity.values()):
        raise ValueError('Missing frozen source hashes')
    validate_scenario(request['scenario'])
    if request.get('scenario_hash') != digest(request['scenario']):
        raise ValueError('Declared scenario identity changed')
    if request.get('scenario_file_sha256') != hashlib.sha256(scenario_bytes(request['scenario'])).hexdigest():
        raise ValueError('Declared native scenario bytes changed')
    return request


def derive_pairs(rows):
    """A label for observation i is the actual executed window i+1, never i."""
    result = []
    for i, row in enumerate(rows):
        paired = i+1 < len(rows) and supervised_pair(row, rows[i+1])
        result.append(dict(observation_index=i, target_index=i+1 if i+1 < len(rows) else None,
                           paired=paired, label=derive_plan(rows[i+1]) if paired else None))
    return result


def audit_operation(raw, rows, request):
    """Task facts for admission/diagnostics only, never policy inputs."""
    human = [r for r in rows if r['role'] != 'replay_context']
    ticks = [t for r in human for t in r['ticks']]
    issues = list(raw.get('quality_issues', []))
    if raw.get('source') != 'human': issues.append('not_human')
    if raw.get('complete') is not True: issues.append('incomplete_capture')
    if raw.get('final', {}).get('is_success') is not True: issues.append('task_not_completed')
    if not rows or raw.get('final', {}).get('is_success') != rows[-1]['after'].get('is_success'):
        issues.append('final_state_disagrees')
    elif not state_difference(rows[-1]['after'], raw['final'])['passed']:
        issues.append('final_state_disagrees')
    if not human: issues.append('no_human_windows')
    # The causal runtime has no prediction before its first observation. The
    # recording instruction asks for 0.5 seconds stillness, rather than replacing
    # a human's initial motion with fabricated neutral labels.
    if human and any(any(t['keys']) or abs(t['requested_yaw']) > 1e-8 or abs(t['requested_pitch']) > 1e-8
                     for t in human[0]['ticks']):
        issues.append('initial_window_not_neutral')
    moved = [t['tick'] for t in ticks if any(t['keys'][:4])]
    fired = [t['tick'] for t in ticks if t['keys'][6]]
    final = raw.get('final', {})
    correction = request.get('batch_version') == 'source-plan-takeover-v1'
    initial = human[0]['before'] if human else {}
    kill_rows = [r for r in human if r['after'].get('kills', 0) > r['before'].get('kills', 0)]
    after_kill_ticks = [t for t in ticks if kill_rows and t['tick'] >= kill_rows[-1]['end_tick']]
    after_kill = [t['tick'] for t in after_kill_ticks if any(t['keys'][:4]) and not t['keys'][6]]
    post_kill_fire = [t['tick'] for t in after_kill_ticks if t['keys'][6]]
    moving_fire = [t['tick'] for t in ticks if t['keys'][6] and any(t['keys'][:4])]
    if not moved: issues.append('no_movement')
    if request['task'] == 'walk':
        if fired or final.get('shots', 0)-(initial.get('shots',0) if correction else 0): issues.append('no_target_firing')
        if sum(abs(t['requested_yaw']) for t in ticks) < 1: issues.append('no_turning')
    else:
        if not correction and (not moved or not fired or moved[0] >= fired[0]): issues.append('move_before_fire_missing')
        if correction:
            alive = any(e.get('exists',True) and not e.get('dead',False) for e in initial.get('enemy_states',[]))
            # The human may begin already stopped in front of an enemy. Do not
            # demand an artificial W tap merely to satisfy the starter recipe.
            needs_kill = alive or initial.get('kills',0)==0
            if needs_kill and (not fired or final.get('kills',0)<=initial.get('kills',0)
                               or final.get('hits',0)<=initial.get('hits',0)):
                issues.append('human_engagement_not_completed')
            if needs_kill and not after_kill: issues.append('post_kill_movement_missing')
            if not needs_kill and fired: issues.append('no_target_firing')
        else:
            if not final.get('hits', 0) or not final.get('kills', 0): issues.append('engagement_not_completed')
            if not after_kill: issues.append('post_kill_movement_missing')
        if len(moving_fire) > 2: issues.append('sustained_firing_while_moving')
        if kill_rows and any(t >= kill_rows[-1]['end_tick']+POST_KILL_RELEASE_TICKS for t in post_kill_fire):
            issues.append('post_kill_fire_not_released')
    return dict(issues=sorted(set(issues)), shots=final.get('shots', 0), hits=final.get('hits', 0),
                kills=final.get('kills', 0), is_success=final.get('is_success') is True,
                first_move_tick=moved[0] if moved else None, first_fire_tick=fired[0] if fired else None,
                post_kill_moving_ticks=len(after_kill), post_kill_firing_ticks=len(post_kill_fire),
                simultaneous_moving_firing_ticks=len(moving_fire), post_kill_release_tolerance_ticks=POST_KILL_RELEASE_TICKS,
                source='native_facts_not_policy_input')


def _check_native(raw, request, directory):
    if (raw.get('schema') != RAW_SCHEMA or raw.get('engine') != request['engine']
            or raw.get('visual_revision') != request['visual_revision']
            or raw.get('recording_purpose') != request['purpose']
            or raw.get('request_sha256') != sha256(directory/'request.json')
            or raw.get('scenario_file_sha256') != request['scenario_file_sha256']
            or raw.get('engine_seed') != request['engine_seed']
            or raw.get('physics_hz') != 60 or raw.get('decision_hz_average') != 16):
        raise ValueError('Native pre-recording declaration missing/mismatched; technical QA cannot be promoted')
    fov = raw.get('horizontal_fov')
    if not isinstance(fov, (float, int)) or isinstance(fov, bool) or not math.isfinite(fov) or not 1 < fov < 179:
        raise ValueError('Missing actual native camera FOV')
    if raw.get('width') != request['scenario']['width'] or raw.get('height') != request['scenario']['height']:
        raise ValueError('Native viewport does not match declared recording')
    if raw.get('steps', 0) > request['capture_windows']:
        raise ValueError('Recording exceeds its frozen capture bound')


def _prefix_files(directory, raw, request, meta, *, verify_frames):
    if not raw.get('prefix_windows'):
        if request.get('prefix_sha256') is not None:
            raise ValueError('Declared prefix was not executed')
        return
    required = {'prefix.json', 'handoff.json', 'handoff.rgb.gz', 'handoff-verification.json', 'first-human-verification.json'}
    if not required.issubset(meta['files']) or request.get('prefix_sha256') != sha256(directory/'prefix.json'):
        raise ValueError('Missing formal handoff declaration/receipts')
    prefix = validate_prefix(directory/'prefix.json')
    if (prefix['windows'] != raw['prefix_windows'] or prefix['scenario'] != request['scenario']
            or prefix['engine_seed'] != request['engine_seed'] or prefix['source_identity'] != request['source_identity']):
        raise ValueError('Formal prefix identity differs')
    if request['split'] != 'train':
        raise ValueError('This prefix implementation only supports isolated train provenance')
    if request.get('batch_version') == 'source-plan-takeover-v1':
        from .plan_takeover import load_case, SOURCE_TYPE, verify_replayed_prefix
        if ('case.json' not in meta['files'] or request.get('takeover_case_sha256')!=sha256(directory/'case.json')
                or prefix['source_type']!=SOURCE_TYPE):
            raise ValueError('Formal correction case is missing or differs')
        case=load_case(directory/'case.json',require_directory_id=False)
        if (case['id']!=request.get('takeover_case_id') or case['source_trial']!=request.get('source_trial')
                or case['task']!=request['task'] or meta.get('correction_case_id')!=case['id']):
            raise ValueError('Formal correction origin differs')
        origin=prefix['provenance']
        expected_origin=dict(clip_id=origin['origin_clip_id'],capture_sha256=origin['origin_capture_sha256'])
        if meta.get('correction_origin')!=expected_origin:raise ValueError('Correction parent recording changed')
        rows=[json.loads(line) for line in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
        if not verify_replayed_prefix(directory/'prefix.json',rows)['passed']:
            raise ValueError('Actual model prefix was not reproduced consistently')
    else:
        raise ValueError('Replay prefix requires a predeclared correction request')
    for name in ('handoff-verification.json', 'first-human-verification.json'):
        receipt = read_json(directory/name)
        if receipt.get('usable') is not True or receipt.get('prefix_sha256') != request['prefix_sha256']:
            raise ValueError('Formal handoff verification failed')
    if verify_frames and not verify_handoff(directory/'prefix.json', directory, first_human=True)['usable']:
        raise ValueError('Formal local handoff/history differs')


def finalize_plan_clip(directory):
    """Only a capture whose engine saved the declaration can be finalized."""
    directory = Path(directory)
    try:
        return _finalize_plan_clip(directory)
    except Exception as error:
        reject_plan_clip(directory,error)
        raise


def reject_plan_clip(directory, error):
    """Invalidate derived admission only; retain native facts and first evidence."""
    directory=Path(directory);path=directory/'capture.json'
    if path.is_file() and not (directory/'capture-before-rejection.json').exists():
        (directory/'capture-before-rejection.json').write_bytes(path.read_bytes())
    try:meta=read_json(path)
    except (ValueError,OSError):meta=dict(schema=SCHEMA,clip_id=directory.name)
    meta.update(accepted=False,train_eligible=False,validation_error=repr(error))
    write_json(path,meta)
    if not (directory/'finalization-error.json').exists():
        write_json(directory/'finalization-error.json',dict(error=repr(error),raw_facts_preserved=True))


def _finalize_plan_clip(directory):
    directory = Path(directory)
    request = validate_request(read_json(directory/'request.json'))
    raw = read_json(directory/'native.json')
    _check_native(raw, request, directory)
    rows = [json.loads(line) for line in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    validate_rows(rows, raw)
    pairs = derive_pairs(rows)
    write_json(directory/'labels.json', pairs)
    audit = audit_operation(raw, rows, request)
    names = ['request.json', 'native.json', 'steps.jsonl', 'labels.json']+[f'frame-{i:06d}.rgb.gz' for i in range(len(rows))]
    for extra in ('case.json', 'prefix.json', 'handoff.json', 'handoff.rgb.gz', 'handoff-verification.json', 'first-human-verification.json'):
        if (directory/extra).is_file(): names.append(extra)
    names.extend(p.name for p in sorted(directory.glob('anchor-*.rgb.gz')))
    accepted = bool(raw.get('accepted') is True and not audit['issues'])
    meta = dict(schema=SCHEMA, clip_id=directory.name, label_version=LABEL_VERSION, protocol=PROTOCOL,
                split=request['split'], purpose=request['purpose'], trial=request['trial'], task=request['task'],
                train_eligible=accepted and request['split'] == 'train', accepted=accepted, source=raw['source'],
                source_identity=request['source_identity'], recording_session=request['recording_session'],
                request_sha256=sha256(directory/'request.json'), scenario=request['scenario'],
                scenario_hash=request['scenario_hash'], engine_seed=request['engine_seed'],
                case_key=digest([request['scenario'], request['engine_seed']]),
                physics_hz=60, decision_hz_average=16, horizontal_fov=raw['horizontal_fov'],
                projection_version='source_projection_v1', forecast_windows=1,
                files={name:sha256(directory/name) for name in names}, audit=audit)
    if request.get('takeover_case_id'):
        meta['correction_case_id']=request['takeover_case_id']
        origin=validate_prefix(directory/'prefix.json')['provenance']
        meta['correction_origin']=dict(clip_id=origin['origin_clip_id'],capture_sha256=origin['origin_capture_sha256'])
    # Publish accepted=true only after every file, frame and handoff is valid.
    _validate_plan_clip(directory,meta)
    write_json(directory/'capture.json', meta)
    return directory


def load_plan_clip(directory, *, require_accepted=False, for_learning=False, verify_frames=True):
    directory = Path(directory)
    return _validate_plan_clip(directory,read_json(directory/'capture.json'),
                               require_accepted=require_accepted,for_learning=for_learning,verify_frames=verify_frames)


def _validate_plan_clip(directory, meta, *, require_accepted=False, for_learning=False, verify_frames=True):
    if directory.is_symlink() or not re.fullmatch(r'plan-[0-9a-f]{16}', directory.name):
        raise ValueError('Formal clip identity mismatch; QA/old clips are not learning data')
    if (meta.get('schema') != SCHEMA or meta.get('protocol') != PROTOCOL
            or meta.get('label_version') != LABEL_VERSION or meta.get('clip_id') != directory.name
            or meta.get('forecast_windows') != 1 or meta.get('projection_version') != 'source_projection_v1'):
        raise ValueError('Formal source-plan data version mismatch')
    for name, expected in meta['files'].items():
        path = directory/name
        if '/' in name or '\\' in name or name in ('.', '..') or path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe formal capture file')
        if sha256(path) != expected:
            raise ValueError('Formal capture content changed')
    request = validate_request(read_json(directory/'request.json'))
    if request['batch_version']==BATCH_VERSION and any(k in meta for k in ('correction_case_id','correction_origin')):
        raise ValueError('Starter metadata cannot claim a correction origin')
    raw = read_json(directory/'native.json')
    _check_native(raw, request, directory)
    for key in ('scenario', 'scenario_hash', 'source_identity', 'recording_session', 'split', 'purpose', 'trial', 'task', 'engine_seed'):
        if meta.get(key) != request[key]: raise ValueError('Formal metadata disagrees with native-bound request')
    if (meta.get('request_sha256') != sha256(directory/'request.json') or meta.get('source') != raw['source']
            or meta.get('horizontal_fov') != raw['horizontal_fov']
            or meta.get('case_key') != digest([request['scenario'], request['engine_seed']])
            or meta.get('physics_hz') != 60 or meta.get('decision_hz_average') != 16):
        raise ValueError('Formal recording identity changed')
    rows = [json.loads(line) for line in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    validate_rows(rows, raw)
    expected_files = {'request.json', 'native.json', 'steps.jsonl', 'labels.json', *(f'frame-{i:06d}.rgb.gz' for i in range(len(rows)))}
    if not expected_files.issubset(meta['files']): raise ValueError('Formal manifest is incomplete')
    if read_json(directory/'labels.json') != derive_pairs(rows):
        raise ValueError('Forecast labels do not match immutable native actions')
    audit = audit_operation(raw, rows, request)
    accepted = raw.get('accepted') is True and not audit['issues']
    if meta.get('audit') != audit or meta.get('accepted') is not accepted or meta.get('train_eligible') is not (accepted and request['split'] == 'train'):
        raise ValueError('Formal quality/admission state changed')
    if (require_accepted or for_learning) and not accepted:
        raise ValueError('Formal clip failed task/input quality review: '+', '.join(audit['issues']))
    if for_learning and (request['split'] != 'train' or meta.get('train_eligible') is not True):
        raise ValueError('Only approved train clips can enter learning; validation/dev/test stay isolated')
    shape = (request['scenario']['height'], request['scenario']['width'], 3)
    if shape[:2] != (360, 640): raise ValueError('Formal v2 viewport is fixed at 640x360')
    if verify_frames:
        for i in range(len(rows)): frame_at(directory, i, shape)
    _prefix_files(directory, raw, request, meta, verify_frames=verify_frames)
    if raw.get('prefix_windows'):
        prefix = validate_prefix(directory/'prefix.json')
        for expected, actual in zip(prefix['rows'], rows):
            for a, b in zip(expected['ticks'], actual['ticks']):
                if any(a[k] != b[k] for k in ('tick', 'keys', 'requested_yaw', 'requested_pitch')):
                    raise ValueError('Formal replay context differs from native prefix')
    return meta, rows


def observation_sequence(directory, *, for_learning=True):
    """Chronological local pixels, no padded history or diagnostic-state input."""
    meta, rows = load_plan_clip(directory, require_accepted=True, for_learning=for_learning, verify_frames=False)
    shape = (meta['scenario']['height'], meta['scenario']['width'], 3)
    for i, pair in enumerate(derive_pairs(rows)):
        rgb, _ = projection(frame_at(directory, i, shape), horizontal_fov=meta['horizontal_fov'])
        yield dict(rgb=rgb, label=pair['label'], expert=pair['paired'], reset=i == 0,
                   role=rows[i]['role'], control_generation=rows[i]['control_generation'],
                   observation_index=i, target_index=pair['target_index'])
