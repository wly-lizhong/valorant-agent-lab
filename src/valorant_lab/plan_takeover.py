"""Train-only source-plan-v2 failure cases. Windows needs no model or Torch.

The v1 native prefix container still carries actual 60 Hz facts. Its explicit
model source type is separate from technical human replay; neither is an expert
label. Diagnostics remain outside policy RGB and the recurrent input stream.
"""
from __future__ import annotations
import copy
import gzip
import math
from pathlib import Path
import re
import time
import uuid
from .dataset import sha256, write_json
from .scenario import digest
from .source_capture import read_json, state_difference, validate_prefix, read_raw_frame
from .sequence.source_runtime import boundary
from .sequence.source_plan import SCHEMA as PROTOCOL, LIMITS

SCHEMA = 'valorant-source-plan-takeover-v1'
BATCH_VERSION = 'source-plan-takeover-v1'
SOURCE_TYPE = 'model_rollout_source_plan_v2'
MAX_PREFIX_WINDOWS = 240
# Native replay uses a double subtraction of float32 view angles; the RPC
# diagnostic wraps float32 first. Their rounding differs by <1e-4 degrees.
ACTUAL_ANGLE_TOLERANCE = 1e-4


def _hash(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def validate_model_prefix(prefix):
    """Check causal predictions against every executed tick, including neutral 0.

The final forecast is recorded as cancelled by takeover; it is not squeezed into
the preceding window or appended as an expert correction. Hashes identify local
evidence, not an external cryptographic attestation of model competence.
"""
    from .plan_capture import validate_request, BATCH_VERSION as STARTER
    p = prefix; k = p['windows']; origin = p.get('provenance',{})
    if p.get('protocol') != PROTOCOL or not 4 <= k <= MAX_PREFIX_WINDOWS:
        raise ValueError('Unsupported model prefix protocol/length')
    request = validate_request(origin.get('origin_request',{}))
    if (request['batch_version'] != STARTER or request['split'] != 'train'
            or origin.get('partition') != 'train' or origin.get('expert_override') is not False
            or origin.get('policy_input') != 'rgb_and_transport_only'):
        raise ValueError('Model cases require original train provenance without expert overrides')
    for key in ('checkpoint_sha256','source_sha256','runtime_sha256','dataset_sha256',
                'origin_capture_sha256','origin_request_sha256'):
        if not _hash(origin.get(key)): raise ValueError('Missing frozen model/data identity: '+key)
    if origin.get('parent_sha256') is not None and not _hash(origin['parent_sha256']):
        raise ValueError('Invalid parent checkpoint identity')
    if (not re.fullmatch('plan-[0-9a-f]{16}',str(origin.get('origin_clip_id','')))
            or not isinstance(origin.get('model_schema'),str) or not origin['model_schema']):
        raise ValueError('Missing model/recording provenance')
    execution_identity=origin.get('execution_source_identity')
    if (not isinstance(execution_identity,dict) or not execution_identity
            or any(not _hash(v) for v in execution_identity.values()) or p.get('source_identity')!=execution_identity):
        raise ValueError('Missing actual execution engine/source identity')
    for key in ('engine_seed','scenario','engine','visual_revision'):
        if p.get(key) != request[key]: raise ValueError('Prefix changed original train '+key)
    commands = p.get('commands',[])
    if len(commands) != k or p.get('pending_cancelled') != commands[-1].get('command'):
        raise ValueError('Full predictions and last cancelled forecast required')
    episode = commands[0]['command'].get('episode'); epoch = commands[0]['command'].get('epoch')
    if not isinstance(episode,str) or not episode or type(epoch) is not int:
        raise ValueError('Missing model episode/generation')
    previous = None
    for i,(record,row) in enumerate(zip(commands,p['rows'])):
        c=record['command']; n=boundary(i+2)-boundary(i+1)
        if (record.get('receipt',{}).get('disposition') != 'accepted' or c.get('schema') != PROTOCOL
                or c.get('observation') != i or c.get('decision') != i or c.get('episode') != episode
                or c.get('epoch') != epoch or c.get('start') != boundary(i+1) or c.get('end') != boundary(i+2)
                or c.get('valid') != [j<n for j in range(4)]):
            raise ValueError('Noncausal/rejected model command in prefix')
        if (not isinstance(c.get('keys'),list) or len(c['keys']) != 4
                or any(len(keys)!=7 or any(type(v)is not bool for v in keys) for keys in c['keys'])
                or any(any(keys) for keys in c['keys'][n:])):
            raise ValueError('Invalid model key slots')
        for name,limit in zip(('yaw','pitch'),LIMITS):
            if type(c.get(name)) not in (int,float) or not math.isfinite(c[name]) or abs(c[name])>limit+1e-6:
                raise ValueError('Invalid model angular request')
        if previous is not None and not state_difference(previous,row['before'])['passed']:
            raise ValueError('Discontinuous model prefix state')
        if abs(row['after']['simulation_time']-row['before']['simulation_time']-(row['end_tick']-row['start_tick'])/60)>.002:
            raise ValueError('Model prefix physics timing differs')
        previous=row['after']
        executed=commands[i-1]['command'] if i else None
        count=row['end_tick']-row['start_tick']
        for slot,tick in enumerate(row['ticks']):
            if (tick.get('episode')!=episode or tick.get('epoch')!=epoch
                    or tick.get('decision')!=i-1 or tick.get('expired_slot') is not False):
                raise ValueError('Executed tick belongs to a stale/expired model plan')
            for axis in ('actual_yaw','actual_pitch'):
                if type(tick.get(axis)) not in (int,float) or not math.isfinite(tick[axis]):
                    raise ValueError('Missing actual executed rotation')
            keys=executed['keys'][slot] if executed else [False]*7
            if tick['keys'] != keys: raise ValueError('Executed keys differ from model prediction')
            for name,axis in (('requested_yaw','yaw'),('requested_pitch','pitch')):
                expected=executed[axis]/count if executed else 0.
                if abs(tick[name]-expected)>1e-5: raise ValueError('Executed angle differs from model prediction')
    if not state_difference(p['rows'][-1]['after'],p['expected_state'])['passed']:
        raise ValueError('Handoff state differs from last executed fact')
    state=p['expected_state']
    if state.get('hp',0)<=0 or state.get('is_success') is True or state.get('termination_reason'):
        raise ValueError('Handoff must be alive, unfinished and recoverable')
    return p


def write_model_case(output, *, rows, commands, anchors, provenance, title, instructions, failure_reason):
    """Persist facts collected from a real model run; no expert label synthesis."""
    from .plan_capture import validate_request
    request=validate_request(provenance['origin_request'])
    if request['split']!='train': raise ValueError('Only train origins may produce learning corrections')
    k=len(rows)
    if set(anchors)!=set(range(k-3,k+1)): raise ValueError('Exactly four observed anchors required')
    p=dict(schema='valorant-source-prefix-v1',source_type=SOURCE_TYPE,protocol=PROTOCOL,
           split='train',windows=k,provenance=copy.deepcopy(provenance),rows=copy.deepcopy(rows),
           commands=copy.deepcopy(commands),pending_cancelled=copy.deepcopy(commands[-1]['command']),
           expected_state=copy.deepcopy(rows[-1]['after']))
    for key in ('engine_seed','scenario','engine','visual_revision'):p[key]=request[key]
    p['source_identity']=copy.deepcopy(provenance['execution_source_identity'])
    validate_model_prefix(p)
    case_id='plan-case-'+digest([provenance,rows,commands])[:16]
    directory=Path(output)/case_id;directory.mkdir(parents=True,exist_ok=False)
    p['expected_history']={}
    size=request['scenario']['width']*request['scenario']['height']*3
    for i,data in sorted(anchors.items()):
        if len(data)!=size: raise ValueError('Actual model observation shape differs')
        name=f'anchor-{i:06d}.rgb.gz'
        (directory/name).write_bytes(gzip.compress(data,compresslevel=1,mtime=0))
        p['expected_history'][name]=sha256(directory/name)
    write_json(directory/'prefix.json',p)
    case=dict(schema=SCHEMA,id=case_id,split='train',source_type=SOURCE_TYPE,
              engine_seed=p['engine_seed'],task=request['task'],source_trial=request['trial'],
              title=title,instructions=instructions,failure_reason=failure_reason,
              prefix_sha256=sha256(directory/'prefix.json'),anchor_files=p['expected_history'],
              provenance_sha256=digest(provenance),windows=k,train_eligible=False,
              created_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(directory/'case.json',case);load_case(directory/'case.json')
    return directory/'case.json'


def publish_model_case(staged_case, output, *, verify_inputs):
    """Keep failed post-run checks private; publish an immutable case atomically."""
    staged_case=Path(staged_case);case=load_case(staged_case)
    verify_inputs()
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    destination=output/case['id']
    if destination.exists():raise FileExistsError('Case already published: '+case['id'])
    # Collection stages under its run directory on the same instance disk.
    # Cross-device moves fail instead of exposing a partially copied case.
    staged_case.parent.rename(destination)
    return destination/'case.json'


def load_case(path, *, require_directory_id=True):
    path=Path(path);case=read_json(path)
    if (path.is_symlink() or path.parent.is_symlink() or case.get('schema')!=SCHEMA
            or not re.fullmatch('plan-case-[0-9a-f]{16}',str(case.get('id','')))
            or require_directory_id and path.parent.name!=case['id']
            or case.get('split')!='train' or case.get('source_type')!=SOURCE_TYPE or case.get('train_eligible') is not False):
        raise ValueError('Invalid train-only model takeover case')
    p=validate_prefix(path.parent/'prefix.json')
    if p['source_type']!=SOURCE_TYPE:raise ValueError('Technical replay cannot become a formal model case')
    origin=p['provenance']['origin_request']
    if (case.get('prefix_sha256')!=sha256(path.parent/'prefix.json')
            or case.get('anchor_files')!=p['expected_history'] or case.get('windows')!=p['windows']
            or case.get('provenance_sha256')!=digest(p['provenance'])
            or case.get('id')!='plan-case-'+digest([p['provenance'],p['rows'],p['commands']])[:16]
            or case.get('engine_seed')!=p['engine_seed'] or case.get('task')!=origin['task']
            or case.get('source_trial')!=origin['trial']):
        raise ValueError('Case/prefix provenance changed')
    if any(not isinstance(case.get(k),str) or not 1<=len(case[k])<=2000 for k in ('title','instructions','failure_reason')):
        raise ValueError('Missing bounded human task instructions')
    shape=(p['scenario']['height'],p['scenario']['width'],3)
    for name in p['expected_history']:read_raw_frame(path.parent/name,shape)
    return case


def make_correction_request(root, case_path, *, recording_session=None):
    from .native_source import source_identity
    from .plan_capture import validate_request
    case_path=Path(case_path);case=load_case(case_path);p=validate_prefix(case_path.parent/'prefix.json')
    if p['source_identity']!=source_identity(Path(root)):
        raise ValueError('纠错题与本机引擎/地图版本不同，请使用匹配的录制版本。')
    request=copy.deepcopy(p['provenance']['origin_request'])
    request.update(batch_version=BATCH_VERSION,trial='C-'+case['id'][10:],
                   source_identity=copy.deepcopy(p['source_identity']),
                   capture_windows=480,prefix_sha256=case['prefix_sha256'],
                   takeover_case_id=case['id'],takeover_case_sha256=sha256(case_path),source_trial=case['source_trial'],
                   recording_session=recording_session or 'plan-correction-'+uuid.uuid4().hex[:16],
                   declaration_nonce=uuid.uuid4().hex,
                   declared_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    return validate_request(request)


def verify_replayed_prefix(prefix_path, rows):
    """Verify every context state/action, not just a visually plausible endpoint."""
    p=validate_prefix(prefix_path);k=p['windows'];faults=[]
    if len(rows)<k: return dict(passed=False,windows_checked=0,faults=['incomplete_prefix'])
    for i,(expected,actual) in enumerate(zip(p['rows'],rows[:k])):
        if actual.get('index')!=i or actual.get('role')!='replay_context' or actual.get('control_generation')!=1:
            faults.append(dict(index=i,kind='context_identity'))
        for phase in ('before','after'):
            check=state_difference(expected[phase],actual[phase])
            if not check['passed']:faults.append(dict(index=i,kind=phase,errors=check['errors']))
        if len(expected['ticks'])!=len(actual['ticks']):
            faults.append(dict(index=i,kind='tick_count'));continue
        for a,b in zip(expected['ticks'],actual['ticks']):
            if a['tick']!=b['tick'] or a['keys']!=b['keys'] or any(abs(a[x]-b[x])>1e-5 for x in ('requested_yaw','requested_pitch')):
                faults.append(dict(index=i,kind='input',tick=a['tick']))
            if p['source_type']==SOURCE_TYPE and any(
                    type(b.get('applied_'+axis)) not in (int,float)
                    or not math.isfinite(b['applied_'+axis])
                    or abs(a['actual_'+axis]-b['applied_'+axis])>ACTUAL_ANGLE_TOLERANCE
                    for axis in ('yaw','pitch')):
                faults.append(dict(index=i,kind='actual_rotation',tick=a['tick']))
    return dict(passed=not faults,windows_checked=k,faults=faults,
                source='diagnostic_state_not_policy_input',prefix_sha256=sha256(prefix_path))
