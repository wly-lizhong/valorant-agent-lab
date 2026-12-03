"""Source-protocol technical clips. No Torch, model inference or OS input hooks.

Native facts are immutable; labels are derived, masked and never silently promoted
to training. Old nine-bin episodes are intentionally not accepted by this loader.
"""
from __future__ import annotations
import gzip
import json
import math
from pathlib import Path
import re
import numpy as np
from .dataset import sha256, validate_seed_split, write_json
from .scenario import digest, validate_scenario
from .sequence.source_runtime import X, Y, DEGREES_PER_UNIT, boundary, projection

SCHEMA = 'valorant-source-clip-v1'
RAW_SCHEMA = 'valorant-source-native-v1'
LABEL_VERSION = 'source-labels-v1'
KEY_COLUMNS = (0, 1, 2, 3, 4, 10, 11)
ROLES = ('human', 'replay_context', 'human_correction')
MAX_WINDOWS = 480
STATE_LIMITS = {'position': .02, 'yaw': .03, 'pitch': .03}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def frame_at(directory, index, shape):
    return read_raw_frame(Path(directory) / f'frame-{index:06d}.rgb.gz', shape)


def read_raw_frame(path, shape):
    count = math.prod(shape)
    with gzip.open(path, 'rb') as stream:
        data = stream.read(count + 1)
    if len(data) != count:
        raise ValueError('Raw source frame size mismatch')
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def state_difference(expected, actual):
    """Diagnostics only; no privileged state is ever returned as model input."""
    errors = {}
    for name, limit in STATE_LIMITS.items():
        a, b = np.asarray(expected[name]), np.asarray(actual[name])
        d = (b - a + 180) % 360 - 180 if name == 'yaw' else b - a
        value = float(np.max(np.abs(d)))
        if not math.isfinite(value) or value > limit:
            errors[name] = value
    for name in ('ammo', 'reserve', 'hp', 'shield', 'shots', 'hits', 'kills', 'waypoint', 'grounded', 'reloading', 'crouching', 'is_success', 'termination_reason'):
        if expected.get(name) != actual.get(name):
            errors[name] = [expected.get(name), actual.get(name)]
    for name,limit in (('velocity',.02),('view_yaw',.03),('view_pitch',.03),('reload_left',.002),('equip_left',.002)):
        if name in expected or name in actual:
            if name not in expected or name not in actual:
                errors[name]='field missing';continue
            d=np.asarray(actual[name])-np.asarray(expected[name])
            if name=='view_yaw':d=(d+180)%360-180
            if not np.all(np.isfinite(d)) or np.max(np.abs(d))>limit:errors[name]='state differs'
    ea, eb = expected.get('enemy_states', []), actual.get('enemy_states', [])
    if len(ea) != len(eb):
        errors['enemy_count'] = [len(ea), len(eb)]
    # Preserve all enemy fields for diagnostics; discrete life/health must match.
    for i, (a, b) in enumerate(zip(ea, eb)):
        for key in ('dead', 'hp', 'shield', 'exists', 'variant', 'index'):
            if a.get(key) != b.get(key): errors[f'enemy_{i}_{key}'] = [a.get(key), b.get(key)]
        for key in ('position', 'feet', 'velocity'):
            if key in a and key in b and np.max(np.abs(np.asarray(a[key])-np.asarray(b[key]))) > .02:
                errors[f'enemy_{i}_{key}'] = 'position differs'
    return {'passed': not errors, 'errors': errors, 'tolerances': STATE_LIMITS}


def derive_window(row):
    ticks = row['ticks']
    buttons = np.asarray([t['keys'] for t in ticks], dtype=bool)
    yaw = sum(t['requested_yaw'] for t in ticks)
    pitch = sum(t['requested_pitch'] for t in ticks)
    units = (yaw / DEGREES_PER_UNIT, -pitch / DEGREES_PER_UNIT)
    xi = int(np.argmin(np.abs(np.asarray(X)-units[0])))
    yi = int(np.argmin(np.abs(np.asarray(Y)-units[1])))
    raw_classes = [xi, yi]
    # Pinned source TRAIN label folding. Runtime limits are a separate contract.
    xi = X.index(int(np.clip(X[xi], -300, 300)))
    yi = Y.index(int(np.clip(Y[yi], -50, 50)))
    labels = np.zeros(52, dtype=np.float32)
    mask = np.zeros(52, dtype=bool)
    stable = np.all(buttons == buttons[0], axis=0)
    subtick = set()
    for tick in ticks:
        for column in range(7):
            edges = {e['pressed'] for e in tick.get('input_events', []) if e.get('kind')=='key' and e.get('key')==column}
            if edges == {True,False}:subtick.add(column)
    for column in subtick:stable[column]=False
    labels[list(KEY_COLUMNS)] = buttons.any(axis=0)
    mask[list(KEY_COLUMNS)] = stable
    labels[13+xi] = labels[36+yi] = 1
    mask[13:51] = True
    applied = [X[xi]*DEGREES_PER_UNIT, -Y[yi]*DEGREES_PER_UNIT]
    error = [applied[0]-yaw, applied[1]-pitch]
    saturated = [abs(units[0]) > 300, abs(units[1]) > 50]
    # Saturated requests cannot be advertised as faithfully represented labels.
    if saturated[0]: mask[13:36] = False
    if saturated[1]: mask[36:51] = False
    if row['role'] == 'replay_context': mask[:] = False
    return dict(version=LABEL_VERSION, labels=labels.tolist(), expert_mask=mask.tolist(),
                raw_units=list(units), raw_classes=raw_classes, classes=[xi, yi],
                requested_angles=[yaw, pitch], executable_angles=applied,
                quantization_error_degrees=error, saturated=saturated,
                unstable_buttons=[int(i) for i in np.flatnonzero(~stable)],
                subtick_buttons=sorted(subtick),
                phase=row['role'], start_tick=row['start_tick'], end_tick=row['end_tick'])


def validate_rows(rows, manifest):
    if not 1 <= len(rows) <= MAX_WINDOWS or len(rows) != manifest['steps']:
        raise ValueError('Invalid source recording length')
    prefix = manifest.get('prefix_windows', 0)
    if type(prefix) is not int or not 0 <= prefix < len(rows):
        raise ValueError('Invalid replay prefix boundary')
    previous_after = None
    last_wall = -math.inf
    for index, row in enumerate(rows):
        if row['index'] != index or row['start_tick'] != boundary(index) or row['end_tick'] != boundary(index+1):
            raise ValueError('Source window/tick order mismatch')
        expected_role = 'replay_context' if index < prefix else 'human_correction' if prefix else 'human'
        if row['role'] != expected_role or row['episode'] != manifest['episode']:
            raise ValueError('Source episode or expert/context identity mismatch')
        if row['control_generation'] != (2 if prefix and index >= prefix else 1):
            raise ValueError('Control generation mismatch')
        n = boundary(index+1)-boundary(index)
        if len(row['ticks']) != n:
            raise ValueError('Incomplete physics window')
        timing = row['timing']
        if not timing['sample_wall'] <= timing['draw_wall'] <= timing['capture_wall'] <= row['ticks'][0]['consume_wall']:
            raise ValueError('Observation is not before the executed action')
        if timing['sample_wall'] < last_wall:
            raise ValueError('Nonmonotonic recording clock')
        last_wall = row['ticks'][-1]['consume_wall']
        if previous_after and not state_difference(previous_after, row['before'])['passed']:
            raise ValueError('World advanced between adjacent observation/action windows')
        previous_after = row['after']
        for offset, tick in enumerate(row['ticks']):
            if tick['tick'] != boundary(index)+offset or len(tick['keys']) != 7 or any(type(x) is not bool for x in tick['keys']):
                raise ValueError('Invalid native physics fact')
            if not all(math.isfinite(tick[k]) for k in ('requested_yaw','requested_pitch','applied_yaw','applied_pitch','consume_wall')):
                raise ValueError('Nonfinite source input')
            if tick['consume_wall'] < timing['capture_wall']:
                raise ValueError('Input consumed before observation')
            if offset and tick['consume_wall']<row['ticks'][offset-1]['consume_wall']:
                raise ValueError('Nonmonotonic physics consumption')
            if row['role'] != 'replay_context':
                dx, dy = tick['mouse_pixels']
                sensitivity = manifest['sensitivity_degrees_per_pixel']
                if abs(tick['requested_yaw']-dx*sensitivity) > 1e-5 or abs(tick['requested_pitch']+dy*sensitivity) > 1e-5:
                    raise ValueError('Raw mouse requests were changed or quantized')
                for event in tick['input_events']:
                    if event['received_wall'] > tick['consume_wall']:
                        raise ValueError('Future input event')
        if abs(row['after']['simulation_time']-row['before']['simulation_time']-n/60) > .002:
            raise ValueError('Unexpected physics time')
    return True


def load_replay_clip(directory, *, require_accepted=False):
    """Read either native format for QA without converting labels or provenance."""
    meta = read_json(Path(directory)/'capture.json')
    if meta.get('schema') == 'valorant-source-plan-clip-v2':
        from .plan_capture import load_plan_clip
        return load_plan_clip(directory, require_accepted=require_accepted)
    return load_clip(directory, require_accepted=require_accepted)


def load_clip(directory, *, require_accepted=False, for_learning=False, verify_frames=True):
    directory = Path(directory)
    meta = read_json(directory/'capture.json')
    if meta.get('schema') != SCHEMA or meta.get('label_version') != LABEL_VERSION:
        raise ValueError('Source clip schema mismatch; old recordings cannot be reinterpreted')
    if not re.fullmatch(r'source-[0-9a-f]{16}', directory.name) or meta['clip_id'] != directory.name:
        raise ValueError('Source clip identity mismatch')
    validate_seed_split(meta['split'],meta['engine_seed'])
    if meta['split'] != 'train' or meta['purpose'] != 'technical_qa' or meta['train_eligible'] is not False:
        raise ValueError('This stage only accepts isolated train technical QA clips')
    if for_learning:
        raise ValueError('Technical clips are not learning data; a new audited data version is required')
    validate_scenario(meta['scenario'])
    if meta['scenario_hash'] != digest(meta['scenario']): raise ValueError('Scenario identity changed')
    raw = read_json(directory/'native.json')
    if raw['schema'] != RAW_SCHEMA or raw['engine_seed'] != meta['engine_seed'] or raw['source'] != meta['source']:
        raise ValueError('Native identity mismatch')
    if require_accepted and (not meta['accepted'] or not raw['accepted'] or raw['source'] != 'human'
                            or raw['quality_issues'] or not raw['complete']):
        raise ValueError('Only confirmed, complete human technical clips can be exchanged')
    for name, expected in meta['files'].items():
        if '/' in name or '\\' in name or name in ('.','..') or not (directory/name).is_file() or (directory/name).is_symlink():
            raise ValueError('Unsafe source capture file')
        if sha256(directory/name) != expected: raise ValueError('Source capture content changed')
    rows = [json.loads(line) for line in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    validate_rows(rows,raw)
    expected_files = {'native.json','steps.jsonl','labels.json',*(f'frame-{i:06d}.rgb.gz' for i in range(len(rows)))}
    if not expected_files.issubset(meta['files']): raise ValueError('Missing source capture manifest files')
    if read_json(directory/'labels.json') != [derive_window(r) for r in rows]:
        raise ValueError('Derived labels do not match immutable native facts')
    shape = (meta['scenario']['height'],meta['scenario']['width'],3)
    if min(shape[:2]) < 360 or shape[1] < 640: raise ValueError('Source raw viewport too small')
    if verify_frames:
        for i in range(len(rows)): frame_at(directory,i,shape)
    if raw.get('prefix_windows'):
        if not {'prefix.json','handoff.json','handoff.rgb.gz','handoff-verification.json','first-human-verification.json'}.issubset(meta['files']):
            raise ValueError('Missing handoff provenance')
        p=validate_prefix(directory/'prefix.json')
        if (p['windows']!=raw['prefix_windows'] or p['scenario']!=meta['scenario']
                or p['engine_seed']!=meta['engine_seed'] or p['source_identity']!=meta['source_identity']):
            raise ValueError('Prefix scenario/boundary mismatch')
        for expected,actual in zip(p['rows'],rows):
            for a,b in zip(expected['ticks'],actual['ticks']):
                if any(a[key]!=b[key] for key in ('tick','keys','requested_yaw','requested_pitch')):
                    raise ValueError('Executed replay prefix differs from frozen native input')
        for file in ('handoff-verification.json','first-human-verification.json'):
            receipt=read_json(directory/file)
            if receipt.get('usable')is not True or receipt.get('prefix_sha256')!=sha256(directory/'prefix.json'):
                raise ValueError('Unverified handoff receipt')
        if verify_frames and not verify_handoff(directory/'prefix.json',directory,first_human=True)['usable']:
            raise ValueError('First human observation/history does not reproduce the anchor')
    return meta,rows


def finalize_clip(directory, request, scenario):
    directory = Path(directory);raw = read_json(directory/'native.json')
    validate_seed_split(request['split'],request['engine_seed'])
    if request['split'] != 'train': raise ValueError('Technical QA must use train partition')
    if raw['schema'] != RAW_SCHEMA or raw['engine_seed'] != request['engine_seed']:
        raise ValueError('Native/request mismatch')
    rows = [json.loads(line) for line in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    validate_rows(rows,raw)
    labels = [derive_window(row) for row in rows]
    write_json(directory/'labels.json',labels)
    names = ['native.json','steps.jsonl','labels.json']+[f'frame-{i:06d}.rgb.gz' for i in range(len(rows))]
    for extra in ('handoff.json','handoff.rgb.gz','handoff-verification.json','first-human-verification.json','prefix.json'):
        if (directory/extra).is_file():names.append(extra)
    names.extend(p.name for p in sorted(directory.glob('anchor-*.rgb.gz')))
    meta = dict(schema=SCHEMA,label_version=LABEL_VERSION,clip_id=directory.name,
                split='train',purpose='technical_qa',train_eligible=False,source=raw['source'],
                accepted=bool(raw['accepted'] and not raw['quality_issues'] and raw['complete']),
                engine_seed=raw['engine_seed'],scenario=scenario,scenario_hash=digest(scenario),
                protocol='csgo-full-v1',physics_hz=60,decision_hz_average=16,
                projection_version='source_projection_v1',trial=request['trial'],
                source_identity=request['source_identity'],recording_session=request['recording_session'],
                files={name:sha256(directory/name) for name in names},
                quality={'unstable_button_windows':sum(bool(r['unstable_buttons']) for r in labels),
                         'saturated_windows':sum(any(r['saturated']) for r in labels),
                         'expert_windows':sum(any(r['expert_mask']) for r in labels)})
    write_json(directory/'capture.json',meta)
    load_clip(directory)
    return directory


def observation_sequence(directory):
    """Yield chronological local RGB and masks, including real replay context.

    No automatic padding/repeated frames at handoff, no cloud frames, and no
    privileged state in the learner-facing values. Not a training admission API.
    """
    meta,rows=load_clip(directory,verify_frames=False)
    shape=(meta['scenario']['height'],meta['scenario']['width'],3)
    for i,row in enumerate(rows):
        rgb,_=projection(frame_at(directory,i,shape))
        label=derive_window(row)
        yield {'rgb':rgb,'labels':np.asarray(label['labels'],np.float32),
               'expert_mask':np.asarray(label['expert_mask'],bool),'role':row['role'],
               'reset':i==0,'tick':row['start_tick']}


def prepare_prefix(directory, output, *, windows=32):
    """Technical handoff from a recorded native prefix, never a fake model failure."""
    import shutil
    directory, output = Path(directory), Path(output)
    meta,rows=load_clip(directory)
    if type(windows) is not int or not 4 <= windows < len(rows):
        raise ValueError('Prefix needs at least four context windows and a later anchor')
    output.mkdir(parents=True,exist_ok=False)
    files={}
    for index in range(windows-3,windows+1):
        name=f'anchor-{index:06d}.rgb.gz'
        shutil.copyfile(directory/f'frame-{index:06d}.rgb.gz',output/name);files[name]=sha256(output/name)
    payload=dict(schema='valorant-source-prefix-v1',split='train',windows=windows,
                 engine='ca-val-aim-v2.15.0-lab-v3',visual_revision='fixed-step-visuals-v4',
                 protocol='csgo-full-v1',engine_seed=meta['engine_seed'],scenario=meta['scenario'],
                 source_type='technical_native_replay',source_clip_id=meta['clip_id'],
                 source_capture_sha256=sha256(directory/'capture.json'),
                 source_identity=meta['source_identity'],rows=rows[:windows],
                 expected_state=rows[windows]['before'],expected_history=files)
    write_json(output/'prefix.json',payload)
    return output/'prefix.json'


def validate_prefix(path):
    path=Path(path);p=read_json(path)
    if p.get('schema')!='valorant-source-prefix-v1' or p.get('split')!='train' or p.get('source_type') not in ('technical_native_replay','model_rollout_source_plan_v2'):
        raise ValueError('Unverified/old source prefix')
    validate_seed_split('train',p['engine_seed']);validate_scenario(p['scenario'])
    k=p['windows']
    if type(k)is not int or not 4<=k<MAX_WINDOWS or len(p['rows'])!=k:
        raise ValueError('Incomplete full prefix')
    if set(p['expected_history'])!={f'anchor-{i:06d}.rgb.gz' for i in range(k-3,k+1)}:
        raise ValueError('Expected local history anchor incomplete')
    for name,h in p['expected_history'].items():
        f=path.parent/name
        if f.is_symlink() or sha256(f)!=h:raise ValueError('Prefix image identity mismatch')
    for i,r in enumerate(p['rows']):
        if r['index']!=i or r['start_tick']!=boundary(i) or r['end_tick']!=boundary(i+1) or len(r['ticks'])!=boundary(i+1)-boundary(i):
            raise ValueError('Incomplete prefix/action order')
        for j,t in enumerate(r['ticks']):
            if t['tick']!=boundary(i)+j or len(t['keys'])!=7 or any(type(v)is not bool for v in t['keys']):
                raise ValueError('Invalid prefix tick or buttons')
            if not all(isinstance(t[v],(int,float)) and math.isfinite(t[v]) for v in ('requested_yaw','requested_pitch')) or abs(t['requested_yaw'])>360 or abs(t['requested_pitch'])>180:
                raise ValueError('Invalid prefix angle')
    if p['source_type']=='model_rollout_source_plan_v2':
        from .plan_takeover import validate_model_prefix
        validate_model_prefix(p)
    return p


def verify_handoff(prefix_path, directory, *, first_human=False):
    """Separate state mismatch from allowed cross-renderer pixel differences."""
    from PIL import Image
    p=validate_prefix(prefix_path);directory=Path(directory);k=p['windows']
    h=read_json(directory/'handoff.json')
    state=h['state'];shape=(p['scenario']['height'],p['scenario']['width'],3)
    if first_human:
        rows=[json.loads(l) for l in (directory/'steps.jsonl').read_text(encoding='utf-8-sig').splitlines()]
        if len(rows)<=k:raise ValueError('Missing first human window')
        state=rows[k]['before']
    result=state_difference(p['expected_state'],state)
    pictures=[]
    for i in range(k-3,k+1):
        expected=read_raw_frame(Path(prefix_path).parent/f'anchor-{i:06d}.rgb.gz',shape)
        if i==k and not first_human:
            with gzip.open(directory/'handoff.rgb.gz','rb') as f:data=f.read(math.prod(shape)+1)
            if len(data)!=math.prod(shape):raise ValueError('Invalid handoff frame')
            actual=np.frombuffer(data,np.uint8).reshape(shape)
        else:actual=frame_at(directory,i,shape)
        a=np.asarray(Image.fromarray(expected).resize((64,36)),dtype=float)
        b=np.asarray(Image.fromarray(actual).resize((64,36)),dtype=float)
        mae=float(np.abs(a-b).mean()/255)
        pictures.append({'index':i,'coarse_mae':mae,'passed':mae<=.08})
    usable=(result['passed'] and all(v['passed'] for v in pictures) and h['tick']==boundary(k)
            and not any(h['released_keys']) and h['pending_mouse']==[0,0])
    return dict(schema='source-handoff-check-v1',usable=usable,state=result,images=pictures,
                image_tolerance={'downsample':[64,36],'normalized_mae_max':.08,
                    'meaning':'engineering rendering tolerance; state must independently pass'},
                first_human=first_human,prefix_sha256=sha256(prefix_path),learning_updates=0)
