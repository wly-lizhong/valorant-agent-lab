"""Select/verify real train failure prefixes; diagnostics are not actor inputs."""
import numpy as np
import re
from .observation import NOOP


def correction_id(source_id, reason, namespace=None):
    """Keep prior dataset IDs stable; new aggregation rounds never collide."""
    pieces=[source_id,reason] if namespace is None else [namespace,source_id,reason]
    if any(not isinstance(p,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',p) for p in pieces):
        raise ValueError('Unsafe correction identity')
    return 'correction-'+'-'.join(pieces)


def correction_cuts(case, actors, original_teacher):
    if case['split']!='train':raise ValueError('Only train source corrections are eligible')
    first=next((i for i,(a,t) in enumerate(zip(actors,original_teacher)) if a['action']!=t['action']),None)
    cuts=[]
    if first is not None and first+4<len(actors):cuts.append(('early-divergence',first+4))
    idle=0
    for i,row in enumerate(actors):
        p=row['pose'];g=row['goal'];distance=np.hypot(p['x']-g['x'],p['z']-g['z'])
        eligible=(p['valid'] and row['phase']==2 and tuple(row['action'])==NOOP and distance>.5)
        idle=idle+1 if eligible else 0
        if idle>=10 and i+1<len(actors):
            cuts.append(('premature-stop',i+1));break
    return [(reason,cut) for reason,cut in cuts if actors[cut]['pose']['valid']]


def select_premature_cuts(cuts, result, *, include_long_stall=False):
    """No synthetic waits: only a real failed/explicitly over-stalled rollout."""
    failed = not result['strict_success']
    over_stalled = (include_long_stall and
                   result['longest_no_displacement_seconds'] > 3.)
    return [x for x in cuts if x[0] == 'premature-stop'] if failed or over_stalled else []


def recoverable_stall_cuts(case, actors):
    """Offline selection from real TRAIN control, never a runtime recovery rule.

    Keep the first genuine NOOP or a one-second cluster with <=12cm visible
    excursion despite >=10 executed movement windows. Legitimate turning,
    goal changes, handoff, parking and invalid localization do not qualify.
    """
    if case['split'] != 'train':raise ValueError('Only train source corrections are eligible')
    cuts = [(reason, cut) for reason, cut in correction_cuts(case, actors, [])
            if actors[cut]['phase'] == 2 and all(
                a['goal'] == actors[cut]['goal'] for a in actors[cut-10:cut])]
    for end in range(20, len(actors)):
        window = actors[end-20:end]
        if any(not a['pose']['valid'] or a['phase'] != 2 for a in window):continue
        if not actors[end]['pose']['valid'] or actors[end]['phase'] != 2:continue
        goal = window[0]['goal']
        if actors[end]['goal'] != goal or any(a['goal'] != goal for a in window):continue
        points = np.array([[a['pose']['x'], a['pose']['z']] for a in window])
        if np.min(np.linalg.norm(points-[goal['x'], goal['z']], axis=1)) <= .8:continue
        if sum(bool(a['action'][0] or a['action'][1]) for a in window) < 10:continue
        if float(np.max(np.linalg.norm(points[:, None]-points[None, :], axis=-1))) > .12:continue
        cuts.append(('blocked-motion', end));break
    return sorted(cuts, key=lambda x:x[1])[:1]


def oscillation_recovery_cuts(case, actors):
    """Offline TRAIN selection: first genuine stall or stationary turn loop.

    A legitimate one-direction turn is not a loop. No scorer truth, future
    teacher answer or location ID is used to select the recoverable cut.
    """
    if case['split'] != 'train':raise ValueError('Only train source corrections are eligible')
    cuts = recoverable_stall_cuts(case, actors)
    yaw_steps = (-12., -4., -1., -.25, 0., .25, 1., 4., 12.)
    for end in range(20, len(actors)):
        window = actors[end-20:end+1]
        goal = window[0]['goal']
        if any(not a['pose']['valid'] or a['phase'] != 2 or a['goal'] != goal
               or a.get('owner', 'navigation') != 'navigation' for a in window):continue
        points = np.array([[a['pose']['x'], a['pose']['z']] for a in window])
        if np.min(np.linalg.norm(points-[goal['x'], goal['z']], axis=1)) <= .5:continue
        if float(np.max(np.linalg.norm(points[:, None]-points[None, :], axis=-1))) > .12:continue
        turns = [yaw_steps[a['action'][3]] for a in window[:-1]]
        signs = [np.sign(t) for t in turns if t]
        reversals = sum(x != y for x, y in zip(signs, signs[1:]))
        if reversals >= 6 and sum(abs(t) for t in turns) >= 60.:
            cuts.append(('stationary-turn-loop', end));break
    return sorted(cuts, key=lambda x:x[1])[:1]


def verify_context_region(contexts, requested_sha):
    """Replay must use the same public localization validity contract."""
    if contexts.get('localization_region_sha256') != requested_sha:
        raise ValueError('Source and replay localization region differ')
    if requested_sha is not None and not re.fullmatch(r'[0-9a-f]{64}', requested_sha):
        raise ValueError('Malformed localization region identity')


def atomic_teacher_handoff(obs, source, cut, response):
    """Zero-tick owner switch ONLY for synchronous offline teacher collection.

    No action or frame is fabricated. The previous window was fully acknowledged;
    the teacher supplies the next complete button/relative-turn command. Human or
    asynchronous takeover must retain its separate release/cancel protocol.
    """
    if cut<1 or cut>=len(source['actions']):raise ValueError('A real executed prefix is required')
    expected=tuple(int(v) for v in source['actions'][cut-1])
    record=response.get('nav_execution',{});events=record.get('ticks',[])
    if (obs.previous_action!=expected or tuple(source['previous_actions'][cut])!=expected
            or record.get('schema')!='navigation-lockstep-execution-v1'
            or record.get('physics_hz')!=60 or record.get('episode_id')!=obs.episode_id
            or record.get('to_tick',0)-record.get('from_tick',0)!=3
            or [e['tick'] for e in events]!=list(range(record.get('from_tick',0),record.get('to_tick',0)))
            or len(events)!=3 or any(tuple(e['action'])!=expected for e in events)):
        raise ValueError('Atomic teacher handoff requires a fully acknowledged actual prefix')
    return dict(schema='offline-lockstep-owner-switch-v1',frame_id=obs.frame_id,
        capture_time=obs.capture_time,episode_id=obs.episode_id,at_tick=record['to_tick'],
        executed_ticks=0,previous_action=list(expected),expert_label=False)


def post_backward_cuts(case,actors):
    """First actual retreat-to-travel boundary, for failed TRAIN collection.

    This offline selector does not tell the policy when to recover. The caller
    additionally requires a failed source result and verifies full replay.
    """
    if case['split']!='train':raise ValueError('Only train source corrections are eligible')
    for end in range(3,len(actors)):
        if actors[end]['action'][0]==2:continue
        start=end-1
        while start>=0 and actors[start]['action'][0]==2:start-=1
        start+=1
        if end-start<3:continue
        window=actors[start:end+1];goal=window[0]['goal']
        if any(a['phase']!=2 or not a['pose']['valid'] or a['goal']!=goal for a in window):continue
        if any(a['actual_previous_action']!=b['action'] for a,b in zip(window[1:],window)):
            raise ValueError('Post-backward cut lacks aligned executed action history')
        points=np.asarray([[a['pose']['x'],a['pose']['z']] for a in window])
        distance=float(np.linalg.norm(points[-1]-points[0]))
        if not .15<=distance<=1.5:continue
        if np.min(np.linalg.norm(points-[goal['x'],goal['z']],axis=1))<=.8:continue
        return [('post-backward-return',end)]
    return []


def validate_region_capture(*,has_region,has_model,collect,record_context,split):
    if record_context and (not has_model or not collect or split!='train'):
        raise ValueError('Explicit policy context recording requires train model collection')
    if has_region and (not has_model or (collect and not record_context)):
        raise ValueError('Region candidate only permits model evaluation or explicit unsupervised train context')


def replay_difference(obs, pose, source, index, *, actual_truth=None, source_truth=None):
    """Same frozen Linux renderer; thresholds are replay gates, not success radii."""
    expected=source['public_pose'][index]
    position=float(np.linalg.norm(np.array([pose.x,pose.z])-expected[:2]))
    yaw=float(abs((pose.yaw-expected[2]+180)%360-180))
    rgb=float(np.abs(obs.rgb.astype(np.float32)-source['rgb'][index]).mean())
    minimap=float(np.abs(obs.minimap.astype(np.float32)-source['minimap'][index]).mean())
    r=dict(position_metres=position,yaw_degrees=yaw,rgb_mean_absolute=rgb,minimap_mean_absolute=minimap)
    ok=pose.valid and position<=.10 and yaw<=1. and rgb<=2. and minimap<=1.
    if actual_truth is not None and source_truth is not None:
        d=float(np.linalg.norm(np.asarray(actual_truth['position'])-source_truth['position']))
        angle=float(abs((actual_truth['yaw']-source_truth['yaw']+180)%360-180))
        r.update(truth_position_metres=d,truth_yaw_degrees=angle);ok=ok and d<=.01 and angle<=.01
    r['passed']=bool(ok);return r
