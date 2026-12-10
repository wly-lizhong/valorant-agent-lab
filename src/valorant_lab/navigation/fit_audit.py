"""Train-only alignment and action diagnostics, never a gameplay score."""
import numpy as np
from ..sequence.contract import TURN_BINS, NOOP


def action_metrics(truth, predicted, previous, expert, valid):
    y=np.asarray(truth)[:,:4];p=np.asarray(predicted)[:,:4]
    prev=np.asarray(previous)[:,:4];mask=np.asarray(expert,bool)&np.asarray(valid,bool)
    if y.shape!=p.shape or prev.shape!=y.shape or mask.shape!=(len(y),):
        raise ValueError('Aligned action arrays required')
    groups={'all':mask,'turn':mask&(y[:,3]!=4),
        'changed':mask&(y!=prev).any(1),
        'stop':mask&(y[:,:2]==0).all(1)&(y[:,3]==4)}
    result={}
    for name,m in groups.items():
        n=int(m.sum());equal=y[m]==p[m]
        result[name]={'n':n,'head_accuracy':equal.mean(0).tolist() if n else [None]*4,
            'joint_accuracy':float(equal.all(1).mean()) if n else None}
    confusion=np.zeros((9,9),np.int64)
    np.add.at(confusion,(y[mask,3],p[mask,3]),1)
    turn=groups['turn'];n=int(turn.sum());bins=np.asarray(TURN_BINS)
    result['yaw_confusion']=confusion.tolist()
    result['turn'].update(direction_accuracy=float((np.sign(y[turn,3]-4)==np.sign(p[turn,3]-4)).mean()) if n else None,
        missed_zero=int((p[turn,3]==4).sum()),
        absolute_degree_error=float(np.abs(bins[y[turn,3]]-bins[p[turn,3]]).mean()) if n else None)
    result['false_turns']=int((mask&(y[:,3]==4)&(p[:,3]!=4)).sum())
    actual_stop=(y[:,:2]==0).all(1)&(y[:,3]==4)
    predicted_stop=(p[:,:2]==0).all(1)&(p[:,3]==4)
    tp=int((mask&actual_stop&predicted_stop).sum())
    fp=int((mask&~actual_stop&predicted_stop).sum());fn=int((mask&actual_stop&~predicted_stop).sum())
    result['stop_detection']={'tp':tp,'fp':fp,'fn':fn,'f1':2*tp/max(1,2*tp+fp+fn)}
    return result


def audit_execution(data, actors, diagnostics):
    """Compare pre-action public records to *executed* windows.

    Old diagnostics retained only the last goal segment. Align that suffix
    explicitly; never invent the missing earlier truth. Tick records repeat the
    window's command category; physical turn is checked once per whole window.
    """
    n=len(data['actions'])
    if len(actors)!=n:raise ValueError('Missing full actor prefix')
    episode=None;last_tick=None
    for i,row in enumerate(actors):
        for key,expected in [('frame',data['frame_id'][i]),('goal_revision',data['goal_revision'][i])]:
            if row[key]!=expected:raise ValueError(f'{key} alignment mismatch at {i}')
        for key,array in [('action','actions'),('actual_previous_action','previous_actions')]:
            if not np.array_equal(row[key],data[array][i]):raise ValueError(f'{key} mismatch at {i}')
        pose=row['pose']
        if abs(pose['capture_time']-data['capture_time'][i])>1e-8 or pose['frame_id']!=row['frame']:
            raise ValueError(f'Observation timestamp/frame mismatch at {i}')
        if not np.allclose([pose[k] for k in ('x','z','yaw','confidence','yaw_confidence')],data['public_pose'][i],atol=1e-6):
            raise ValueError(f'Public pose alignment mismatch at {i}')
        ex=row['execution'];ticks=ex['ticks']
        if ex['schema']!='navigation-lockstep-execution-v1' or ex['physics_hz']!=60:
            raise ValueError('Wrong execution protocol')
        if episode is None:episode=ex['episode_id']
        if ex['episode_id']!=episode or (last_tick is not None and ex['from_tick']!=last_tick):
            raise ValueError('Execution generation/gap mismatch')
        if ex['to_tick']-ex['from_tick']!=3 or len(ticks)!=3:raise ValueError('Partial window in labels')
        for j,tick in enumerate(ticks):
            if tick['tick']!=ex['from_tick']+j or not np.array_equal(tick['action'],data['actions'][i]):
                raise ValueError(f'Executed category mismatch at {i}')
        last_tick=ex['to_tick']
    if not 0<len(diagnostics)<=n:raise ValueError('Invalid truth suffix')
    offset=n-len(diagnostics);errors=[];pixel_errors=[]
    for j,row in enumerate(diagnostics):
        i=offset+j
        if not np.array_equal(row['action'],data['actions'][i]):raise ValueError('Truth suffix action mismatch')
        if j:
            delta=(row['yaw']-diagnostics[j-1]['yaw']+180)%360-180
            errors.append(delta-TURN_BINS[int(data['actions'][i,3])])
        if i+1<n:
            delta=(data['public_pose'][i+1,2]-data['public_pose'][i,2]+180)%360-180
            pixel_errors.append(delta-TURN_BINS[int(data['actions'][i,3])])
    def summary(values):
        a=np.abs(values)
        return {'n':len(a),'p50':float(np.percentile(a,50)) if len(a) else None,
            'p95':float(np.percentile(a,95)) if len(a) else None,'max':float(max(a)) if len(a) else None}
    return {'frames':n,'execution_ticks':3*n,'truth_suffix_offset':offset,
        'truth_yaw_error_degrees':summary(errors),'pixel_yaw_error_degrees':summary(pixel_errors),
        'truth_missing_prefix_frames':offset}


def tiny_fit_gate(metrics):
    """Frozen train-only diagnostic gate; never an independent capability gate."""
    return (metrics['all']['joint_accuracy']>=.98 and metrics['turn']['n']>0
        and metrics['turn']['head_accuracy'][3]>=.95
        and metrics['turn']['direction_accuracy']>=.95
        and metrics['stop_detection']['f1']>=.95
        and metrics['changed']['joint_accuracy']>=.90)
