"""Versioned future-window motor plans; no Torch and no privileged observations."""
import copy
import math
import numpy as np
from .source_runtime import X,Y,DEGREES_PER_UNIT,boundary,SourceDecoder

SCHEMA='source-plan-v2'
LABEL_VERSION='source-plan-labels-v2'
KEY_COLUMNS=(0,1,2,3,4,10,11)
AXES=(np.clip(np.asarray(X,float),-300,300)*DEGREES_PER_UNIT,
      -np.asarray(Y,float)*DEGREES_PER_UNIT)
LIMITS=(300*DEGREES_PER_UNIT,200*DEGREES_PER_UNIT)
CANONICAL=(np.flatnonzero(np.abs(X)<=np.asarray(300)),np.arange(len(Y)))


def radii(axis):
    values=AXES[axis];unique=np.unique(values);result=[]
    for value in values:
        gaps=np.abs(unique-value);gaps=gaps[gaps>0]
        below=unique[unique<value];above=unique[unique>value]
        adjacent=([value-below[-1]] if len(below) else [])+([above[0]-value] if len(above) else [])
        result.append(max(adjacent)/2)
    return np.asarray(result)


RADII=(radii(0),radii(1))


def encode_angle(value,axis):
    if not math.isfinite(value):raise ValueError('Nonfinite requested angle')
    indices=CANONICAL[axis];i=int(indices[np.argmin(np.abs(AXES[axis][indices]-value))])
    residual=(value-AXES[axis][i])/RADII[axis][i]
    return i,float(np.clip(residual,-1,1)),bool(abs(value)<=LIMITS[axis]+1e-10)


def decode_angle(index,residual,axis):
    if type(index)is not int or not 0<=index<len(AXES[axis]) or not math.isfinite(residual) or abs(residual)>1+1e-7:
        raise ValueError('Invalid class/residual')
    return float(np.clip(AXES[axis][index]+residual*RADII[axis][index],-LIMITS[axis],LIMITS[axis]))


def soft_angle(value,axis):
    """Offline alternative only. Decoder refuses non-adjacent/multimodal labels."""
    indices=CANONICAL[axis];order=indices[np.argsort(AXES[axis][indices])];v=AXES[axis][order]
    if not math.isfinite(value) or value<v[0] or value>v[-1]:raise ValueError('Out of soft-label range')
    p=np.zeros(len(AXES[axis]));j=int(np.searchsorted(v,value))
    if j==0:p[order[0]]=1
    elif j==len(v):p[order[-1]]=1
    else:
        weight=(value-v[j-1])/(v[j]-v[j-1]);p[order[j-1]]=1-weight;p[order[j]]=weight
    return p


def decode_adjacent_soft(p,axis):
    p=np.asarray(p,float);values=AXES[axis]
    if p.shape!=values.shape or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1):raise ValueError('Invalid soft label')
    nonzero=np.flatnonzero(p>1e-8);unique=np.unique(values)
    if len(nonzero)>2:raise ValueError('Broad distribution is not an adjacent target')
    if len(nonzero)==2:
        ends=np.sort(values[nonzero])
        if np.any((unique>ends[0])&(unique<ends[1])):raise ValueError('Multimodal actions must not be averaged')
    return float(np.dot(p,values))


def derive_plan(row):
    n=boundary(row['index']+1)-boundary(row['index'])
    if len(row['ticks'])!=n or n not in (3,4):raise ValueError('Complete native window required')
    keys=np.zeros((4,7),bool);mask=np.zeros((4,7),bool)
    for j,tick in enumerate(row['ticks']):
        if len(tick['keys'])!=7:raise ValueError('Seven physical keys required')
        keys[j]=tick['keys'];mask[j]=True
        for k in range(7):
            edges={e['pressed'] for e in tick.get('input_events',[]) if e.get('kind')=='key' and e.get('key')==k}
            if edges=={True,False}:mask[j,k]=False
    angles=[sum(float(t[name]) for t in row['ticks']) for name in ('requested_yaw','requested_pitch')]
    codes=[encode_angle(value,a) for a,value in enumerate(angles)]
    expert=row['role']!='replay_context'
    return dict(version=LABEL_VERSION,target_window=row['index'],valid=[j<n for j in range(4)],
        keys=keys.tolist(),key_mask=(mask & expert).tolist(),classes=[v[0] for v in codes],
        residuals=[v[1] for v in codes],angle_mask=[v[2] and expert for v in codes],
        requested_angles=angles,saturated=[not v[2] for v in codes],role=row['role'])


def supervised_pair(observation,target):
    """Explicit one-window forecast. Context never supplies an expert action."""
    return (target['index']==observation['index']+1 and target['role']!='replay_context'
            and observation.get('episode')==target.get('episode')
            and observation.get('control_generation')==target.get('control_generation'))


def command_from_label(label,frame):
    """Oracle encoding QA ONLY. Never called by the model runtime."""
    d=int(frame['observation']);target=d+1
    if label['version']!=LABEL_VERSION or label['target_window']!=target:raise ValueError('Forecast alignment mismatch')
    return dict(schema=SCHEMA,episode=frame['episode'],epoch=frame['epoch'],observation=d,decision=d,
        start=boundary(target),end=boundary(target+1),valid=label['valid'],keys=label['keys'],
        yaw=decode_angle(label['classes'][0],label['residuals'][0],0),
        pitch=decode_angle(label['classes'][1],label['residuals'][1],1))


class PlanDecoder:
    def __init__(self,seed=12042):self.original=SourceDecoder('network_only',seed)

    def decode(self,outputs,residuals,key_offsets,frame):
        p=np.asarray(outputs,float);r=np.asarray(residuals,float);offset=np.asarray(key_offsets,float)
        if r.shape!=(38,) or offset.shape!=(4,7) or not np.isfinite(r).all() or not np.isfinite(offset).all():raise ValueError('Invalid motor head output')
        # Same random draws as the unmodified original; one draw per key shared
        # across subslots preserves temporal coherence and exact zero-head behavior.
        rng=np.random.RandomState();rng.set_state(copy.deepcopy(self.original.rng.get_state()))
        left=rng.rand();rng.rand();jump=rng.rand();reload=rng.rand()
        base=self.original.decode(p)
        q=np.clip(p[list(KEY_COLUMNS)],1e-7,1-1e-7)
        logits=np.log(q/(1-q))[None,:]+offset
        prob=1/(1+np.exp(-np.clip(logits,-80,80)))
        keys=np.zeros((4,7),bool);keys[:,:4]=prob[:,:4]>.5
        keys[:,4]=prob[:,4]>=jump;keys[:,5]=prob[:,5]>reload;keys[:,6]=prob[:,6]>left
        # Exact source 0/1 probabilities and zero initialization, including ties.
        for k in range(7):
            if np.all(offset[:,k]==0):keys[:,k]=base.buttons[k]
        d=int(frame['observation']);n=boundary(d+2)-boundary(d+1);keys[n:]=False
        return dict(schema=SCHEMA,episode=frame['episode'],epoch=frame['epoch'],observation=d,decision=d,
            start=boundary(d+1),end=boundary(d+2),valid=[j<n for j in range(4)],keys=keys.tolist(),
            yaw=decode_angle(base.x_index,float(r[base.x_index]),0),
            pitch=decode_angle(base.y_index,float(r[23+base.y_index]),1))
