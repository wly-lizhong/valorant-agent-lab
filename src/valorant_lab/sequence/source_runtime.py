"""Full 52-output source policy: distinct from the historical eight-head bridge.

Pinned author implementation a663f4ea7b20aebde884fbfa9d189fa8ba841454.
No OS input calls. All actions target the isolated simulator protocol only.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

X = (-1000,-500,-300,-200,-100,-60,-30,-20,-10,-4,-2,0,2,4,10,20,30,60,100,200,300,500,1000)
Y = (-200,-100,-50,-20,-10,-4,-2,0,2,4,10,20,50,100,200)
DEGREES_PER_UNIT = math.degrees(.00096)
SCHEMA = 'csgo-full-v1'


def boundary(decision):
    if type(decision) is not int or decision<0: raise ValueError('Invalid decision index')
    return decision*60//16


def control_execution_audit(rows, events, expected_yaw):
    """Control-probe metric: accepted RPCs are not proof of executed actions."""
    first={};angles={}
    for e in events:
        k=e['decision'];angles[k]=angles.get(k,0.)+e['requested_yaw']
        if abs(e['requested_yaw'])>0 or any(e['keys']):first.setdefault(k,e['wall'])
    healthy=[r for r in rows if r['phase']=='healthy']
    skipped=sum(max(0,b['decision']-a['decision']-1) for a,b in zip(rows,rows[1:])
                if a['phase']==b['phase']=='healthy')
    late=sum(r['receipt']['disposition']!='accepted' for r in healthy)
    accepted=[r['decision'] for r in healthy if r['receipt']['disposition']=='accepted']
    missing=[k for k in accepted if k not in first]
    partial=[k for k in accepted if k in first and abs(angles.get(k,0.)-expected_yaw)>1e-8]
    return dict(healthy_submissions=len(healthy),healthy_late=late,healthy_skipped_windows=skipped,
        accepted_not_executed=missing,partial_angle_decisions=partial,execution_audit_version=2,
        miss_rate=(late+skipped+len(missing)+len(partial))/max(1,len(healthy)+skipped))


@dataclass(frozen=True)
class SourceAction:
    key_predictions: tuple
    x_index: int
    y_index: int
    buttons: tuple  # w,a,s,d,jump,reload,left; others masked per source defaults
    raw_clicks: tuple
    probabilities: tuple
    value: float
    resets: tuple
    overrides: tuple
    count_inaction: int

    def command(self, *, epoch, decision, observation, episode):
        return dict(schema=SCHEMA,episode=episode,epoch=epoch,decision=decision,observation=observation,
                    start=boundary(decision),end=boundary(decision+1),keys=list(self.buttons),
                    yaw=float(np.clip(X[self.x_index],-300,300))*DEGREES_PER_UNIT,
                    pitch=-Y[self.y_index]*DEGREES_PER_UNIT)


class SourceDecoder:
    """Own MT19937 stream per environment; preserve author random draw ordering."""
    def __init__(self, mode='network_only', seed=12042):
        if mode not in ('author_runtime','network_only'):raise ValueError('Unknown runtime mode')
        self.mode=mode;self.rng=np.random.RandomState(seed);self.inaction=0

    def decode(self, outputs):
        p=np.asarray(outputs,dtype=np.float64)
        if p.shape!=(52,) or not np.isfinite(p).all():raise ValueError('Full finite 52 outputs required')
        if np.any(p[:51]<0) or np.any(p[:51]>1):raise ValueError('Invalid probabilities')
        for v in (p[13:36],p[36:51]):
            if not np.isclose(v.sum(),1,atol=1e-5):raise ValueError('Invalid mouse categorical probabilities')
        keys=np.rint(p[:11]).astype(bool)
        xi=int(np.argmax(p[13:36]));yi=int(np.argmax(p[36:51]))
        self.inaction=self.inaction+1 if not keys[:4].any() and X[xi]==0 and Y[yi]==0 else 0
        # Source draws a right-click sample even though IS_RCLICK masks its execution.
        left=bool(self.rng.rand()<p[11]);right=bool(self.rng.rand()<p[12])
        author=self.mode=='author_runtime';overrides=[];resets=[]
        jump=bool(self.rng.rand()<=p[4]*(5 if author else 1))
        reload=bool(self.rng.rand()<=p[10])
        if author:
            if p[4]>0:overrides.append('expert_jump_multiplier')
            if self.inaction>8:
                xi=int(self.rng.choice(len(X),size=1,p=p[13:36]/p[13:36].sum())[0])
                yi=int(self.rng.choice(len(Y),size=1,p=p[36:51]/p[36:51].sum())[0]);overrides.append('idle_mouse_sample')
            if self.inaction>96:
                xi=int(self.rng.choice(len(X),size=1)[0]);yi=int(self.rng.choice(len(Y),size=1)[0])
                overrides.append('idle_uniform_mouse');resets.append('idle_96')
            if self.rng.rand()>.999:resets.append('random_001')
            if self.inaction>96:
                for k in range(4):
                    if self.rng.rand()<max(p[k],.05):
                        keys[k]=True;overrides.append('idle_wasd');break
        return SourceAction(tuple(bool(x) for x in np.rint(p[:11])),xi,yi,
            tuple(bool(x) for x in keys[:4])+(jump,reload,left),(left,right),tuple(float(x) for x in p[:51]),
            float(p[51]),tuple(resets),tuple(overrides),self.inaction)


class OrderedMemory:
    """One in-flight observation. Epoch invalidation also rejects stale h/c writes."""
    def __init__(self):self.epoch=0;self.reset()
    def reset(self):
        self.epoch+=1;self.state=None;self.last=-1;self.pending=None
    def begin(self, observation):
        if self.pending is not None or observation<=self.last:raise ValueError('Out-of-order or overlapping inference')
        self.pending=(self.epoch,observation);return self.pending,self.state
    def commit(self,ticket,state):
        if ticket!=self.pending or ticket[0]!=self.epoch:return False
        self.state=state;self.last=ticket[1];self.pending=None;return True


def projection(rgb, *, horizontal_fov=103., source_horizontal_fov=90.):
    """Angular centre crop then ONE bilinear resize. Source 90 degrees is an assumption.

    Input must be a real 640x360 or larger raw viewport, never a 256x144 upsample.
    Returns RGB; SourcePolicy performs the BGR conversion and normalization once.
    """
    from PIL import Image
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or rgb.shape[1]<640 or rgb.shape[0]<360:
        raise ValueError('Full raw viewport >=640x360 uint8 RGB required')
    if not (1<horizontal_fov<179 and 1<source_horizontal_fov<179):raise ValueError('Invalid FOV')
    h,w=rgb.shape[:2];scale=math.tan(math.radians(source_horizontal_fov)/2)/math.tan(math.radians(horizontal_fov)/2)
    cw=w*scale*824/1024;ch=w*scale*498/1024
    if cw>w or ch>h:raise ValueError('Source visible crop exceeds actual viewport')
    box=((w-cw)/2,(h-ch)/2,(w+cw)/2,(h+ch)/2)
    # PIL box supports floating sampling bounds without an intermediate rounded crop.
    image=Image.fromarray(rgb).resize((280,150),Image.Resampling.BILINEAR,box=box)
    return np.asarray(image),dict(version='source_projection_v1',source_fov_assumption=source_horizontal_fov,
                                actual_horizontal_fov=horizontal_fov,raw_size=[w,h],crop_box=list(box),output_size=[280,150])
