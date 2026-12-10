"""Public-pixel follower A and common goal features for learned controller B."""
from collections import deque
import math
import numpy as np
from .observation import NOOP, ObservationOrder, navigation_action
from ..sequence.contract import TURN_BINS
from .stall import VisibleStall


def wrap(degrees):return (degrees+180)%360-180


def discrete_turn(error,gain=1.):
    if not math.isfinite(gain) or not 0<gain<=1:
        raise ValueError('Navigation turn gain must be finite and in (0,1]')
    if abs(error)<1.2:return 4
    angle=float(np.clip(error*gain,-12,12))
    return int(np.argmin(np.abs(np.asarray(TURN_BINS)-angle)))


def goal_features(pose,waypoint,goal,remaining,confidence,stop):
    delta=np.asarray(waypoint)-[pose.x,pose.z]; final=np.asarray(goal)-[pose.x,pose.z]
    angle=math.radians(pose.yaw); forward=np.array([math.sin(angle),-math.cos(angle)])
    right=np.array([math.cos(angle),math.sin(angle)])
    d=float(np.linalg.norm(delta));bearing=math.degrees(math.atan2(delta[0],-delta[1]))
    error=math.radians(wrap(bearing-pose.yaw))
    return np.array([delta@forward/10,delta@right/10,d/10,math.sin(error),math.cos(error),
        final@forward/50,final@right/50,np.linalg.norm(final)/50,remaining/50,
        confidence,float(stop),1.],np.float32)


class VisualFollower:
    def __init__(self,localizer,graph,*,shared_recovery=True):
        self.localizer,self.graph=localizer,graph;self.order=ObservationOrder()
        self.turn_gain=float(graph.data.get('turn_gain',1.))
        discrete_turn(0,self.turn_gain)
        if graph.data['version'] in ('lotus-a-corridors-v3','lotus-ab-ground-v4','lotus-a-shortcuts-v5'):
            self.localizer.static_region=graph.visible_region or graph.static
            self.localizer.static_layer=graph.layer
        self.episode=None;self.goal=None;self.generation=0;self.path=[];self.state='idle'
        self.reason='';self.history=deque(maxlen=31);self.last_rgb=None;self.invalid=0
        self.stable=0;self.recoveries=0;self.recovery_left=0;self.recovery_total=0.
        self.stall=VisibleStall();self.shared_recovery=shared_recovery
        self.recovery_reason='';self.recovery_events=[]

    def set_goal(self,target):
        if target not in self.graph.targets():raise ValueError('Unknown destination')
        self.goal=target;self.generation+=1;self.path=[];self.state='planning'
        self.history.clear();self.stable=0;self.recovery_left=0;self.reason=''
        self.stall.clear();self.recoveries=0;self.recovery_total=0.;self.recovery_events=[]

    def cancel(self):
        self.generation+=1;self.path=[];self.state='cancelled';self.goal=None
        self.history.clear();self.recovery_left=0
        self.stall.clear()
        return NOOP

    def pause(self):
        self.state='paused';self.recovery_left=0;self.history.clear();self.stall.clear();return NOOP

    def resume(self):
        if self.goal is None:raise ValueError('No active goal')
        self.state='planning';self.path=[];self.history.clear()
        self.stall.clear()

    def _begin_recovery(self,reason):
        if not self.shared_recovery or not reason:return False
        if self.recoveries>=self.graph.data['max_recoveries'] or self.recovery_total>=6:
            self.state='failed';self.reason='bounded_recovery_exhausted';return True
        self.recoveries+=1;self.recovery_left=.9;self.recovery_reason=reason
        self.recovery_events.append({'attempt':self.recoveries,'reason':reason})
        self.path=[];self.history.clear();self.stall.clear();self.state='relocalize_before_recovery'
        return True

    def _recover(self,p,pose,rule,dt):
        self.recovery_left=max(0.,self.recovery_left-dt);self.recovery_total+=dt
        self.state='recovery';action=rule
        if self.recovery_reason=='wall_contact' and self.recovery_left>.3:
            # Conservative static clearance; never move using engine contacts.
            yaw=math.radians(pose.yaw)
            direction=(-np.array([math.sin(yaw),-math.cos(yaw)]) if self.recovery_left>.6
                       else -np.array([math.cos(yaw),math.sin(yaw)]))
            if self.graph.attachment_clear(p,p+direction*.25):
                action=(2,0,1,4,4,0,0,0) if self.recovery_left>.6 else (0,1,1,4,4,0,0,0)
            else:action=NOOP
        if not self.recovery_left:
            self.path=[];self.history.clear();self.stall.clear()
        return action

    def decide(self,obs):
        self.order.accept(obs)
        if self.episode!=obs.episode_id:
            self.episode=obs.episode_id;self.path=[];self.history.clear();self.last_rgb=None
            self.stable=self.invalid=self.recoveries=0;self.recovery_total=0.;self.recovery_left=0
            self.stall.clear();self.recovery_events=[]
        if self.state in ('idle','cancelled','paused','failed','arrived'):return NOOP,{'state':self.state}
        pose,match=self.localizer.locate(obs)
        info={'pose':pose,'match':match,'state':self.state,'goal_generation':self.generation}
        if not pose.valid:
            self.invalid+=1
            if self.invalid*obs.dt>1.:self.state='failed';self.reason=pose.reason
            return NOOP,{**info,'state':self.state,'reason':pose.reason}
        self.invalid=0;p=np.array([pose.x,pose.z]);goal=self.graph.nodes[self.goal]
        # RGB supplies an independent local visible-motion signal (excluding HUD).
        rgb=obs.rgb[65:130,75:250].astype(np.float32)
        visible_motion=float(np.abs(rgb-self.last_rgb).mean()) if self.last_rgb is not None else 0.
        self.last_rgb=rgb
        actual=obs.execution_actions or (obs.previous_action,)
        moved_input=any(a[0]!=0 or a[1]!=0 for a in actual)
        looked_input=any(a[3]!=4 for a in actual)
        self.history.append((p.copy(),(moved_input,looked_input),visible_motion))
        try:
            if not self.path:self.path,self.route_names=self.graph.route(pose,self.goal);self.path=self.path[1:] or [goal]
        except ValueError as error:
            self.state='failed';self.reason=str(error);return NOOP,{**info,'state':self.state,'reason':self.reason}
        distance=float(np.linalg.norm(goal-p));stop_radius=self.graph.data['controller_stop_radius']
        if distance<=stop_radius:
            # Releasing a key is not yet being stationary: braking can continue.
            # Require visible stationarity, not the old 12cm-per-window allowance.
            still=(len(self.history)>=2 and np.linalg.norm(p-self.history[-2][0])<.015
                   and visible_motion<1. and not looked_input)
            # A missed image cannot certify that an entire observation gap was
            # stationary. Count seconds only across consecutive normal windows.
            self.stable=self.stable+obs.dt if still and not moved_input and obs.dt<=.050001 else 0.
            self.state='arrived' if self.stable+1e-8>=self.graph.data['stable_seconds'] else 'parking'
            if self.state!='arrived':
                problem=self.stall.update(p,pose.yaw,distance,0,moved_input,looked_input,visible_motion,obs.dt)
                if self.recovery_left:
                    self._recover(p,pose,NOOP,obs.dt);self.state='recovery_parking'
                elif self._begin_recovery(problem):pass
            return NOOP,{**info,'state':self.state,'distance_estimate':distance,'visible_motion':visible_motion,
                         'recovery_count':self.recoveries,'recovery_seconds':self.recovery_total,
                         'features':goal_features(pose,goal,goal,0,pose.confidence,True)}
        self.stable=0
        # A newly generated tight corner must not be cut half a metre early.
        # The historic v1/v2 experiment retains its frozen controller semantics.
        corner_radius=.15 if self.graph.data['version'] in ('lotus-a-corridors-v3','lotus-ab-ground-v4','lotus-a-shortcuts-v5') else .50
        while len(self.path)>1 and np.linalg.norm(p-self.path[0])<corner_radius:self.path.pop(0)
        waypoint=self.path[0];delta=waypoint-p;d=float(np.linalg.norm(delta))
        bearing=math.degrees(math.atan2(delta[0],-delta[1]));error=wrap(bearing-pose.yaw)
        turn=discrete_turn(error,self.turn_gain)
        # Stop turning large angles before moving. No synthetic transform or truth feedback.
        moving=int(abs(error)<20);walk=int(distance<1.5 or (len(self.path)>1 and d<1.1))
        action=(moving,0,walk,turn,4,0,0,0);self.state='following'
        remaining=sum(float(np.linalg.norm(a-b)) for a,b in zip([p,*self.path],self.path))
        if self.recovery_left:
            action=self._recover(p,pose,action,obs.dt)
        else:
            problem=self.stall.update(p,pose.yaw,remaining,error,moved_input,looked_input,visible_motion,obs.dt)
            if self._begin_recovery(problem):action=NOOP
        return navigation_action(action),{**info,'state':self.state,'reason':self.reason,
            'distance_estimate':distance,'heading_error':error,'visible_motion':visible_motion,
            'recovery_count':self.recoveries,'recovery_seconds':self.recovery_total,
            'recovery_reason':self.recovery_reason,'recovery_version':self.stall.version,
            'features':goal_features(pose,waypoint,goal,remaining,pose.confidence,False)}
