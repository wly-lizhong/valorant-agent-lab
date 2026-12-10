"""Opt-in OFFLINE teacher: return along a short, actually observed approach.

This is not an actor safety wrapper. It does not widen the map's free mask,
accept simulator pose, or turn an unsuccessful recovery into expert labels.
The caller must verify the complete replay and successful suffix independently.
"""
import math
import numpy as np
from .controller import discrete_turn,wrap
from .continuous_teacher import ContinuousTeacher
from .observation import NOOP,ObservationOrder


def observed_return_plan(history,grid):
    rows=history[-61:]
    if len(rows)<2 or any(not r['pose']['valid'] for r in rows):
        raise ValueError('Return requires consecutive valid public history')
    frames=np.array([r['pose']['frame_id'] for r in rows])
    points=np.array([[r['pose']['x'],r['pose']['z']] for r in rows],float)
    if not np.isfinite(points).all() or np.any(np.diff(frames)<=0):
        raise ValueError('Invalid observed return history identity')
    if np.any(np.linalg.norm(np.diff(points,axis=0),axis=1)>.4):
        raise ValueError('Observed return contains an unsupported position jump')
    for i in range(len(points)-2,-1,-1):
        target=points[i];vector=points[-1]-target;distance=float(np.linalg.norm(vector))
        if distance>1.5:break
        if distance<.3 or not grid.contains(target):continue
        segment=points[i:];projection=np.clip((segment-target)@vector/(vector@vector),0,1)
        error=float(np.max(np.linalg.norm(segment-(target+projection[:,None]*vector),axis=1)))
        if error>.08:continue
        return dict(version='observed-history-return-v1',start=points[-1].tolist(),target=target.tolist(),
            source_frame=int(frames[i]),last_frame=int(frames[-1]),distance_metres=distance,
            observed_line_error_metres=error,max_seconds=3.,max_line_departure_metres=.2,
            completion_radius_metres=.12)
    raise ValueError('No short observed return to conservative supported ground')


class ObservedReturnTeacher:
    """Only used after a verified train prefix; all movement is actually executed."""
    def __init__(self,localizer,graph,goal,history,*,continuous_handoff=False,supported_entry=False):
        self.localizer=localizer;self.graph=graph;self.goal=goal
        if supported_entry and not continuous_handoff:
            raise ValueError('Supported entry requires the explicit continuous teacher')
        last=history[-1]['pose'] if history else {}
        direct=(supported_entry and last.get('valid') and
                np.isfinite([last['x'],last['z']]).all() and graph.static.contains([last['x'],last['z']]))
        self.plan=(dict(version='observed-history-return-v3',entry='already-supported',
            start=[last['x'],last['z']],last_frame=last['frame_id']) if direct
            else observed_return_plan(history,graph.static))
        self.order=ObservationOrder();self.state='observed_return';self.reason=''
        self.elapsed=0.;self.delegate=None;self.return_completed=False
        self.initial_checked=False;self.steps=0
        self.continuous_handoff=bool(continuous_handoff)
        self.supported_entry=bool(direct)

    @property
    def recoveries(self):return 0 if self.delegate is None else self.delegate.recoveries

    def report(self):
        return dict(plan=self.plan,seconds=self.elapsed,steps=self.steps,
            completed=self.return_completed,interventions=0 if self.supported_entry else 1,
            continuous_handoff=self.continuous_handoff,supported_entry=self.supported_entry)

    def _delegate_decide(self,obs):
        if self.delegate is None:
            self.delegate=ContinuousTeacher(self.localizer,self.graph,self.goal,
                preserve_localization_region=True)
        action,info=self.delegate.decide(obs)
        self.state=self.delegate.state;self.reason=self.delegate.reason
        return action,info

    def decide(self,obs):
        self.order.accept(obs)
        if self.return_completed:
            return self._delegate_decide(obs)
        pose,match=self.localizer.locate(obs);info=dict(pose=pose,match=match)
        self.elapsed+=obs.dt;self.steps+=1
        def fail(reason):
            self.state='failed';self.reason=reason
            return NOOP,{**info,'state':self.state,'reason':reason}
        if not pose.valid:return fail('observed_return_localization_invalid')
        p=np.array([pose.x,pose.z]);start=np.array(self.plan['start'])
        if not self.initial_checked:
            if np.linalg.norm(p-start)>.15:return fail('observed_return_handoff_drift')
            self.initial_checked=True
        if self.supported_entry:
            if not self.graph.static.contains(p):return fail('supported_entry_changed_before_handoff')
            self.return_completed=True
            return self._delegate_decide(obs)
        target=np.array(self.plan['target'])
        vector=start-target;projection=np.clip((p-target)@vector/(vector@vector),0,1)
        if np.linalg.norm(p-(target+projection*vector))>self.plan['max_line_departure_metres']:
            return fail('observed_return_left_observed_corridor')
        if self.elapsed>self.plan['max_seconds']+1e-8:return fail('observed_return_time_limit')
        if np.linalg.norm(target-p)<=self.plan['completion_radius_metres'] and self.graph.static.contains(p):
            self.return_completed=True;self.state='observed_return_complete'
            if self.continuous_handoff:return self._delegate_decide(obs)
            return NOOP,{**info,'state':self.state}
        delta=target-p;error=wrap(math.degrees(math.atan2(delta[0],-delta[1]))-pose.yaw)
        # Back-step along the observed approach instead of an unnecessary 180deg
        # spin. The movement head already defines forward=1 and backward=2.
        direction=2 if abs(error)>100 else 1
        if direction==2:error=wrap(error-180)
        movement=direction if abs(error)<15 else 0
        action=(movement,0,1,discrete_turn(error),4,0,0,0)
        self.state='observed_return'
        return action,{**info,'state':self.state,'heading_error':error}
