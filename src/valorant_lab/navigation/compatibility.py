"""Explicit paced LOCKSTEP local preview, never a realtime or BC certificate.

Uses the unchanged 3x60Hz executed-tick protocol. Slow renders slow wall playback;
never catch up, falsify command deadlines, or change metres/simulation-second.
"""
from pathlib import Path
from dataclasses import asdict
import copy,json,time
import numpy as np
from .controller import VisualFollower
from .localization import MinimapLocalizer
from .observation import NOOP,public_from_response,lockstep_execution
from .scoring import NavigationScore


class CompatibilitySession:
    def __init__(self,env,graph,root,goal,*,seed=627107,spawn=None,yaw=0,record=False):
        self.env=env;self.graph=graph;self.record=record;self.frames=[];self.rows=[];self.controls=[];self.legs=[]
        self.response=env.client.call('reset',seed=seed,nav_spawn=spawn or graph.data['nodes']['a_root']['point'],nav_yaw=yaw)
        self.previous=NOOP;self.actor=VisualFollower(MinimapLocalizer(Path(root)/'nav-assets/lotus.png'),graph)
        self.goal=goal;self.actor.set_goal(goal);self._score();self.cycle=[];self.paused=False;self.closed=False
        self.began=time.perf_counter();self.active_seconds=0.;self.samples=0;self.leg_samples=0

    def _score(self):
        self.score=NavigationScore(self.graph.data['nodes'][self.goal]['point'],self.graph.data['arrival_radius'])

    def _step(self,action,state):
        before=self.response
        self.response=self.env.client.call('step',action=list(action))
        self.previous=lockstep_execution(self.response,before,action)
        self.score.add(self.response['info'],self.previous,state)
        return self.response['nav_execution']

    def _settle_leg(self,reason):
        result=self.score.result(self.actor.state=='arrived',reason)
        result.update(goal=self.goal,recovery_events=self.actor.recovery_events.copy(),
                      recovery_seconds=self.actor.recovery_total)
        self.legs.append(result)

    def control(self,command,value=None):
        if self.closed:raise ValueError('Closed navigation session')
        if command not in ('pause','resume','goal','cancel'):raise ValueError('Unknown navigation control')
        # Lockstep has no future command queue. Still record a REAL neutral
        # window, including braking; do not synthesize a previous NOOP frame.
        fact=self._step(NOOP,'handover_'+command)
        self.controls.append(dict(command=command,value=value,wall=time.perf_counter(),execution=fact))
        if command=='pause':self.actor.pause();self.paused=True
        elif command=='resume':self.actor.resume();self.paused=False
        elif command=='goal':
            self._settle_leg('goal_changed');self.goal=value;self.actor.set_goal(value);self._score();self.paused=False
            self.leg_samples=0
        else:
            self._settle_leg('cancelled');self.actor.cancel();self.closed=True

    def advance(self):
        if self.closed or self.paused or self.actor.state in ('arrived','failed'):return self.actor.state
        if self.leg_samples>=1200:
            self._step(NOOP,'leg_timeout');self.actor.state='failed';self.actor.reason='当前目标超过60模拟秒，可更换目标；未重新开局'
            return self.actor.state
        if self.samples>=24000:raise TimeoutError('本次试玩达到20模拟分钟上限；重新开始将回到A根部')
        at=time.perf_counter();obs=public_from_response(self.response,self.previous)
        action,decision=self.actor.decide(obs)
        if self.score.route is None and self.actor.path and decision.get('pose'):
            p=decision['pose'];self.score.set_route([[p.x,p.z],*self.actor.path])
        if self.record and self.samples%4==0 and len(self.frames)<300:
            self.frames.append((at,obs.rgb.copy(),obs.minimap.copy()))
        execution=self._step(action,self.actor.state)
        duration=time.perf_counter()-at
        # Pacing can only wait; it never accelerates old actions after a delay.
        if duration<.05:time.sleep(.05-duration)
        cycle=time.perf_counter()-at;self.active_seconds+=cycle;self.cycle.append(cycle)
        self.rows.append(dict(frame_id=obs.frame_id,actual_previous_action=obs.previous_action,
            action=action,state=self.actor.state,pose=asdict(decision['pose']) if 'pose'in decision else None,
            execution=execution,cycle_ms=cycle*1000,wall=at))
        self.samples+=1;self.leg_samples+=1
        if self.response['terminated'] or self.response['truncated']:
            self.actor.state='failed';self.actor.reason='本次场景预算已结束；取消后重新开始会回到A根部'
        return self.actor.state

    def save(self,output,reason=None):
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        result=self.score.result(self.actor.state=='arrived',reason or self.actor.reason or self.actor.state)
        result.update(clock='paced-lockstep',realtime_passed=False,controller='rule-A',train_eligible=False,
            active_wall_seconds=self.active_seconds,wall_seconds=time.perf_counter()-self.began,
            actual_policy_steps=self.samples,independent_observation_hz=self.samples/max(self.active_seconds,1e-9),
            simulation_to_active_wall_ratio=self.samples*.05/max(self.active_seconds,1e-9),
            cycle_ms=np.percentile(np.array(self.cycle)*1000,[50,95,99]).tolist() if self.cycle else [],
            recovery_events=self.actor.recovery_events,recovery_seconds=self.actor.recovery_total,
            earlier_legs=copy.deepcopy(self.legs),control_events=len(self.controls),learning_updates=0,
            completed_goals=[leg['goal'] for leg in self.legs if leg['strict_success']],
            render_device=self.env.engine_metadata.get('render_device'))
        result=copy.deepcopy(result)
        (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        (output/'actor.json').write_text(json.dumps(self.rows),encoding='utf-8')
        (output/'diagnostics.json').write_text(json.dumps(self.score.rows),encoding='utf-8')
        (output/'controls.json').write_text(json.dumps(self.controls),encoding='utf-8')
        if self.frames:
            from .replay import save_replay
            result['replay']=save_replay(output/'replay.webp',self.frames,label='A / compatibility / NOT realtime')
            (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        return result
