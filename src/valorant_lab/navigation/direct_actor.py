"""Model-independent navigation: deliberately no graph, planner or rule follower.

The only automatic output overrides are inactive/invalid safety release and
arrival AFTER visible stopping. Neither selects a route or recovers by moving.
"""
from dataclasses import asdict
import math
import numpy as np
from .observation import NOOP, ObservationOrder, navigation_action
from .task import direct_goal_features, FEATURE_VERSION


class DirectGoalActor:
    def __init__(self, localizer, task, model, device='cpu'):
        if model.conditioning!='direct-goal-v1':raise ValueError('Old waypoint checkpoint is incompatible')
        self.localizer=localizer;self.task=task;self.model=model;self.device=device
        self.order=ObservationOrder();self.memory=None;self.episode=None
        self.previous_pose=None;self.last_rgb=None;self.stable=0.;self.invalid=0.
        self.anchor=None;self.idle=0.;self.reason='';self.last_goal_revision=None
        self.safety_steps=0;self.recovery_steps=0

    def _predict(self,obs,features):
        if obs.previous_action is None:
            raise ValueError('Direct-goal-v1 does not support partial categorical history; actual ticks retained, no fabricated NOOP')
        import torch
        def tensor(value):return torch.as_tensor(np.array(value,copy=True),device=self.device)
        with torch.inference_mode():
            output=self.model(tensor(obs.rgb.transpose(2,0,1))[None,None],
                tensor(obs.minimap.transpose(2,0,1))[None,None],tensor(features)[None,None],
                tensor(obs.previous_action).long()[None,None],tensor([obs.dt]).float()[None,None],state=self.memory)
        self.memory=output.state
        return navigation_action(output.actions[0,0].tolist())

    def decide(self,obs):
        self.order.accept(obs)
        if obs.episode_id!=self.task.episode:raise ValueError('New episode requires a new task; old commands invalid')
        if self.episode!=obs.episode_id:
            self.episode=obs.episode_id;self.memory=None;self.previous_pose=None;self.last_rgb=None
        if self.last_goal_revision!=self.task.goal.revision:
            # Memory is visual-only; preserve it, reset task-local arrival/stall.
            self.stable=0.;self.idle=0.;self.anchor=None;self.last_goal_revision=self.task.goal.revision
        pose,match=self.localizer.locate(obs)
        decision=dict(controller='independent-direct-model',pose=asdict(pose),goal=asdict(self.task.goal),
                      goal_revision=self.task.goal.revision,owner=self.task.owner,feature_version=FEATURE_VERSION,
                      rule_recovery_steps=0,match=float(match) if np.isscalar(match) else None)
        if not pose.valid:
            self.invalid+=obs.dt;self.safety_steps+=1
            if self.invalid>1.:
                self.task.state='failed';self.reason='localization_uncertain'
            return NOOP,{**decision,'state':self.task.state,'reason':'localization_uncertain'}
        self.invalid=0.;features=direct_goal_features(pose,self.task.goal,obs.dt)
        action=self._predict(obs,features)
        p=np.array([pose.x,pose.z]);image=obs.rgb[65:130,75:250].astype(np.float32)
        still=(self.previous_pose is not None and np.linalg.norm(p-self.previous_pose)<.015 and
               self.last_rgb is not None and float(np.abs(image-self.last_rgb).mean())<1. and
               obs.previous_action[:2]==(0,0) and obs.previous_action[3]==4 and obs.dt<=.050001)
        distance=float(np.linalg.norm(p-[self.task.goal.x,self.task.goal.z]))
        self.stable=self.stable+obs.dt if distance<=.5 and still else 0.
        self.previous_pose=p;self.last_rgb=image
        if self.task.state=='running':
            if self.stable>=.5-1e-8:self.task.state='arrived'
            if self.anchor is None or np.linalg.norm(p-self.anchor)>=.08:self.anchor=p.copy();self.idle=0.
            else:self.idle+=obs.dt
            if self.idle>=8. and self.task.state!='arrived':self.task.state='failed';self.reason='translation_stall_8s'
        else:
            self.anchor=None;self.idle=0.;self.stable=0.
        if self.task.state!='running':action=NOOP;self.safety_steps+=1
        return action,{**decision,'features':features.tolist(),'state':self.task.state,
                      'reason':self.reason,'safety_steps':self.safety_steps,'predicted_action':action}


def load_direct_policy(path,expected_sha,device):
    import torch
    from .policy import NavigationPolicy,sha256
    from .observation import VERSION,HUD
    if sha256(path)!=expected_sha:raise ValueError('Direct model SHA mismatch')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('schema') not in ('navigation-direct-goal-v1','navigation-direct-goal-v2','navigation-direct-goal-v3','navigation-direct-goal-v4','navigation-direct-goal-v5','navigation-direct-goal-v6','navigation-direct-goal-v7','navigation-direct-goal-v8','navigation-direct-goal-v9','navigation-direct-goal-v10','navigation-direct-goal-v11','navigation-direct-goal-v12','navigation-direct-goal-v13','navigation-direct-goal-v14','navigation-direct-goal-v15','navigation-direct-goal-v16','navigation-direct-goal-v17','navigation-direct-goal-v18','navigation-direct-goal-v19','navigation-direct-goal-v20') or saved.get('observation')!=VERSION or saved.get('hud')!=HUD:
        raise ValueError('Wrong direct-navigation checkpoint protocol')
    model=NavigationPolicy(saved['architecture'],input_channels=saved['input_channels'],seed=saved['seed'])
    if model.schema!=saved['schema']:raise ValueError('Architecture/schema identity mismatch')
    if model.schema=='navigation-direct-goal-v6':
        receipt=saved.get('parking_training',{})
        if not receipt.get('head_gate_passed') or receipt.get('parent_parameters_unchanged') is not True:
            raise ValueError('Unverified parking checkpoint')
    model.load_state_dict(saved['model'],strict=True)
    if model.schema in ('navigation-direct-goal-v7','navigation-direct-goal-v8','navigation-direct-goal-v9','navigation-direct-goal-v10','navigation-direct-goal-v11','navigation-direct-goal-v12','navigation-direct-goal-v13','navigation-direct-goal-v14','navigation-direct-goal-v15','navigation-direct-goal-v16','navigation-direct-goal-v17','navigation-direct-goal-v18','navigation-direct-goal-v19','navigation-direct-goal-v20'):
        from .travel import validate_receipt
        validate_receipt(model,saved.get('travel_training',{}))
        if saved.get('travel_training',{}).get('continuation') is not None and saved.get('updates')!=saved['travel_training'].get('cumulative_updates'):
            raise ValueError('Checkpoint and continuation receipt cumulative age differ')
    model.to(device).eval()
    return model
