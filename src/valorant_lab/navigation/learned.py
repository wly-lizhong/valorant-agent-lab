"""Learned B with the SAME public localization, route and bounded safety as A.

The rule action is discarded during following/parking. In particular, parking
is NOT forced to NOOP: the model must stop for the common arrival check to pass.
Shared recovery is counted separately and never called a learned recovery.
"""
import numpy as np
import torch
from .controller import VisualFollower
from .observation import navigation_action, HUD, VERSION
from .policy import NavigationPolicy,sha256


def load_navigation_policy(path,device='cpu',expected_sha=None):
    actual=sha256(path)
    if expected_sha is not None and actual!=expected_sha:raise ValueError('Candidate SHA mismatch')
    data=torch.load(path,map_location='cpu',weights_only=True)
    if (data.get('schema') not in ('navigation-convlstm-v1','navigation-convlstm-v2') or data.get('hud')!=HUD
            or data.get('observation')!=VERSION):raise ValueError('Wrong navigation checkpoint/protocol')
    model=NavigationPolicy(data['architecture'],input_channels=data['input_channels'],seed=data['seed'])
    if model.schema!=data['schema']:raise ValueError('Checkpoint conditioning/schema mismatch')
    model.load_state_dict(data['model'],strict=True)
    model.to(device).eval()
    return model,actual


class LearnedFollower(VisualFollower):
    def __init__(self,localizer,graph,model,device='cpu',*,shared_recovery=True):
        super().__init__(localizer,graph,shared_recovery=shared_recovery);self.model=model;self.device=device
        self.memory=None;self.memory_episode=None;self.shared_safety_steps=0

    @torch.inference_mode()
    def decide(self,obs):
        if obs.previous_action is None:
            raise ValueError('This learned checkpoint cannot consume a partial categorical action; no synthetic previous action')
        rule,decision=super().decide(obs)
        if self.memory_episode!=obs.episode_id:
            self.memory=None;self.memory_episode=obs.episode_id;self.shared_safety_steps=0
        if self.state in ('cancelled','paused','idle'):return rule,decision
        def tensor(x):return torch.as_tensor(np.array(x,copy=True),device=self.device)
        out=self.model(tensor(obs.rgb.transpose(2,0,1))[None,None],
            tensor(obs.minimap.transpose(2,0,1))[None,None],
            tensor(decision.get('features',np.zeros(12,np.float32))).float()[None,None],
            tensor(obs.previous_action).long()[None,None],
            tensor([obs.dt]).float()[None,None],state=self.memory)
        self.memory=out.state
        predicted=navigation_action(out.actions[0,0].tolist())
        safety=self.state not in ('following','parking') or 'features' not in decision
        if safety:self.shared_safety_steps+=1
        return (rule if safety else predicted),{**decision,'controller':'B',
            'learned_action':predicted,'shared_safety_override':safety,
            'shared_safety_steps':self.shared_safety_steps}
