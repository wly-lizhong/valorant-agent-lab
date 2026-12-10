"""Train-only factual prefix plus actual neutral windows, for isolated probes.

This is an experiment harness intervention, never a policy input or expert
action. Every repeated observation must come from another real engine step.
"""
from dataclasses import dataclass
import numpy as np
from .observation import NOOP
from .direct_correction import replay_difference


@dataclass
class TrainHistoryContext:
    entry: dict
    data: dict
    cut: int
    hold: int
    truth: list | None = None

    def __post_init__(self):
        if (self.entry.get('split')!='train' or not self.entry.get('approved')
                or self.entry.get('source')!='verified_rule_A'):
            raise ValueError('Approved train teacher source required')
        n=len(self.data['actions'])
        if not (4<=self.cut<min(n,301) and 1<=self.hold<=40):
            raise ValueError('Bounded real prefix and 1..40 neutral ticks required')
        if not np.all(self.data['valid'][:self.cut+1]):
            raise ValueError('Invalid source observation')
        if (not np.array_equal(self.data['previous_actions'][0],NOOP)
                or not np.array_equal(self.data['previous_actions'][1:self.cut+1],self.data['actions'][:self.cut])):
            raise ValueError('Source action history misaligned')
        if not np.all(self.data['goal_revision'][:self.cut+1]==1):
            raise ValueError('Probe only supports unchanged public goals')

    @property
    def resume_step(self):return self.cut+self.hold

    def forced_action(self,step):
        if step<0:raise ValueError('Negative frame')
        if step<self.cut:return tuple(int(x) for x in self.data['actions'][step])
        if step<self.resume_step:return NOOP
        return None

    def check(self,obs,pose,step,actual_truth):
        if step>self.cut:return None
        expected=self.truth[step-1] if self.truth is not None and step else None
        result=replay_difference(obs,pose,self.data,step,
            actual_truth=actual_truth if expected is not None else None,source_truth=expected)
        if not result['passed']:raise ValueError(f'History prefix mismatch at {step}: {result}')
        return result

    def receipt(self):
        return dict(schema='train-history-neutral-context-v1',source_id=self.entry['id'],source_sha256=self.entry['sha256'],
            prefix_frames=self.cut,neutral_windows=self.hold,resume_step=self.resume_step,
            neutral_sim_seconds=self.hold*.05,controlled_frames_expert=False,
            model_independent_whole_episode=False)
