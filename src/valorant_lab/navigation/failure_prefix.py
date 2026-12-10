"""Exact train failure prefix, followed immediately by model-owned control.

This diagnostic never creates expert labels, a neutral extra tick, or a saved
hidden state. The rollout warms each model using real rendered observations.
"""
from dataclasses import dataclass
import numpy as np
from .history_context import TrainHistoryContext
from .observation import NOOP


@dataclass
class TrainFailurePrefix:
    entry: dict
    data: dict
    truth: list

    def __post_init__(self):
        e, d = self.entry, self.data
        self.cut = int(e.get('automatic_prefix_frames', -1))
        if (e.get('split') != 'train' or e.get('approved') is not True
                or e.get('source') != 'verified_rule_A'
                or e.get('quality', {}).get('replay_verified') is not True):
            raise ValueError('Verified train correction source required')
        if not 4 <= self.cut < min(len(d['actions']), 301):
            raise ValueError('Missing bounded actual failure prefix')
        if len(self.truth) < self.cut:
            raise ValueError('Full source prefix diagnostics required')
        if (d['expert'][:self.cut].any() or not d['expert'][self.cut]
                or not np.all(d['phase'][:self.cut] == 0)
                or d['phase'][self.cut] != 2):
            raise ValueError('Prefix must end exactly at first expert boundary')
        if (not d['valid'][:self.cut+1].all()
                or not np.allclose(d['dt'][:self.cut+1], .05, rtol=0, atol=1e-7)
                or not np.all(d['goal_revision'][:self.cut+1] == 1)):
            raise ValueError('Valid unchanged-goal 20Hz observations required')
        if (not np.array_equal(d['previous_actions'][0], NOOP)
                or not np.array_equal(d['previous_actions'][1:self.cut+1], d['actions'][:self.cut])):
            raise ValueError('Actual prefix action history is misaligned')

    @property
    def resume_step(self):
        return self.cut

    def forced_action(self, step):
        if step < 0:
            raise ValueError('Negative frame')
        return tuple(int(x) for x in self.data['actions'][step]) if step < self.cut else None

    def check(self, obs, pose, step, actual_truth):
        return TrainHistoryContext.check(self, obs, pose, step, actual_truth)

    def receipt(self):
        return dict(schema='train-failure-exact-prefix-v1', source_id=self.entry['id'],
                    source_sha256=self.entry['sha256'], source_model_sha256=self.entry['source_model_sha256'],
                    prefix_frames=self.cut, neutral_windows=0, resume_step=self.cut,
                    controlled_frames_expert=False, model_independent_whole_episode=False,
                    recurrence='each candidate processes the full real rendered prefix')
