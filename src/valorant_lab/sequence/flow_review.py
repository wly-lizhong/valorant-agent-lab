"""Per-case flow gates; completed episodes are not automatically good gameplay.

Call only on predeclared matching cases and timing/seed conditions. Diagnostic
metrics are scored after rollout, never given to the action-producing policy.
"""
from dataclasses import dataclass,asdict
import math


@dataclass(frozen=True)
class FlowLimits:
    first_hit_slack_seconds: float=1.
    first_hit_relative_slack: float=.25
    stopped_slack_seconds: float=1.
    stopped_relative_slack: float=.25
    reversal_multiplier: float=1.5
    reversal_slack: int=4
    kill_to_motion_slack_seconds: float=1.

    def __post_init__(self):
        if any(not math.isfinite(v) or v<0 for v in asdict(self).values()):
            raise ValueError('Finite predeclared nonnegative flow limits required')


def review_flow_pairs(reference, candidate, limits):
    if not isinstance(limits,FlowLimits):raise TypeError('Freeze FlowLimits before seeing results')
    def index(rows):
        answer={}
        for row in rows:
            key=row['id']
            if key in answer:raise ValueError('Duplicate episode; no selective replacement')
            for metric in ('first_hit_seconds','longest_stopped_seconds','kill_to_motion_seconds','turn_direction_changes','shots_without_live_target'):
                value=row[metric]
                if value is not None and (not math.isfinite(value) or value<0):raise ValueError('Invalid flow metric')
            for metric in ('longest_stopped_seconds','turn_direction_changes','shots_without_live_target'):
                if row[metric] is None:raise ValueError('Required measured flow metric missing')
            answer[key]=row
        return answer
    before,after=index(reference),index(candidate)
    if not before or before.keys()!=after.keys():raise ValueError('All registered cases must be paired, including failures')
    results=[]
    for key,a in before.items():
        b=after[key];reasons=[];caps={}
        if a['strict_success'] and not b['strict_success']:reasons.append('strict_success_regression')
        if b['shots_without_live_target']>a['shots_without_live_target']:reasons.append('false_fire_regression')
        if a['first_hit_seconds'] is not None:
            cap=a['first_hit_seconds']+max(limits.first_hit_slack_seconds,a['first_hit_seconds']*limits.first_hit_relative_slack)
            caps['first_hit_seconds']=cap
            if b['first_hit_seconds'] is None:reasons.append('first_hit_missing')
            elif b['first_hit_seconds']>cap:reasons.append('first_hit_regression')
        cap=a['longest_stopped_seconds']+max(limits.stopped_slack_seconds,a['longest_stopped_seconds']*limits.stopped_relative_slack)
        caps['longest_stopped_seconds']=cap
        if b['longest_stopped_seconds']>cap:reasons.append('stopped_regression')
        cap=a['turn_direction_changes']*limits.reversal_multiplier+limits.reversal_slack
        caps['turn_direction_changes']=cap
        if b['turn_direction_changes']>cap:reasons.append('reversal_regression')
        if a['kill_to_motion_seconds'] is not None:
            cap=a['kill_to_motion_seconds']+limits.kill_to_motion_slack_seconds
            caps['kill_to_motion_seconds']=cap
            if b['kill_to_motion_seconds'] is None:reasons.append('postkill_motion_missing')
            elif b['kill_to_motion_seconds']>cap:reasons.append('postkill_motion_regression')
        results.append(dict(id=key,passed=not reasons,reasons=reasons,caps=caps,reference=a,candidate=b))
    return dict(passed=all(x['passed'] for x in results),limits=asdict(limits),cases=results,
                caveat='Flow regression gate only, not a complete capability or real-time certification')
