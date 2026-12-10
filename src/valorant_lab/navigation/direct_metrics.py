"""Whole-episode selection for continuous tasks; goal changes do not erase stalls."""
import math

DIRECT_SELECTION_VERSION='direct-goal-success-false-arrival-whole-episode-stall-v2'


def whole_episode_stall(row):
    if row.get('trace_schema')!='direct-goal-trace-v2':
        raise ValueError('Whole-episode trace required; do not relabel historical final-goal metrics')
    value=float(row['whole_episode']['longest_no_progress_seconds'])
    if not math.isfinite(value) or value<0:raise ValueError('Invalid whole-episode stall')
    return value


def selection_score(result):
    if result.get('selection_version')!=DIRECT_SELECTION_VERSION:
        raise ValueError('Direct checkpoint-selection version mismatch')
    rows=result['episodes']
    if result['completed']!=len(rows) or not rows:raise ValueError('Incomplete selection result')
    return (result['success'],-result['false_arrivals'],-sum(whole_episode_stall(row) for row in rows))


def confirmation_gate(result,*,total=16,minimum_success=14,maximum_stall=3.):
    selection_score(result)
    return (result.get('status')=='complete' and result['completed']==total and
        result['success']>=minimum_success and result['false_arrivals']==0 and
        all(whole_episode_stall(row)<=maximum_stall for row in result['episodes']))
