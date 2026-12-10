"""Navigation adapter over the existing audited one-window-ahead transport.

Missing physical histories remain errors. An explicitly cancelled partial
window carries per-tick facts and a null canonical action, never a guessed NOOP.
The old categorical learner rejects it; the visual rule controller can use the
actual input activity. Runtime input contains no privileged pose/state.
"""
import numpy as np
from .observation import PublicObservation,pixels,VERSION,HUD,ROI,EXECUTION_VERSION
from ..sequence.realtime_client import RealtimeClient,previous_executed_action,observed_execution_windows,IncompleteExecutionHistory


class NavigationRealtimeClient(RealtimeClient):
    def reset_scenario(self,seed,spawn,yaw):
        self.last_closure=None
        self.frame=None;self.action_id=self.skipped_observations=0;self._scheduled=None
        frame=self._accept(self.rpc.call('realtime_reset',seed=int(seed),nav_spawn=list(spawn),nav_yaw=float(yaw)),new_generation=True)
        self._before_start=frame is not None and frame['tick']==0;self._reset_seed=int(seed)
        return frame


def factual_actions(frame):
    """Return canonical action or explicit None, NEVER a fabricated NOOP.

    Only an audited deadline-cancelled suffix permits None. Missing/reordered
    history and unrelated old-head encoding errors remain hard failures.
    """
    actions=tuple(tuple(e['action']) for e in frame['history'])
    try:return tuple(previous_executed_action(frame)),actions
    except IncompleteExecutionHistory:
        tick=frame['tick'];window=[e for e in frame['history'] if tick-3<=e['tick']<tick]
        if ([e['tick'] for e in window]!=list(range(tick-3,tick))
                or not frame['history_complete']):raise
        expired=[e for e in window if e['disposition']=='expired_slot'
                 and e.get('cancellation')=='deadline_after_partial_execution']
        if len(expired)!=1:raise
        event=expired[0];cid=event.get('cancelled_action_id');cut=window.index(event)
        if (cut not in (1,2) or not cid
                or event['target_start']!=tick-3 or event['target_end']!=tick
                or [e['first'] for e in window[:cut]]!=[True]+[False]*(cut-1)
                or any(e['action_id']!=cid or e['disposition']!='executed'
                       or e['target_start']!=tick-3 or e['target_end']!=tick
                       for e in window[:cut])
                or any(e['action_id'] or tuple(e['action'])!=(0,0,0,4,4,0,0,0)
                       for e in window[cut:])):raise
        return None,actions


def public_from_realtime(frame,previous=None):
    nav=frame['nav']
    if (nav['version']!=VERSION or nav['hud']!=HUD or tuple(nav['roi'])!=ROI
            or nav['width']!=224 or nav['height']!=224 or nav['episode_id']!=frame['episode']
            or nav['frame_id']!=frame['observation'] or nav['capture_time']!=frame['capture_wall']):
        raise ValueError('RGB/minimap are not one identified realtime render')
    windows=1 if previous is None else observed_execution_windows(previous,frame)
    action,actions=factual_actions(frame)
    return PublicObservation(frame['rgb_array'],pixels(nav['rgb'],224,224),
        # Reset/cancel epochs invalidate command IDs; only a new EPISODE resets
        # visual memory. Composite monotonic frame identity retains both epochs.
        frame['episode'],frame['epoch']*1_000_000+frame['observation'],frame['capture_wall'],
        action,.05*windows,HUD,actions,EXECUTION_VERSION)
