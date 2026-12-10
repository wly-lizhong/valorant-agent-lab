"""Summaries use executed state for diagnostics, never for policy inputs."""
import math
from .contract import NOOP

def rollout_metrics(initial, trace):
    previous=initial
    first_action=first_shot=first_hit=None
    false_shots=0; idle=max_idle=0; stationary=max_stationary=0
    kill_position=None; after_kill_distance=0.; oscillations=0; last_sign=[0,0]
    kill_at=kill_to_motion=None;stopped=max_stopped=0
    for index,row in enumerate(trace):
        info=row.get("info",row); action=info["action_applied"]
        elapsed=(index+1)/20.
        distance=math.dist(previous["position"],info["position"])
        stopped=stopped+1 if distance<.001 else 0
        max_stopped=max(max_stopped,stopped)
        if first_action is None and (distance>.001 or action[3]!=4 or action[4]!=4 or info["shots"]>previous.get("shots",0)):
            first_action=elapsed
        shots=max(0,info["shots"]-previous.get("shots",0))
        if shots and first_shot is None:first_shot=elapsed
        if info.get("hits",0)>previous.get("hits",0) and first_hit is None:first_hit=elapsed
        if previous.get("enemies_spawned",0)-previous.get("kills",0)<=0:false_shots+=shots
        idle=idle+1 if action==list(NOOP) and not info.get("reloading",False) else 0
        stationary=stationary+1 if distance<.001 and (action[0] or action[1]) else 0
        max_idle=max(max_idle,idle);max_stationary=max(max_stationary,stationary)
        if info.get("kills",0)>previous.get("kills",0):
            kill_position=info["position"];after_kill_distance=0.
            kill_at=elapsed;kill_to_motion=None
        elif kill_position is not None:
            after_kill_distance=max(after_kill_distance,math.dist(kill_position,info["position"]))
            if kill_to_motion is None and distance>.001:kill_to_motion=elapsed-kill_at
        for axis in range(2):
            sign=int(action[3+axis]>4)-int(action[3+axis]<4)
            if sign and last_sign[axis] and sign!=last_sign[axis]:oscillations+=1
            if sign:last_sign[axis]=sign
        previous=info
    final=previous
    return dict(strict_success=bool(final.get("is_success") and final.get("termination_reason")=="success"),
                shots=final.get("shots",0),hits=final.get("hits",0),kills=final.get("kills",0),
                shots_without_live_target=false_shots,first_action_seconds=first_action,
                first_shot_seconds=first_shot,first_hit_seconds=first_hit,
                longest_noop_seconds=max_idle/20.,longest_blocked_seconds=max_stationary/20.,
                longest_stopped_seconds=max_stopped/20.,kill_to_motion_seconds=kill_to_motion,
                turn_direction_changes=oscillations,postkill_displacement=after_kill_distance,
                moved_after_kill=bool(kill_position is not None and after_kill_distance>=.5),
                killed_then_failed=bool(final.get("kills",0) and not final.get("is_success")),
                steps=len(trace),simulation_seconds=len(trace)/20.)

