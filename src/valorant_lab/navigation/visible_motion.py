"""Causal, player-visible motion summary. Diagnostic v1; no action decisions."""
import numpy as np

VERSION='visible-motion-diagnostic-v1'


def visible_motion_features(public_pose,previous_actions,goal_revision,capture_time):
    pose=np.asarray(public_pose);previous=np.asarray(previous_actions)
    revision=np.asarray(goal_revision);time=np.asarray(capture_time)
    n=len(pose)
    if (pose.shape!=(n,5) or previous.shape!=(n,8) or revision.shape!=(n,) or time.shape!=(n,)
            or not np.isfinite(pose).all() or not np.isfinite(time).all() or np.any(np.diff(time)<=0)):
        raise ValueError('Finite, ordered public observations and actual past actions required')
    out=np.zeros((n,8),np.float32);boundary=0
    for j in range(n):
        if j and revision[j]!=revision[j-1]:boundary=j
        lo=max(boundary,j-20)
        if lo==j:continue
        elapsed=time[j]-time[lo];delta=pose[j,:2]-pose[lo,:2];yaw=np.deg2rad(pose[j,2])
        forward=np.array([np.sin(yaw),-np.cos(yaw)]);right=np.array([np.cos(yaw),np.sin(yaw)])
        scale=max(.05,5.4*elapsed)
        turn=(pose[j,2]-pose[lo,2]+180)%360-180
        # previous[j] describes action BEFORE observation j, never action j.
        past=previous[lo+1:j+1];moving=(past[:,:2]!=0).any(1)
        displacements=np.linalg.norm(np.diff(pose[lo:j+1,:2],axis=0),axis=1)
        out[j]=[delta@forward/scale,delta@right/scale,np.linalg.norm(delta)/scale,turn/180,
                moving.mean(),(j-lo)/20,float((displacements<.025).mean()),float(moving[-1])]
    return out
