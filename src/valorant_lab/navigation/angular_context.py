"""Train-only executed angular interventions; never part of runtime policy.

The scheduled window is context in BOTH paired arms. Only the teacher's
subsequent observed response can be admitted as an expert label.
"""
import hashlib
import json
import math
import random


def task_sha(task):
    return hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()


class TrainAngularContext:
    version='actual-angular-response-v1'

    def __init__(self,task,arm):
        if task.get('split')!='train' or task.get('events') or arm not in ('clean','perturbed'):
            raise ValueError('Angular context requires train/no-events and a fixed paired arm')
        self.source_sha256=task_sha(task);self.arm=arm
        self.seed=int(self.source_sha256[:16],16)^627317
        rng=random.Random(self.seed);step=12;self.schedule={}
        for _ in range(6):
            self.schedule[step]=rng.choice((1,2,6,7));step+=rng.randint(14,22)
        self.records=[];self.last_step=-1

    def validate_case(self,case):
        if task_sha(case)!=self.source_sha256:raise ValueError('Angular source task changed')

    def choose(self,step,suggested,pose,goal,state):
        if step!=self.last_step+1:raise ValueError('Angular context cannot skip/reconsume windows')
        self.last_step=step
        if step not in self.schedule:return None
        eligible=bool(pose.valid and state=='following' and math.hypot(goal.x-pose.x,goal.z-pose.z)>.6)
        row=dict(step=step,eligible=eligible,suggested=list(suggested),planned_yaw=self.schedule[step])
        self.records.append(row)
        if not eligible:
            row['reason']='invalid_pose_or_not_following_or_near_stop';return None
        action=list(suggested)
        if self.arm=='perturbed':
            options=(1,2,6,7);yaw=self.schedule[step]
            if yaw==action[3]:yaw=options[(options.index(yaw)+1)%len(options)]
            action[3]=yaw
        row.update(executed=action,expert=False,phase=0)
        return tuple(action)

    def receipt(self):
        return dict(version=self.version,arm=self.arm,source_task_sha256=self.source_sha256,
            seed=self.seed,planned_windows=self.schedule,records=self.records,
            applied=sum(r['eligible'] for r in self.records),controlled_frames_expert=False,
            intervention='real yaw command only; subsequent teacher response may be expert')
