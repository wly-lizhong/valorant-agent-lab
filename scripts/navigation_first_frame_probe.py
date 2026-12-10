"""Bounded actual-rendered first frames with public-goal interventions.

No goal-swapped action is executed or admitted as an expert label. This checks
goal dependence at reset, not closed-loop success or teacher correctness.
"""
import argparse
import json
import os
import time
from pathlib import Path
from contextlib import nullcontext


def main():
    p=argparse.ArgumentParser()
    for key in ('root','train-panel','dev-panel','models','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=180:raise ValueError('Fresh bounded probe required')
    import numpy as np
    import torch
    import cv2
    cv2.setNumThreads(1);torch.set_num_threads(4)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import public_from_response,NOOP
    from valorant_lab.navigation.task import GoalSpec,direct_goal_features
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.data import file_sha
    a.output.mkdir(exist_ok=False);start=time.monotonic()
    train=json.loads(a.train_panel.read_text());dev=json.loads(a.dev_panel.read_text())
    assert train['split']=='train' and dev['split']=='dev'
    cases=[t for t in dev['tasks'] if t['id'] in ('dev-000','dev-001','dev-013')]
    cases += [t for t in train['tasks'] if t['id'] in ('train-000','train-004')]
    assert len(cases)==5
    pool=np.asarray([t['goal'] for t in train['tasks']])
    specs=json.loads(a.models.read_text());assert len(specs)==2
    models=[load_direct_policy(s['checkpoint'],s['sha256'],'cuda') for s in specs]
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');rows=[]
    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for case in cases:
                if time.monotonic()-start>a.seconds:raise TimeoutError('First-frame probe budget')
                response=env.client.call('reset',seed=case['seed'],nav_spawn=case['start'],nav_yaw=case['yaw'])
                obs=public_from_response(response,NOOP)
                loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
                loc.static_region=graph.visible_region or graph.static;loc.static_layer=graph.layer
                pose,_=loc.locate(obs)
                if not pose.valid:raise ValueError('Probe first-frame localization failed')
                pos=np.array([pose.x,pose.z]);target=np.array(case['goal'])
                goals=[('actual',target),('at_public_pose',pos),
                    ('closest_train_goal',pool[np.linalg.norm(pool-target,axis=1).argmin()]),
                    ('farthest_train_goal',pool[np.linalg.norm(pool-pos,axis=1).argmax()])]
                recorded=[]
                for role,point in goals:
                    if not graph.static.contains(point):
                        recorded.append(dict(role=role,skipped='outside verified static floor'));continue
                    goal=GoalSpec(float(point[0]),float(point[1]),graph.layer,graph.data['map_art_sha256'],1)
                    features=direct_goal_features(pose,goal,obs.dt)
                    to=lambda x:torch.as_tensor(np.array(x,copy=True),device='cuda')
                    predictions=[]
                    with torch.inference_mode():
                        for spec,model in zip(specs,models):
                            o=model(to(obs.rgb.transpose(2,0,1))[None,None],to(obs.minimap.transpose(2,0,1))[None,None],
                                to(features)[None,None],to(obs.previous_action).long()[None,None],to([obs.dt]).float()[None,None],state=None)
                            predictions.append(dict(model=spec['name'],action=o.actions[0,0].cpu().tolist(),
                                forward=o.logits[0][0,0].softmax(-1).cpu().tolist(),yaw=o.logits[3][0,0].softmax(-1).cpu().tolist()))
                    recorded.append(dict(role=role,point=point.tolist(),distance=float(np.linalg.norm(point-pos)),
                        relative_bearing=float(np.degrees(np.arctan2(features[3],features[4]))),predictions=predictions))
                np.savez_compressed(a.output/(case['id']+'-public.npz'),rgb=obs.rgb,minimap=obs.minimap)
                rows.append(dict(id=case['id'],split=case['split'],pixel_pose=[pose.x,pose.z,pose.yaw],
                    confidence=pose.confidence,queries=recorded))
    result=dict(status='complete',schema='navigation-first-frame-public-goals-v1',learning_updates=0,
        actual_game_resets=5,actions_executed=0,source_train_sha256=file_sha(a.train_panel),
        source_dev_sha256=file_sha(a.dev_panel),model_sha256=[s['sha256'] for s in specs],rows=rows,
        elapsed_seconds=time.monotonic()-start,limitation='Counterfactual goal inference only; no expert labels, no promotion score')
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status='complete',seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
