"""Retain r31's exact eight cases; distinguish floor and ascender negatives."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser()
    for k in ('root','collision','cases','cases-sha','capabilities','capabilities-sha','output'):
        p.add_argument('--'+k,required=True,type=str if k.endswith('sha') else Path)
    p.add_argument('--seconds',type=int,default=150)
    a=p.parse_args();start=time.monotonic();a.output.mkdir(parents=True,exist_ok=False)
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha(a.cases)==a.cases_sha and sha(a.capabilities)==a.capabilities_sha
    case=json.loads(a.cases.read_text());cap=json.loads(a.capabilities.read_text())
    assert len(case['starts'])==len(case['points'])==8
    import cv2
    cv2.setNumThreads(1)
    from PIL import Image
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.localization_region import build_region,with_layer_capabilities,load_region
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP,public_from_response,lockstep_execution
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    original=a.root/'configs'/graph.data['visible_region']['file']
    assert sha(original)==graph.data['visible_region']['sha256']
    region=with_layer_capabilities(build_region(json.loads(a.collision.read_text())['boxes'],
        json.loads(original.read_text()),collision_sha256=sha(a.collision),original_sha256=sha(original)),cap)
    path=a.output/'region-v2.json';path.write_text(json.dumps(region,separators=(',',':')))
    region_sha=sha(path);rows=[]
    (a.output/'frozen.json').write_text(json.dumps(dict(cases_sha256=a.cases_sha,
        capabilities_sha256=a.capabilities_sha,region_sha256=region_sha,positive_ids=[0,2,3,4,5,6,7],
        negative_ids=[1],negative_reason='documented automatic ascender; positive height in retained raw r31',
        learning_updates=0,train_eligible=False,seconds_limit=a.seconds),indent=2))
    with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
        for i,(target,spawn) in enumerate(zip(case['points'],case['starts'])):
            target=np.array(target);spawn=np.array(spawn);delta=target-spawn
            yaw=float(np.degrees(np.arctan2(delta[0],-delta[1])))
            response=env.client.call('reset',seed=629310+i,nav_spawn=[float(spawn[0]),0.,float(spawn[1])],nav_yaw=yaw)
            old=MinimapLocalizer(a.root/'nav-assets/lotus.png',static_region=graph.visible_region)
            known=load_region(path,region_sha,graph=graph)
            new=MinimapLocalizer(a.root/'nav-assets/lotus.png',static_region=known)
            previous=NOOP;records=[]
            for step in range(26):
                if time.monotonic()-start>a.seconds:raise TimeoutError('Boundary budget')
                obs=public_from_response(response,previous);op,_=old.locate(obs);pose,_=new.locate(obs)
                # Scoring receives truth AFTER localization. No truth enters the actor.
                truth=response['info'];pos=np.asarray(truth['position'])
                action=(1,0,1,4,4,0,0,0) if step in (4,5) else ((0,0,0,6,4,0,0,0) if 10<=step<16 else NOOP)
                row=dict(frame=obs.frame_id,old_valid=op.valid,new_valid=pose.valid,reason=pose.reason,
                    position_error=float(np.linalg.norm(pos[[0,2]]-[pose.x,pose.z])),
                    yaw_error=abs((pose.yaw-truth['yaw']+180)%360-180),height=float(pos[1]),
                    spawn_drift=float(np.linalg.norm(pos[[0,2]]-spawn)),pixel_position=[pose.x,pose.z],
                    action=list(action),previous_action=list(previous))
                before=response;response=env.client.call('step',action=list(action))
                previous=lockstep_execution(response,before,action);row['actual_execution']=list(previous)
                records.append(row)
            Image.fromarray(obs.rgb).save(a.output/f'boundary-{i}.png')
            rows.append(dict(id=i,kind='unsupported_ascender' if i==1 else 'ground_positive',
                             observations=records,train_eligible=False))
    positives=[v for row in rows if row['id']!=1 for v in row['observations']]
    negative=rows[1]['observations'];elevated=[v for v in negative if v['height']>.05]
    metrics=dict(positive_total=len(positives),positive_valid=sum(v['new_valid'] for v in positives),
        position_p95=float(np.percentile([v['position_error'] for v in positives],95)),
        position_max=max(v['position_error'] for v in positives),yaw_max=max(v['yaw_error'] for v in positives),
        max_abs_ground_height=max(abs(v['height']) for v in positives),
        old_positive_invalid=sum(not v['old_valid'] for v in positives),
        positive_spawn_drift=max(row['observations'][0]['spawn_drift'] for row in rows if row['id']!=1),
        positive_max_displacement=max(v['spawn_drift'] for v in positives),
        negative_elevated_frames=len(elevated),negative_max_height=max(v['height'] for v in negative),
        false_ground_during_ascent=sum(v['new_valid'] for v in elevated),
        negative_rejected=sum(not v['new_valid'] for v in negative))
    passed=(metrics['positive_total']==metrics['positive_valid']==182 and metrics['position_p95']<=.1
        and metrics['position_max']<=.15 and metrics['yaw_max']<=1.5 and metrics['max_abs_ground_height']<=.05
        and metrics['positive_spawn_drift']<=.15 and metrics['positive_max_displacement']<=.8
        and metrics['old_positive_invalid']>0 and metrics['negative_max_height']>=3.2
        and metrics['negative_elevated_frames']>=19 and metrics['false_ground_during_ascent']==0
        and metrics['negative_rejected']==26)
    result=dict(status='complete',gate_passed=passed,metrics=metrics,rows=rows,region_sha256=region_sha,
        region_file=path.name,learning_updates=0,train_eligible=False,seconds=time.monotonic()-start,
        scope='7 known ground trajectories + retained automatic-ascender negative; not navigation success')
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    return 0


if __name__=='__main__':raise SystemExit(main())
