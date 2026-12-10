"""Bounded, diagnostic-only standing/turning check of a static recognition mask."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser()
    for key in ('root','collision','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=150)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    import cv2
    cv2.setNumThreads(1)
    from PIL import Image
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.planning import CorridorGraph,StaticAccessibility
    from valorant_lab.navigation.localization_region import build_region,load_region
    from valorant_lab.navigation.localization import MinimapLocalizer
    from valorant_lab.navigation.observation import NOOP,public_from_response,lockstep_execution
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    original_path=a.root/'configs'/graph.data['visible_region']['file']
    original=json.loads(original_path.read_text());raw=a.collision.read_bytes()
    collision_sha=hashlib.sha256(raw).hexdigest();boxes=np.asarray(json.loads(raw)['boxes'],float)
    assert hashlib.sha256(original_path.read_bytes()).hexdigest()==graph.data['visible_region']['sha256']
    region=build_region(boxes,original,collision_sha256=collision_sha,original_sha256=graph.data['visible_region']['sha256'])
    target=a.output/'region.json';target.write_text(json.dumps(region,separators=(',',':')))
    region_sha=hashlib.sha256(target.read_bytes()).hexdigest();known=load_region(target,region_sha,graph=graph)
    # Geometry is used ONLY to select legal diagnostic spawn points. It never
    # supplies localization or policy observations during the checks below.
    cells=np.argwhere(known.free & ~graph.visible_region.free)
    candidates=known.origin+cells[:,[1,0]]*known.spacing
    floor=boxes[(boxes[:,4]>=-.05)&(boxes[:,4]<=.05)]
    walls=boxes[(boxes[:,4]>.2)&(boxes[:,1]<1.8)]
    def standable(xz):
        x,z=xz
        for dx in [-.34,.34]:
            for dz in [-.34,.34]:
                if not np.any((floor[:,0]<=x+dx)&(floor[:,3]>=x+dx)&(floor[:,2]<=z+dz)&(floor[:,5]>=z+dz)):return False
        return not np.any((walls[:,0]<x+.34)&(walls[:,3]>x-.34)&(walls[:,2]<z+.34)&(walls[:,5]>z-.34))
    # A previously inspected dev failure is a diagnostic replay location, not
    # a new train sample. The other seven come from the whole static A region.
    points=[np.array([-11.953304,15.33843])]
    assert known.contains(points[0]) and standable(points[0])
    for point in candidates:
        if len(points)==8:break
        if all(np.linalg.norm(point-prior)>3. for prior in points) and standable(point):points.append(point)
        if time.monotonic()-start>a.seconds:raise TimeoutError('Static selection budget')
    if len(points)!=8:raise ValueError('Insufficient distinct real-boundary diagnostic points')
    static_cells=np.argwhere(graph.static.free);static_xy=graph.static.origin+static_cells[:,[1,0]]*graph.static.spacing
    starts=[static_xy[np.linalg.norm(static_xy-point,axis=1).argmin()] for point in points]
    (a.output/'frozen-points.json').write_text(json.dumps(dict(points=[v.tolist() for v in points],starts=[v.tolist() for v in starts],region_sha256=region_sha,
        collision_sha256=collision_sha,probe_gate='8 supported boundary approaches; 208 observations; valid all; P95 <= .1m max <= .15m yaw max <= 1.5deg; original coverage retained',
        max_seconds=a.seconds,learning_updates=0,train_eligible=False),indent=2))
    rows=[];errors=[];yaw_errors=[]
    with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
        for i,(xz,spawn) in enumerate(zip(points,starts)):
            delta=xz-spawn;yaw=float(np.degrees(np.arctan2(delta[0],-delta[1])))
            response=env.client.call('reset',seed=629310+i,nav_spawn=[float(spawn[0]),0.,float(spawn[1])],nav_yaw=yaw)
            old=MinimapLocalizer(a.root/'nav-assets/lotus.png',static_region=graph.visible_region)
            known=load_region(target,region_sha,graph=graph)
            new=MinimapLocalizer(a.root/'nav-assets/lotus.png',static_region=known)
            previous=NOOP;local=[]
            for step in range(26):
                if time.monotonic()-start>a.seconds:raise TimeoutError('Recognition diagnostic budget')
                obs=public_from_response(response,previous);op,_=old.locate(obs);np_,_=new.locate(obs)
                truth=response['info'];position=np.asarray(truth['position'])
                error=float(np.linalg.norm(position[[0,2]]-[np_.x,np_.z]));yaw_error=abs((np_.yaw-truth['yaw']+180)%360-180)
                if not np_.valid:errors.append(None)
                else:errors.append(error)
                yaw_errors.append(yaw_error)
                local.append(dict(frame=obs.frame_id,old_valid=op.valid,new_valid=np_.valid,reason=np_.reason,
                    position_error=error,yaw_error=yaw_error,height=float(position[1]),spawn_drift=float(np.linalg.norm(position[[0,2]]-spawn))))
                action=(1,0,1,4,4,0,0,0) if step in (4,5) else ((0,0,0,6,4,0,0,0) if 10<=step<16 else NOOP)
                before=response;response=env.client.call('step',action=list(action));previous=lockstep_execution(response,before,action)
            Image.fromarray(obs.rgb).save(a.output/f'boundary-{i}.png')
            rows.append(dict(id=i,point=xz.tolist(),observations=local,train_eligible=False))
    valid=[v for v in errors if v is not None]
    metrics=dict(total=len(errors),valid=len(valid),position_p50=float(np.percentile(valid,50)),position_p95=float(np.percentile(valid,95)),
        position_max=max(valid),yaw_max=max(yaw_errors),old_invalid=sum(not v['old_valid'] for r in rows for v in r['observations']),
        max_abs_height=max(abs(v['height']) for r in rows for v in r['observations']),max_spawn_drift=max(r['observations'][0]['spawn_drift'] for r in rows),max_displacement=max(v['spawn_drift'] for r in rows for v in r['observations']))
    passed=(metrics['total']==metrics['valid']==208 and metrics['position_p95']<=.1 and metrics['position_max']<=.15
            and metrics['yaw_max']<=1.5 and metrics['max_abs_height']<=.05 and metrics['max_spawn_drift']<=.15 and metrics['max_displacement']<=.8 and metrics['old_invalid']>0)
    result=dict(status='complete',gate_passed=passed,metrics=metrics,rows=rows,region_sha256=region_sha,
                source_collision_sha256=collision_sha,learning_updates=0,train_eligible=False,seconds=time.monotonic()-start,
                scope='static recognition boundary engineering; not independent navigation or 208 independent positions')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    return 0


if __name__=='__main__':raise SystemExit(main())
