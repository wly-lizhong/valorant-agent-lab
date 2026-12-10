"""Privileged scene-preparation only: can the existing assets support standing?

No navigation score, no teacher labels, no learned/normal policy consumes truth.
"""
import argparse,json,os,time
from pathlib import Path
from PIL import Image
from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.navigation.observation import NOOP,public_from_response,lockstep_execution


def main():
    p=argparse.ArgumentParser()
    for name in ('root','points','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[]
    points=json.loads(a.points.read_text(encoding='utf-8'))
    if not 1<=len(points)<=8:raise ValueError('Region probe bound')
    with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
        for i,point in enumerate(points):
            if time.monotonic()-began>100:raise TimeoutError('Region diagnostic bound')
            r=env.client.call('reset',seed=628000+i,nav_spawn=point['start'],nav_yaw=0)
            first=r['info'];trace=[];previous=NOOP
            for step in range(60):
                before=r;r=env.client.call('step',action=list(NOOP));previous=lockstep_execution(r,before,NOOP)
                trace.append({k:r['info'][k] for k in ('position','simulation_time','speed')})
                if r['terminated'] or r['truncated']:break
            Image.fromarray(public_from_response(r,previous).rgb).save(a.output/(point['id']+'.png'))
            rows.append({'id':point['id'],'requested_start':point['start'],'initial_position':first['position'],
                         'last_position':r['info']['position'],'terminated':r['terminated'],'truncated':r['truncated'],
                         'trace':trace,'train_eligible':False,'navigation_qualification':False})
    (a.output/'result.json').write_text(json.dumps({'status':'complete','rows':rows,'learning_updates':0,
       'wall_seconds':time.monotonic()-began,'scope':'standing asset diagnostic, no automatic floor repair'},indent=2))


if __name__=='__main__':main()
