"""Bounded real-engine localization audit. No policy uses diagnostics.

Run only on the isolated GPU host; full frames stay in the run directory.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import traceback
from contextlib import nullcontext
import numpy as np
from PIL import Image
from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.cloud import gpu_display, graphics_check
from valorant_lab.navigation.observation import public_from_response
from valorant_lab.navigation.localization import MinimapLocalizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=4)
    p.add_argument('--seconds',type=int,default=300)
    p.add_argument('--graph',type=Path);p.add_argument('--panel',type=Path);a=p.parse_args()
    if a.count not in (4,20,200) or (a.count==20 and not a.panel):raise ValueError('Registered probe sizes:4 engineering,20 explicit contact checks,200 audit')
    a.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();result={'status':'running','count':a.count};rows=[]
    try:
        import cv2
        cv2.setNumThreads(1)
        loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
        tasks=None
        if a.panel:
            from valorant_lab.navigation.planning import CorridorGraph
            if not a.graph:raise ValueError('A regional audit needs an identified static graph')
            graph=CorridorGraph(a.root/a.graph)
            loc.static_region=graph.visible_region or graph.static;loc.static_layer=graph.layer
            tasks=json.loads(a.panel.read_text())['tasks']
            if len(tasks)!=a.count:raise ValueError('Audit count differs from frozen panel')
        points=[[-18,0,30.5],[-17.26,0,26.57],[-13,0,21],[-13,0,11.5]]
        context = nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()
        with context as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for i in range(a.count):
                    if time.monotonic()-started>a.seconds:raise TimeoutError('Probe wall budget')
                    point=points[i%4].copy();yaw=[0,90,-90,180][i%4] if a.count==4 else (i*137.507)%360-180
                    if a.count==200 and tasks is None:
                        # Deterministic independent offsets and headings; first 150
                        # development, final 50 untouched calibration verification.
                        rng=np.random.default_rng(620000+i);point[0]+=rng.uniform(-.35,.35);point[2]+=rng.uniform(-.35,.35)
                    if tasks is not None:point=tasks[i]['point'];yaw=tasks[i]['yaw']
                    response=env.client.call('reset',seed=620000+i,nav_spawn=point,nav_yaw=yaw,diagnostic=i<4)
                    if tasks is not None:
                        from valorant_lab.navigation.observation import NOOP
                        for _ in range(12):response=env.client.call('step',action=list(NOOP))
                    (a.output/f'reset-{i:03d}.json').write_text(json.dumps(response))
                    obs=public_from_response(response)
                    t=time.perf_counter();est,diag=loc.locate(obs);ms=(time.perf_counter()-t)*1000
                    # Truth only below this line for independent scoring.
                    truth=response['info'];pos=truth['position'];true_yaw=truth['view_yaw']
                    row={'i':i,'split':'development' if i<150 else 'heldout',
                         'estimated':asdict(est),'match':diag,'truth_position':pos,'truth_yaw':true_yaw,
                         'position_error':float(np.linalg.norm(np.array([est.x,est.z])-np.array(pos)[[0,2]])),
                         'yaw_error':abs((est.yaw-true_yaw+180)%360-180),'localization_ms':ms}
                    if tasks is not None:
                        row['split']=tasks[i]['split'];row['group']=tasks[i]['group']
                        row['standing_valid']=not response['terminated'] and not response['truncated'] and abs(pos[1]-point[1])<.4 and truth['speed']<.1
                    rows.append(row)
                    with (a.output/'rows.jsonl').open('a') as stream:
                        stream.write(json.dumps(row)+'\n')
                    if i<4 or not est.valid:
                        Image.fromarray(obs.minimap).save(a.output/f'map-{i:03d}.png')
                        Image.fromarray(obs.rgb).save(a.output/f'rgb-{i:03d}.png')
                    (a.output/'progress.json').write_text(json.dumps({'completed':len(rows),'total':a.count}))
        result={'status':'complete','count':len(rows),'valid':sum(r['estimated']['valid'] for r in rows),
                'position_error':dict(zip(['p50','p95','max'],np.percentile([r['position_error'] for r in rows],[50,95,100]).tolist())),
                'yaw_error':dict(zip(['p50','p95','max'],np.percentile([r['yaw_error'] for r in rows],[50,95,100]).tolist())),
                'localization_ms':dict(zip(['p50','p95','max'],np.percentile([r['localization_ms'] for r in rows],[50,95,100]).tolist()))}
        if tasks is not None:
            result['standing_valid']=sum(r['standing_valid'] for r in rows)
            result['partitions']={}
            for split in ('development','heldout'):
                subset=[r for r in rows if r['split']==split]
                if not subset:continue
                result['partitions'][split]={'count':len(subset),'valid':sum(r['estimated']['valid'] for r in subset),
                    'position_error':np.percentile([r['position_error'] for r in subset],[50,95,100]).tolist(),
                    'yaw_error':np.percentile([r['yaw_error'] for r in subset],[50,95,100]).tolist()}
    except BaseException as error:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        result={'status':'failed','error':str(error),'count':len(rows)}
    finally:
        result['elapsed_seconds']=time.monotonic()-started
        # Even a reporting error must leave a truthful finished/failed signal.
        try:
            (a.output/'rows.json').write_text(json.dumps(rows,indent=2))
        except Exception as error:
            result.update(status='failed',reporting_error=str(error))
        (a.output/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
