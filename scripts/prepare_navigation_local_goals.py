"""Train-only short-goal geometry curriculum with actual teacher admission later.

The narrow original train spatial bands are retained for both endpoints. No
development or sealed coordinates are consulted. Planning is not an expert label.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def make_panel(original, graph, seed=627312):
    if (original.get('split')!='train' or any(t['split']!='train' for t in original['tasks'])
            or original.get('spatial_strata')!=[[.18,.32],[.44,.58]]):
        raise ValueError('Exact train partition is required')
    rng=np.random.default_rng(seed);tasks=[];pairs=[]
    bands=original['spatial_strata']
    for si,(left,right) in enumerate(original['segments']):
        u,v=graph.nodes[left],graph.nodes[right];direction=v-u;length=float(np.linalg.norm(direction))
        normal=np.array([-direction[1],direction[0]])/length
        sources=[t for t in original['tasks'] if t['family']==f'branch-{si}']
        if len(sources)<4:raise ValueError('Missing train source family')
        for pi,distance in enumerate((.75,.95,.22*length,.32*length)):
            found=None
            for attempt in range(500):
                if pi<2:
                    lo,hi=bands[pi];gap=distance/length
                    if hi-lo<=gap:raise ValueError('Requested short pair does not fit train band')
                    a=float(rng.uniform(lo,hi-gap));z=a+gap
                else:
                    a=float(rng.uniform(*bands[0]));z=a+distance/length
                    if not bands[1][0]<=z<=bands[1][1]:continue
                side=float(rng.uniform(-.12,.12));p=u+a*direction+side*normal;q=u+z*direction+side*normal
                if (graph.static.contains(p) and graph.static.contains(q) and graph.static.segment_clear(p,q)):
                    found=(p,q,a,z,side);break
            if found is None:raise ValueError('No safe train-only local pair')
            p,q,a,z,side=found;source=sources[pi]
            pairs.append(dict(segment=si,pair=pi,start_fraction=a,goal_fraction=z,lateral_metres=side,distance_metres=distance))
            for reverse in (0,1):
                start,end=(p,q) if not reverse else (q,p)
                delta=end-start
                bearing=math.degrees(math.atan2(float(delta[0]),float(-delta[1])))
                for yi,error in enumerate((-155,-65,65,155)):
                    yaw=(bearing-error+180)%360-180
                    tasks.append(dict(id=f'local-{si}-{pi}-{reverse}-{yi}',split='train',group_id=source['group_id'],
                        source_id=source['id'],family=source['family'],start=[float(start[0]),0.,float(start[1])],
                        goal=end.tolist(),yaw=yaw,seed=6277000+len(tasks),max_sim_seconds=8,
                        local_goal_pair=pi,local_goal_distance_metres=distance,initial_relative_bearing=error,
                        sampling_segment=si,start_fraction=a if not reverse else z,goal_fraction=z if not reverse else a))
    if len(tasks)!=128:raise ValueError('Local curriculum must remain bounded at 128')
    return dict(schema='continuous-navigation-panel-v1',split='train',tasks=tasks,spatial_strata=bands,
        segments=original['segments'],seed=seed,pairs=pairs,teacher_qualified=False,
        purpose='missing short-distance large-bearing start and parking transitions; actual engine required')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','original','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.data import file_sha
    g=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    panel=make_panel(json.loads(a.original.read_text(encoding='utf-8')),g)
    panel['source_panel_sha256']=file_sha(a.original)
    with a.output.open('x',encoding='utf-8') as f:json.dump(panel,f,indent=2)
    print(json.dumps(dict(tasks=len(panel['tasks']),panel_sha256=file_sha(a.output))))
