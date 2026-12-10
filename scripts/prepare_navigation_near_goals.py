"""Continuous short goals and small headings, strictly inside original train bands."""
import argparse,json,math
from pathlib import Path
import numpy as np


def make_panel(original,graph,seed=627323):
    bands=original.get('spatial_strata')
    if (original.get('split')!='train' or bands!=[[.18,.32],[.44,.58]]
            or any(t['split']!='train' for t in original['tasks']) or len(original['segments'])!=4):
        raise ValueError('Original four-branch train partition required')
    rng=np.random.default_rng(seed);tasks=[];pairs=[]
    for segment,(left,right) in enumerate(original['segments']):
        u,v=graph.nodes[left],graph.nodes[right];direction=v-u;length=float(np.linalg.norm(direction))
        normal=np.array([-direction[1],direction[0]])/length
        sources=[t for t in original['tasks'] if t['family']==f'branch-{segment}']
        if len(sources)<8:raise ValueError('Insufficient independent train sources')
        for pair in range(8):
            pattern=((0,0),(1,1),(0,1))[pair%3];found=None
            for attempt in range(1000):
                fractions=[float(rng.uniform(*bands[i])) for i in pattern]
                sides=rng.uniform(-.18,.18,2)
                p=u+fractions[0]*direction+sides[0]*normal;q=u+fractions[1]*direction+sides[1]*normal
                if pair%2:p,q=q,p;fractions.reverse();sides=sides[::-1]
                distance=float(np.linalg.norm(q-p))
                if (.65<=distance<=3.5 and graph.static.contains(p) and graph.static.contains(q)
                        and graph.static.segment_clear(p,q)):
                    found=(p,q,fractions,sides,distance);break
            if found is None:raise ValueError('No legal pair within original train strata')
            p,q,fractions,sides,distance=found;delta=q-p;bearing=math.degrees(math.atan2(float(delta[0]),float(-delta[1])))
            source=sources[pair];pairs.append(dict(segment=segment,pair=pair,start_fraction=fractions[0],
                goal_fraction=fractions[1],distance_metres=distance,source_id=source['id']))
            for yi,error in enumerate((-20.,-8.,8.,20.)):
                tasks.append(dict(id=f'near-{segment}-{pair}-{yi}',split='train',group_id=source['group_id'],
                    source_id=source['id'],family=source['family'],start=[float(p[0]),0.,float(p[1])],goal=q.tolist(),
                    yaw=(bearing-error+180)%360-180,seed=6278300+len(tasks),max_sim_seconds=8,
                    sampling_segment=segment,local_goal_pair=pair,start_fraction=fractions[0],goal_fraction=fractions[1],
                    local_goal_distance_metres=distance,initial_relative_bearing=error))
    if len(tasks)!=128:raise ValueError('Fixed 128 candidate limit')
    return dict(schema='continuous-navigation-panel-v1',split='train',tasks=tasks,segments=original['segments'],
        spatial_strata=bands,pairs=pairs,seed=seed,sampling_scheme='small-bearing-continuous-train-goal-v1',
        teacher_qualified=False,purpose='joint short-distance and small-angle coverage, actual teacher admission required')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','original','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.data import file_sha
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    panel=make_panel(json.loads(a.original.read_text()),graph);panel['source_panel_sha256']=file_sha(a.original)
    with a.output.open('x') as f:json.dump(panel,f,indent=2)
