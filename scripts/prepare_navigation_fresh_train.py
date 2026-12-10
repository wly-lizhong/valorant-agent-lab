"""New actual tasks inside the ALREADY FROZEN training spatial strata only.

No development/confirmation file is opened. Points are scenario initialization,
never runtime actor self-position. Source-group split remains train.
"""
import argparse,json
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import file_sha
from valorant_lab.navigation.planning import CorridorGraph


def make_panel(original,graph,seed=627308):
    if original['split']!='train' or any(t['split']!='train' for t in original['tasks']):
        raise ValueError('Only original train strata may be extended')
    bands=original['spatial_strata'];segments=original['segments']
    if bands!=[[.18,.32],[.44,.58]] or len(segments)!=4:raise ValueError('Unregistered spatial stratum')
    rng=np.random.default_rng(seed);provenance=[]
    def point(segment,band):
        left,right=segments[segment];u,v=graph.nodes[left],graph.nodes[right]
        normal=np.array([-(v-u)[1],(v-u)[0]])/np.linalg.norm(v-u)
        low,high=bands[band]
        for _ in range(30):
            fraction=float(rng.uniform(low,high));lateral=float(rng.uniform(-.22,.22))
            q=u+fraction*(v-u)+normal*lateral
            if graph.static.contains(q):
                provenance.append(dict(segment=segment,band=band,fraction=fraction,lateral=lateral,point=q.tolist()))
                return q.tolist()
        raise ValueError('No valid point in frozen training band; do not expand into held-out space')
    tasks=[]
    for i in range(8):
        segment=i%4;band=i//4;target=(segment+1+band)%4
        start=point(segment,band);end=point(target,band)
        if np.linalg.norm(np.asarray(start)-end)<1.5:raise ValueError('Degenerate fresh task')
        task=dict(id=f'fresh-r07-{i:03d}',split='train',group_id=f'train-r07-source-{i:03d}',family=f'branch-{segment}',
            start=[start[0],0.,start[1]],goal=end,yaw=float(rng.uniform(-180,180)),seed=6273080+i,max_sim_seconds=25)
        if i==6:
            task['events']=[dict(step=35,kind='pause'),dict(step=38,kind='goal',goal=point((target+1)%4,band))]
            task['family']='midroute-goal-change'
        if i==7:
            task['events']=[dict(step=30,kind='takeover',action=[0,2,1,5,4,0,0,0]),dict(step=37,kind='resume')]
            task['family']='real-action-deviation'
        tasks.append(task)
    return dict(schema='continuous-navigation-panel-v1',split='train',tasks=tasks,spatial_strata=bands,segments=segments,
        sampling_provenance=provenance,seed=seed,source='new trajectories within existing train spatial bands',
        not_independent_acceptance=True,development_or_confirmation_read=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','original','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    panel=make_panel(json.loads(a.original.read_text()),graph);panel['source_panel_sha256']=file_sha(a.original)
    with a.output.open('x') as f:json.dump(panel,f,indent=2)
    print(json.dumps(dict(tasks=8,split='train',panel_sha256=file_sha(a.output))))
