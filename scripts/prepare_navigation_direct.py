"""Freeze small-region continuous tasks before rendering or learning."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from valorant_lab.navigation.planning import CorridorGraph


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    segments=[('corridor_06','corridor_07'),('a_root','corridor_06'),('root_bend','shortcut_14'),('corridor_08','corridor_09')]
    ranges={'train':[(.18,.32),(.44,.58)],'dev':[(.65,.73)],'confirmation':[(.80,.88)]}
    counts={'train':80,'dev':16,'confirmation':16}
    rng=np.random.default_rng(627210);panels={}
    def point(segment,partition):
        left,right=segments[segment];u,v=graph.nodes[left],graph.nodes[right]
        low,high=ranges[partition][int(rng.integers(len(ranges[partition])))]
        for attempt in range(30):
            p=u+rng.uniform(low,high)*(v-u)
            normal=np.array([-(v-u)[1],(v-u)[0]])/np.linalg.norm(v-u)
            p=p+normal*rng.uniform(-.22,.22)
            if graph.static.contains(p):return p.tolist()
        raise ValueError('No safe sample in preregistered spatial stratum')
    for split,count in counts.items():
        tasks=[]
        for i in range(count):
            start_segment=i%4
            # Same corridor, adjacent branch and reverse direction, all fixed.
            target_segment=start_segment if i%4==0 else (start_segment+1+(i//4)%3)%4
            start=point(start_segment,split);end=point(target_segment,split)
            if np.linalg.norm(np.array(start)-end)<1.5:
                target_segment=(target_segment+1)%4;end=point(target_segment,split)
            family=f'branch-{start_segment}'
            task=dict(id=f'{split}-{i:03d}',split=split,group_id=f'{split}-source-{i:03d}',family=family,
                start=[start[0],0.,start[1]],goal=end,yaw=float(rng.uniform(-180,180)),seed=6272100+len(panels)*1000+i,max_sim_seconds=25)
            if i%8==6:
                task['events']=[dict(step=35,kind='pause'),dict(step=38,kind='goal',goal=point((target_segment+1)%4,split))]
                task['family']='midroute-goal-change'
            if i%8==7:
                task['events']=[dict(step=30,kind='takeover',action=[0,2,1,5,4,0,0,0]),dict(step=37,kind='resume')]
                task['family']='real-action-deviation'
            tasks.append(task)
        panel=dict(schema='continuous-navigation-panel-v1',split=split,spatial_strata=ranges[split],segments=segments,tasks=tasks)
        path=a.output/f'{split}.json';path.write_text(json.dumps(panel,indent=2),encoding='utf-8');panels[split]=hashlib.sha256(path.read_bytes()).hexdigest()
    # Historical user failure is development/engineering only, never relabelled train.
    preflight=json.loads((a.output/'dev.json').read_text())
    preflight['tasks']=preflight['tasks'][:4]+[t for t in preflight['tasks'] if t['id'] in ('dev-006','dev-007')]
    preflight['tasks'].extend([
        dict(id='E07-public-position',split='dev',family='historical-midroute',group_id='E07-history',
             start=[-9.71669218968194,0.,7.122808396779355],goal=[0.,15.],yaw=-106.,seed=6272990,max_sim_seconds=25),
        dict(id='E07-live-switch',split='dev',family='historical-midroute',group_id='E07-history',
             start=[1.6,0.,2.1],goal=[-17.8,30.5],yaw=-90.,seed=6272991,max_sim_seconds=30,
             events=[dict(step=60,kind='pause'),dict(step=63,kind='goal',goal=[0.,15.])])])
    (a.output/'preflight.json').write_text(json.dumps(preflight,indent=2))
    (a.output/'identity.json').write_text(json.dumps(dict(panels=panels,seed=627210,train_max=80,old_sealed24_accessed=False),indent=2))
    print(json.dumps(dict(panels=panels,train=80,dev=16,confirmation_sealed=16,preflight=8)))


if __name__=='__main__':main()
