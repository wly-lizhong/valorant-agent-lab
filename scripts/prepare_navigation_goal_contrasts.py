"""Train-only same-view/different-goal interventions; no evaluation coordinates."""
import argparse,json,math
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import file_sha
from valorant_lab.navigation.planning import CorridorGraph


def make_panel(original,graph):
    if original['split']!='train' or any(t['split']!='train' for t in original['tasks']):
        raise ValueError('Only train sources may generate goal contrasts')
    pool=[t['goal'] for t in original['tasks']]+[[t['start'][0],t['start'][2]] for t in original['tasks']]
    anchors=[];excluded=[]
    for base in original['tasks']:
        if base['family'] not in ('branch-0','branch-1','branch-2','branch-3'):continue
        if sum(x[0]['family']==base['family'] for x in anchors)>=2:continue
        p=np.array(base['start'])[::2];first=np.array(base['goal'])-p
        def separation(q):
            d=np.array(q)-p
            return abs(math.atan2(first[0]*d[1]-first[1]*d[0],np.dot(first,d))) if np.linalg.norm(d)>1.5 else -1
        other=max(pool,key=separation)
        if separation(other)<math.radians(45):
            excluded.append(dict(id=base['id'],reason='one_sided_train_targets',max_separation_degrees=math.degrees(separation(other))));continue
        anchors.append((base,other))
    if len(anchors)!=8:raise ValueError('Fewer than two qualified train anchors per branch')
    tasks=[]
    for ai,(base,other) in enumerate(anchors):
        p=np.array(base['start'])[::2]
        goals=[p.tolist(),base['goal'],other]
        for yi,offset in enumerate((0,90,180,270)):
            yaw=(base['yaw']+offset+180)%360-180
            for gi,goal in enumerate(goals):
                if not graph.static.contains(goal):raise ValueError('Goal outside verified static floor')
                tasks.append(dict(id=f'contrast-{ai:02d}-{yi}-{gi}',split='train',group_id=base['group_id'],
                    source_id=base['id'],family=base['family'],start=base['start'],goal=goal,yaw=yaw,
                    seed=6275100+ai*4+yi,max_sim_seconds=25,contrast_group=f'view-{ai:02d}-{yi}',
                    intent=('already_at_goal','original_train_goal','alternative_train_goal')[gi]))
    return dict(schema='continuous-navigation-panel-v1',split='train',tasks=tasks,
        source_groups='inherits original train source, no dev/final sources read',max_episodes=96,
        selected_anchors=[x[0]['id'] for x in anchors],excluded_anchors=excluded,
        goal_roles=['already_at_goal','original_train_goal','alternative_train_goal'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','original','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    panel=make_panel(json.loads(a.original.read_text()),graph);panel['source_panel_sha256']=file_sha(a.original)
    with a.output.open('x',encoding='utf-8') as f:json.dump(panel,f,indent=2)
    print(json.dumps(dict(tasks=len(panel['tasks']),panel_sha256=file_sha(a.output))))
