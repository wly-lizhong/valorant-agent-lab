"""Admit actual successful continuous teacher trajectories; no human relabelling."""
import argparse,json
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import NavigationDataset,file_sha
from valorant_lab.navigation.policy import B003_SHA
from valorant_lab.navigation.observation import HUD,VERSION
from valorant_lab.navigation.task import FEATURE_VERSION


def main():
    p=argparse.ArgumentParser()
    for key in ('root','rollouts','panel','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();result=json.loads((a.rollouts/'result.json').read_text());panel=json.loads(a.panel.read_text())
    if result['status']!='complete' or result['controller']!='A-continuous-teacher':raise ValueError('Incomplete/wrong teacher')
    tasks={t['id']:t for t in panel['tasks']};rows=[];rejected=[]
    for row in result['episodes']:
        task=tasks[row['id']]
        if task['split']!='train':raise ValueError('Evaluation source cannot enter training')
        path=a.rollouts/row['id']/'trajectory.npz'
        with np.load(path,allow_pickle=False) as data:
            quality=(row['strict_success'] and not row['false_arrival'] and row['recovery_interventions']==0 and
                     row['max_segment_no_progress_seconds']<=3. and row['stationary_oscillation_seconds']==0 and data['valid'].all())
            if not quality:
                rejected.append(dict(id=row['id'],strict_success=row['strict_success'],stall=row['longest_no_progress_seconds'],reason=row['reason']));continue
            n=len(data['actions']);expert=int((data['expert']&data['valid']).sum())
        rows.append(dict(id=row['id'],split='train',group_id=task['group_id'],family=task['family'],
            approved=True,source='verified_rule_A',quality=row,file=str(path.relative_to(a.output.parent)).replace('\\','/'),
            sha256=file_sha(path),frames=n,expert_frames=expert))
    counts={f:sum(e['family']==f for e in rows) for f in {t['family'] for t in tasks.values()}}
    graph=json.loads((a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json').read_text())
    manifest=dict(schema='navigation-direct-trajectories-v1',observation=VERSION,hud=HUD,feature_version=FEATURE_VERSION,
        parent_sha256=B003_SHA,map_version=graph['map_art_sha256'],layer=graph['layer'],episodes=rows,
        rejected=rejected,partition_identity=file_sha(a.panel),teacher_result_sha256=file_sha(a.rollouts/'result.json'))
    a.output.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if len(rows)<48 or min(counts.values(),default=0)<4:raise ValueError('Insufficient qualified coverage: '+str(counts))
    dataset=NavigationDataset(a.output)
    for i in range(len(rows)):dataset.episode(i)
    print(json.dumps(dict(approved=len(rows),rejected=len(rejected),families=counts,frames=sum(e['expert_frames'] for e in rows),manifest_sha256=file_sha(a.output))))


if __name__=='__main__':main()
