"""Explicit admission of independently qualified RULE demonstrations.

Does not mutate raw episodes. Failed episodes and all automatic context stay
in the source collection. Validation/dev/test never become training labels.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from valorant_lab.navigation.data import file_sha,NavigationDataset
from valorant_lab.navigation.observation import HUD,VERSION
from valorant_lab.navigation.policy import B003_SHA


def prepare(collection,panel_path,qualification,output):
    q=json.loads(qualification.read_text(encoding='utf-8'))
    if q['status']!='complete' or q['success']!=q['completed'] or q['completed']<40 or q['false_arrivals']:
        raise ValueError('Independent teacher traversal gate has not passed')
    if any(x['longest_no_progress_seconds']>3 or x['recovery_count'] for x in q['episodes']):
        raise ValueError('Unqualified stalls/recovery behavior')
    panel=json.loads(panel_path.read_text(encoding='utf-8'));tasks={x['id']:x for x in panel['tasks']}
    if len(tasks)>256 or any(t['split']!='train' for t in tasks.values()):raise ValueError('Train-only collection required')
    result=json.loads((collection/'result.json').read_text(encoding='utf-8'))
    if result['status']!='complete' or result.get('controller','A')!='A':raise ValueError('Only complete qualified A collections')
    output.mkdir(parents=True,exist_ok=False);episodes=[];rejected=[]
    for row in result['episodes']:
        t=tasks[row['id']]
        if (not row['strict_success'] or row['false_arrival'] or row['recovery_count'] or row['longest_no_progress_seconds']>3):
            rejected.append({'id':row['id'],'quality':row});continue
        raw=collection/row['id']/'public-trajectory.npz'
        with np.load(raw,allow_pickle=False) as f:d={k:f[k] for k in f.files}
        # Qualification of the FAMILY is necessary, episode quality is additional.
        # Invalid localization/wait/recovery windows are context, not good actions.
        expert=d['label_eligible']&d['valid'];d['expert']=expert;d['phase']=np.where(expert,2,0).astype(np.uint8)
        dest=output/(row['id']+'.npz');np.savez_compressed(dest,**d)
        episodes.append({'id':row['id'],'split':'train','group_id':t['group_id'],'family':t['family'],
            'source':'verified_rule_A','approved':True,'quality':row,'raw_sha256':file_sha(raw),
            'file':dest.name,'sha256':file_sha(dest),'frames':len(d['actions']),'expert_frames':int(expert.sum())})
    manifest={'schema':'navigation-trajectories-v1','hud':HUD,'observation':VERSION,'parent_sha256':B003_SHA,
        'qualification_sha256':file_sha(qualification),'task_panel_sha256':file_sha(panel_path),
        'collection_result_sha256':file_sha(collection/'result.json'),'episodes':episodes,'rejected':rejected,
        'source_note':'verified rule control; NEVER relabel as human demonstrations'}
    path=output/'manifest.json';path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    ds=NavigationDataset(path)
    for i in range(len(ds.episodes)):ds.episode(i)
    print(json.dumps({'accepted':len(episodes),'rejected':len(rejected),'expert_frames':sum(x['expert_frames'] for x in episodes),'manifest_sha256':file_sha(path)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('collection','panel','qualification','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.collection,a.panel,a.qualification,a.output)
