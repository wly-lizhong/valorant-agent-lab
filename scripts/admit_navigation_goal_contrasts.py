"""Append only actual qualified teacher contrasts, preserving all old trajectories."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import NavigationDataset,file_sha,verify_extension


def main():
    p=argparse.ArgumentParser()
    for n in ('old-manifest','panel','rollouts','output','qualification'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();old=NavigationDataset(a.old_manifest);panel=json.loads(a.panel.read_text());result=json.loads((a.rollouts/'result.json').read_text())
    qualification=json.loads(a.qualification.read_text())
    if (result['status']!='complete' or result['controller']!='A-continuous-teacher' or result['completed']!=96
        or panel['split']!='train' or qualification['success']!=qualification['completed'] or qualification['completed']<16
        or qualification['false_arrivals']):raise ValueError('Teacher/data qualification incomplete')
    tasks={x['id']:x for x in panel['tasks']};groups={e['group_id'] for e in old.episodes};views={};accepted=[];rejected=[]
    for row in result['episodes']:
        task=tasks[row['id']]
        if task['split']!='train' or task['group_id'] not in groups:raise ValueError('Unapproved source partition')
        path=a.rollouts/row['id']/'trajectory.npz'
        with np.load(path,allow_pickle=False) as d:
            digest=hashlib.sha256(d['rgb'][0].tobytes()+d['minimap'][0].tobytes()).hexdigest()
            views.setdefault(task['contrast_group'],[]).append(dict(id=row['id'],sha256=digest,
                rgb=d['rgb'][0].astype(np.float32),minimap=d['minimap'][0].astype(np.float32),pose=d['public_pose'][0]))
            good=(row['strict_success'] and not row['false_arrival'] and row['recovery_interventions']==0
                and row['max_segment_no_progress_seconds']<=3 and row['stationary_oscillation_seconds']==0 and d['valid'].all())
            if not good:rejected.append(dict(id=row['id'],reason=row['reason']));continue
            n=len(d['actions']);expert=int((d['expert']&d['valid']).sum())
        accepted.append(dict(id=row['id'],split='train',group_id=task['group_id'],family=task['family'],approved=True,
            source='verified_rule_A',quality=row,sha256=file_sha(path),frames=n,expert_frames=expert,
            admission_kind='qualified_teacher_rollout',teacher_result_sha256=file_sha(a.rollouts/row['id']/'result.json'),
            source_task_sha256=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),source_partition_sha256=file_sha(a.panel)))
    checks={}
    for k,group in views.items():
        first=group[0];differences=[]
        for v in group[1:]:
            differences.append(dict(rgb_mean=float(np.abs(v['rgb']-first['rgb']).mean()),
                minimap_mean=float(np.abs(v['minimap']-first['minimap']).mean()),
                position_m=float(np.linalg.norm(v['pose'][:2]-first['pose'][:2])),
                yaw_deg=float(abs((v['pose'][2]-first['pose'][2]+180)%360-180))))
        checks[k]=dict(passed=len(group)==3 and all(d['rgb_mean']<=2 and d['minimap_mean']<=1 and d['position_m']<=.1 and d['yaw_deg']<=1 for d in differences),
            image_sha256=[v['sha256'] for v in group],differences=differences)
    # The initial RGB/minimap must really be the same. Different goals exist
    # only in public goal features, not an accidentally rendered destination.
    if len(checks)!=32 or not all(x['passed'] for x in checks.values()):raise ValueError('Contrast initial views differ')
    nontrivial=[e for e in accepted if tasks[e['id']]['intent']!='already_at_goal']
    if len(nontrivial)<48 or len(accepted)<80:raise ValueError('Insufficient qualified counterfactual coverage')
    a.output.mkdir(parents=True,exist_ok=False);episodes=[]
    for e in old.episodes:
        dest=a.output/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],dest);episodes.append({**e,'file':dest.name})
    for e in accepted:
        dest=a.output/(e['id']+'.npz');os.link(a.rollouts/e['id']/'trajectory.npz',dest);episodes.append({**e,'file':dest.name})
    manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
    manifest.update(parent_manifest_sha256=file_sha(a.old_manifest),episodes=episodes,rejected=rejected,
        contrast_identity=dict(panel_sha256=file_sha(a.panel),teacher_qualification_sha256=file_sha(a.qualification),
            result_sha256=file_sha(a.rollouts/'result.json'),same_view_groups=checks))
    path=a.output/'manifest.json';path.write_text(json.dumps(manifest,indent=2));data=NavigationDataset(path);verify_extension(data,old)
    for i in range(len(data.episodes)):data.episode(i)
    report=dict(status='complete',accepted=len(accepted),nontrivial=len(nontrivial),rejected=rejected,same_view_groups=checks,
        total_trajectories=len(episodes),expert_frames=sum(e['expert_frames'] for e in episodes),manifest_sha256=file_sha(path))
    (a.output/'admission.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='same_view_groups'}))


if __name__=='__main__':main()
