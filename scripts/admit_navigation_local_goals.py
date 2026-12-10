"""Append verified actual short-goal rollouts without changing old labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import NavigationDataset,file_sha,verify_extension


def main():
    p=argparse.ArgumentParser()
    for n in ('old-manifest','panel','rollouts','output','qualification'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--resume-ancestor',type=Path,
        help='Exact older parent dataset; verify old snapshot extends it before constructing the new direct extension')
    a=p.parse_args();old=NavigationDataset(a.old_manifest)
    ancestor=NavigationDataset(a.resume_ancestor) if a.resume_ancestor else old
    if a.resume_ancestor:verify_extension(old,ancestor)
    panel=json.loads(a.panel.read_text());result=json.loads((a.rollouts/'result.json').read_text())
    scheme=panel.get('sampling_scheme','large-bearing-local-goal-v1')
    if scheme not in ('large-bearing-local-goal-v1','small-bearing-continuous-train-goal-v1'):
        raise ValueError('Unknown local-goal curriculum')
    expected_pairs,minimum_per_pair=(32,3) if scheme=='small-bearing-continuous-train-goal-v1' else (16,6)
    qualified=json.loads(a.qualification.read_text())
    if (panel['split']!='train' or len(panel['tasks'])!=128 or result['status']!='complete'
            or result['controller']!='A-continuous-teacher' or result['completed']!=128
            or qualified['completed']<16 or qualified['success']!=qualified['completed'] or qualified['false_arrivals']):
        raise ValueError('Teacher qualification/panel incomplete')
    tasks={x['id']:x for x in panel['tasks']};groups={x['group_id'] for x in old.episodes}
    if len(tasks)!=128 or len({r['id'] for r in result['episodes']})!=128:raise ValueError('Duplicate/missing task')
    accepted=[];rejected=[];coverage={}
    for row in result['episodes']:
        task=tasks[row['id']]
        if task['split']!='train' or task['group_id'] not in groups:raise ValueError('Non-train source')
        path=a.rollouts/row['id']/'trajectory.npz'
        with np.load(path,allow_pickle=False) as d:
            good=(row['strict_success'] and not row['false_arrival'] and row['recovery_interventions']==0
                and row['max_segment_no_progress_seconds']<=3 and row['stationary_oscillation_seconds']==0
                and d['valid'].all() and (d['expert'] & d['valid']).any())
            if not good:rejected.append(dict(id=row['id'],reason=row['reason']));continue
            n=len(d['actions']);expert=int((d['expert']&d['valid']).sum())
        key=(task['sampling_segment'],task['local_goal_pair'])
        coverage[key]=coverage.get(key,0)+1
        accepted.append(dict(id=row['id'],split='train',group_id=task['group_id'],family=task['family'],approved=True,
            source='verified_rule_A',quality=row,sha256=file_sha(path),frames=n,expert_frames=expert,
            admission_kind='qualified_teacher_rollout',teacher_result_sha256=file_sha(a.rollouts/row['id']/'result.json'),
            source_task_sha256=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest(),source_partition_sha256=file_sha(a.panel)))
    # Every predeclared segment/distance pair must remain represented; successes
    # alone do not authorize a lopsided or different curriculum.
    if len(accepted)<112 or len(coverage)!=expected_pairs or min(coverage.values())<minimum_per_pair:
        raise ValueError('Insufficient actual short-goal coverage: '+json.dumps({'accepted':len(accepted),'counts':{str(k):v for k,v in coverage.items()},'rejected':rejected}))
    a.output.mkdir(parents=True,exist_ok=False);episodes=[]
    for e in old.episodes:
        dest=a.output/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],dest);episodes.append({**e,'file':dest.name})
    for e in accepted:
        dest=a.output/(e['id']+'.npz');os.link(a.rollouts/e['id']/'trajectory.npz',dest);episodes.append({**e,'file':dest.name})
    manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
    # A checkpoint may use the older dataset. This is an explicit, verified
    # direct extension of that exact ancestor, retaining the complete newer
    # snapshot too. Neither old manifest nor checkpoint identity is rewritten.
    manifest.update(parent_manifest_sha256=file_sha(ancestor.path),episodes=episodes,rejected=rejected,
        preserved_snapshot_manifest_sha256=file_sha(old.path),
        local_goal_identity=dict(panel_sha256=file_sha(a.panel),teacher_qualification_sha256=file_sha(a.qualification),
            result_sha256=file_sha(a.rollouts/'result.json'),minimum_per_pair=minimum_per_pair,sampling_scheme=scheme))
    path=a.output/'manifest.json';path.write_text(json.dumps(manifest,indent=2));data=NavigationDataset(path);verify_extension(data,ancestor)
    for i in range(len(data.episodes)):data.episode(i)
    report=dict(status='complete',accepted=len(accepted),rejected=rejected,counts={str(k):v for k,v in coverage.items()},
        total_trajectories=len(episodes),expert_frames=sum(e['expert_frames'] for e in episodes),manifest_sha256=file_sha(path))
    (a.output/'admission.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
