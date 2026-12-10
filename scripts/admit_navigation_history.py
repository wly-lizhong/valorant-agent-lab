"""Matched real short/long neutral-history teacher suffixes; old data immutable."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from valorant_lab.navigation.data import NavigationDataset,file_sha,verify_extension


def suffix_gate(row,data,hold):
    context=row['history_context'];start=context['resume_step']
    if (row['controller']!='controlled-history-teacher' or not row['replay_verified']
            or not row['strict_success'] or row['false_arrival'] or row['recovery_interventions']
            or row['longest_no_displacement_seconds']>3 or row['stationary_oscillation_seconds']
            or context['neutral_windows']!=hold or context['controlled_frames_expert'] is not False
            or not data['valid'].all() or data['expert'][:start].any()
            or data['expert'][data['phase']!=2].any() or int(data['expert'].sum())<10):
        raise ValueError('Teacher history suffix not qualified')
    if not np.array_equal(data['previous_actions'][1:],data['actions'][:-1]):
        raise ValueError('Actual history alignment lost')
    return start


def main():
    p=argparse.ArgumentParser()
    for n in ('old-manifest','short','long','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();old=NavigationDataset(a.old_manifest);lookup={e['id']:e for e in old.episodes}
    if a.output.exists():raise ValueError('Preserve previous dataset')
    results={k:json.loads((path/'result.json').read_text()) for k,path in [('short',a.short),('long',a.long)]}
    if not all(r['status']=='complete' for r in results.values()) or not results['long']['history_specific_gate']:
        raise ValueError('Controlled history diagnosis did not pass')
    accepted={};source_sets=[]
    for name,path,hold in [('short',a.short,1),('long',a.long,40)]:
        rows=[r for r in results[name]['rows'] if r['condition']=='teacher-hold'+str(hold)];items=[]
        if len(rows)!=8 or len({r['source_id'] for r in rows})!=8:raise ValueError('Exactly eight matched sources required')
        for record in rows:
            row=record['result'];source=lookup[record['source_id']]
            if source['split']!='train':raise ValueError('Train-only extension')
            raw=path/record['condition']/source['id']/'trajectory.npz'
            with np.load(raw,allow_pickle=False) as f:d={k:f[k] for k in f.files}
            prefix=suffix_gate(row,d,hold)
            if row['history_context']['source_sha256']!=source['sha256']:raise ValueError('Prefix source changed')
            new_id='history-'+name+'-'+source['id']
            task_identity=hashlib.sha256(json.dumps(row['history_context'],sort_keys=True).encode()).hexdigest()
            items.append((raw,dict(id=new_id,split='train',group_id=source['group_id'],family='history-resume',source_family=source['family'],
                approved=True,source='verified_rule_A',quality=row,sha256=file_sha(raw),frames=len(d['actions']),expert_frames=int(d['expert'].sum()),
                admission_kind='qualified_teacher_rollout',teacher_result_sha256=file_sha(raw.parent/'result.json'),
                source_task_sha256=task_identity,source_partition_sha256=file_sha(path/'frozen.json'),automatic_prefix_frames=prefix,
                history_context=row['history_context'])))
        accepted[name]=items;source_sets.append({r['source_id'] for r in rows})
    if source_sets[0]!=source_sets[1]:raise ValueError('Unmatched paired states')
    a.output.mkdir();reports={}
    for name,items in accepted.items():
        folder=a.output/name;folder.mkdir();episodes=[]
        for e in old.episodes:
            dest=folder/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],dest);episodes.append({**e,'file':dest.name})
        for raw,e in items:
            dest=folder/(e['id']+'.npz');os.link(raw,dest);episodes.append({**e,'file':dest.name})
        manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
        manifest.update(episodes=episodes,parent_manifest_sha256=file_sha(old.path),rejected=[],
            history_identity=dict(version='actual-neutral-history-v1',arm=name,controlled_prefix_expert=False,
                old_dataset_sha256=file_sha(old.path),paired_source_ids=sorted(source_sets[0])))
        mp=folder/'manifest.json';mp.write_text(json.dumps(manifest,indent=2));new=NavigationDataset(mp);verify_extension(new,old)
        for i in range(len(new.episodes)):new.episode(i)
        reports[name]=dict(episodes=len(episodes),new_episodes=len(items),expert_frames=sum(e['expert_frames'] for e in episodes),
            new_expert_frames=sum(e['expert_frames'] for _,e in items),context_frames=sum(e['automatic_prefix_frames'] for _,e in items),manifest_sha256=file_sha(mp))
    report=dict(status='complete',arms=reports,old_data_unchanged=True,source_split='train',family='history-resume (same added family in both arms)',
        expert_budget_rule='equal total expert presentations at 12 times smaller dataset; cap actual mask, max2000updates',learning_updates=0)
    (a.output/'admission.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
