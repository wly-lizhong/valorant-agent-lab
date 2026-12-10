"""Bounded paired real teacher responses, with controlled windows unlabelled."""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from valorant_lab.navigation.angular_context import TrainAngularContext,task_sha
from valorant_lab.navigation.data import NavigationDataset,file_sha,verify_extension
from valorant_lab.navigation.fit_audit import audit_execution


def select_tasks(panel,old):
    if panel.get('split')!='train':raise ValueError('Train sources only')
    lookup={e['id']:e for e in old.episodes};chosen=[]
    for family in ('branch-0','branch-1','branch-2','branch-3'):
        tasks=sorted([t for t in panel['tasks'] if t['family']==family and not t.get('events')],key=lambda t:t['id'])[:8]
        if len(tasks)!=8:raise ValueError('Insufficient preregistered branch sources')
        for t in tasks:
            e=lookup.get(t['id'])
            if (t['split']!='train' or e is None or e['split']!='train' or not e['approved']
                    or not e['quality']['strict_success'] or e['quality']['false_arrival']
                    or e['group_id']!=t['group_id'] or e['family']!=family):
                raise ValueError('Unapproved or mismatched teacher source')
        chosen.extend(tasks)
    if len({t['id'] for t in chosen})!=32:raise ValueError('Duplicate source')
    return chosen


def integrity_gate(row,data,actors,diagnostics,case,arm):
    context=row['angular_context']
    if (context['source_task_sha256']!=task_sha(case) or context['arm']!=arm
            or context['controlled_frames_expert'] is not False or row['split']!='train'
            or row['controller']!='angular-context-teacher'):
        raise ValueError('Angular identity boundary failed')
    audit=audit_execution(data,actors,diagnostics)
    if audit['truth_missing_prefix_frames'] or audit['truth_yaw_error_degrees']['max']>.02:
        raise ValueError('Actual complete turn execution differs from labels')
    expected=TrainAngularContext(case,arm)
    if {int(k):v for k,v in context['planned_windows'].items()}!=expected.schedule:
        raise ValueError('Unfrozen intervention schedule')
    controlled=np.zeros(len(data['actions']),bool)
    for r in context['records']:
        if not r['eligible']:continue
        i=r['step'];controlled[i]=True
        if not np.array_equal(data['actions'][i],r['executed']):raise ValueError('Intervention not actually executed')
        suggested=np.asarray(r['suggested']);actual=data['actions'][i]
        if not np.array_equal(np.delete(actual,3),np.delete(suggested,3)):
            raise ValueError('Angular intervention changed movement or buttons')
        if arm=='clean' and not np.array_equal(actual,suggested):raise ValueError('Clean control changed action')
        if arm=='perturbed' and (actual[3] not in (1,2,6,7) or actual[3]==suggested[3]):
            raise ValueError('Perturbed arm did not produce bounded different yaw')
    if (controlled.sum()!=context['applied'] or data['expert'][controlled].any()
            or np.any(data['phase'][controlled]!=0) or data['expert'][data['phase']!=2].any()
            or not np.array_equal(controlled,[r['angular_controlled'] for r in actors])):
        raise ValueError('Controlled windows leaked into expert labels')
    return audit


def quality_gate(row,data):
    return bool(row['strict_success'] and not row['false_arrival'] and not row['recovery_interventions']
        and row['longest_no_displacement_seconds']<=3 and not row['stationary_oscillation_seconds']
        and data['valid'].all() and row['angular_context']['applied']>=1 and int(data['expert'].sum())>10)


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','panel','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=1000);a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=1000:raise ValueError('Fresh bounded output required')
    a.output.mkdir(parents=True);began=time.monotonic();rows=[];arms={k:{} for k in ('clean','perturbed')}
    def save(n,value):(a.output/n).write_text(json.dumps(value,indent=2),encoding='utf-8')
    try:
        from valorant_lab.navigation.direct_rollout import run_episode
        from valorant_lab.navigation.planning import CorridorGraph
        from valorant_lab.env import ValorantNavigationEnv
        from valorant_lab.cloud import graphics_check,gpu_display
        import cv2
        cv2.setNumThreads(1)
        old=NavigationDataset(a.manifest);tasks=select_tasks(json.loads(a.panel.read_text()),old)
        lookup={e['id']:e for e in old.episodes}
        save('frozen.json',dict(schema='paired-angular-collection-v1',tasks=tasks,old_manifest_sha256=file_sha(old.path),
            source_panel_sha256=file_sha(a.panel),max_games=64,max_seconds=a.seconds,min_matched_pairs=24,
            intervention_expert=False,optimizer_updates=0))
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for idx,task in enumerate(tasks):
                    for arm in (('clean','perturbed') if idx%2==0 else ('perturbed','clean')):
                        folder=a.output/arm/task['id'];context=TrainAngularContext(task,arm)
                        row=run_episode(env,a.root,graph,task,folder,began+a.seconds,collect=True,angular_context=context)
                        raw=folder/'trajectory.npz'
                        with np.load(raw,allow_pickle=False) as f:data={k:f[k] for k in f.files}
                        audit=integrity_gate(row,data,json.loads((folder/'actor.json').read_text()),
                            json.loads((folder/'diagnostics.json').read_text()),task,arm)
                        passed=quality_gate(row,data)
                        record=dict(id=task['id'],arm=arm,qualified=passed,result=row,execution_audit=audit,
                            expert_frames=int(data['expert'].sum()),controlled_frames=context.receipt()['applied'])
                        rows.append(record);arms[arm][task['id']]=record
                        save('progress.json',dict(completed=len(rows),expected=64,qualified=sum(r['qualified'] for r in rows)))
        matched=[t for t in tasks if all(arms[k][t['id']]['qualified'] for k in arms)]
        if len(matched)<24:
            save('result.json',dict(status='quality_gate_failed',rows=rows,matched_pairs=len(matched),
                optimizer_updates=0,elapsed_seconds=time.monotonic()-began));return 0
        reports={}
        for arm in arms:
            folder=a.output/'datasets'/arm;folder.mkdir(parents=True);episodes=[]
            for e in old.episodes:
                dest=folder/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],dest);episodes.append({**e,'file':dest.name})
            for task in matched:
                record=arms[arm][task['id']];raw=a.output/arm/task['id']/'trajectory.npz';source=lookup[task['id']]
                new_id='angular-'+arm+'-'+task['id'];dest=folder/(new_id+'.npz');os.link(raw,dest)
                with np.load(raw,allow_pickle=False) as d:n=len(d['actions'])
                episodes.append(dict(id=new_id,file=dest.name,split='train',group_id=source['group_id'],
                    family='angular-response',source_family=source['family'],approved=True,source='verified_rule_A',
                    quality=record['result'],sha256=file_sha(raw),frames=n,expert_frames=record['expert_frames'],
                    admission_kind='qualified_teacher_rollout',teacher_result_sha256=file_sha(raw.parent/'result.json'),
                    source_task_sha256=task_sha(task),source_partition_sha256=file_sha(a.output/'frozen.json'),
                    angular_context=record['result']['angular_context']))
            manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
            manifest.update(episodes=episodes,parent_manifest_sha256=file_sha(old.path),rejected=[],
                angular_identity=dict(version=TrainAngularContext.version,arm=arm,controlled_frames_expert=False,
                    paired_source_ids=[t['id'] for t in matched],collection_sha256=file_sha(a.output/'frozen.json')))
            mp=folder/'manifest.json';mp.write_text(json.dumps(manifest,indent=2));new=NavigationDataset(mp);verify_extension(new,old)
            for i in range(len(new.episodes)):new.episode(i)
            reports[arm]=dict(episodes=len(episodes),expert_frames=sum(e['expert_frames'] for e in episodes),
                new_expert_frames=sum(e['expert_frames'] for e in episodes[len(old.episodes):]),manifest_sha256=file_sha(mp))
        save('result.json',dict(status='complete',rows=rows,matched_pairs=len(matched),arms=reports,
            optimizer_updates=0,elapsed_seconds=time.monotonic()-began))
        return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        save('result.json',dict(status='failed',error=str(e),completed=len(rows),elapsed_seconds=time.monotonic()-began));return 1


if __name__=='__main__':raise SystemExit(main())
