"""One bounded state-breadth extension, preserving factual context and labels."""
import argparse,hashlib,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from navigation_history_probe import select_sources
from admit_navigation_history import suffix_gate


def select_coverage(panel,data):
    remaining=list(panel['tasks']);groups=[]
    for _ in range(5):
        group=select_sources({**panel,'tasks':remaining},data);groups.append(group)
        chosen={s['task']['id'] for s in group};remaining=[t for t in remaining if t['id'] not in chosen]
    return {'learning':[s for group in groups[:4] for s in group],'confirmation':groups[4]}


def check_context(row,source):
    context=row['history_context']
    if (row['id']!=source['task']['id'] or context['source_sha256']!=source['source_sha256']
            or context['prefix_frames']!=source['cut'] or context['neutral_windows']!=40
            or row['controller']!='controlled-history-teacher' or not row['replay_verified']):
        raise ValueError('Cached teacher context identity mismatch')


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','panel','original-rollouts','r13-probe','r14-probe','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=360);a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=360:raise ValueError('Fresh bounded coverage collection required')
    from valorant_lab.navigation.data import NavigationDataset,file_sha,verify_extension
    from valorant_lab.navigation.history_context import TrainHistoryContext
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    import cv2
    cv2.setNumThreads(1);a.output.mkdir();began=time.monotonic();rows=[]
    try:
        old=NavigationDataset(a.manifest);panel=json.loads(a.panel.read_text());groups=select_coverage(panel,old)
        frozen=dict(schema='history-state-breadth-v1',groups=groups,manifest_sha256=file_sha(a.manifest),
            panel_sha256=file_sha(a.panel),neutral_windows=40,max_new_games=16,max_seconds=a.seconds,
            confirmation_is_train_state_diagnostic=True,learning_updates=0)
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2));cached={}
        for path,condition in ((a.r13_probe,'teacher-hold40'),(a.r14_probe,'new-hold40-teacher')):
            prior=json.loads((path/'result.json').read_text())
            if prior['status']!='complete':raise ValueError('Cannot reuse incomplete teacher evidence')
            for r in prior['rows']:
                if r['condition']==condition:
                    if r['source_id'] in cached:raise ValueError('Duplicate cached context')
                    cached[r['source_id']]=(path/condition/r['source_id'],r['result'],path/'frozen.json')
        if len(cached)!=16:raise ValueError('Exactly sixteen frozen teacher contexts should be reused')
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');items=[];new_games=0
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for source in groups['learning']:
                    if time.monotonic()-began>=a.seconds:raise TimeoutError('Collection/admission budget expired')
                    task=source['task'];entry=old.episodes[source['index']];reuse=task['id'] in cached
                    if reuse:folder,row,origin_frozen=cached[task['id']]
                    else:
                        if new_games>=16:raise ValueError('New game cap')
                        d=old.episode(source['index']);truth=json.loads((a.original_rollouts/task['id']/'diagnostics.json').read_text())
                        if len(truth)!=len(d['actions']):raise ValueError('Missing original full truth')
                        context=TrainHistoryContext(entry,d,source['cut'],40,truth);folder=a.output/'collected'/task['id']
                        row=run_episode(env,a.root,graph,{**task,'max_sim_seconds':25},folder,began+a.seconds,
                            model=None,collect=True,history_context=context);new_games+=1;origin_frozen=a.output/'frozen.json'
                    check_context(row,source);raw=folder/'trajectory.npz'
                    with np.load(raw,allow_pickle=False) as f:captured={k:f[k] for k in f.files}
                    prefix=suffix_gate(row,captured,40)
                    e=dict(id='history-long-'+task['id'],split='train',group_id=entry['group_id'],family='history-resume',source_family=entry['family'],
                        approved=True,source='verified_rule_A',quality=row,sha256=file_sha(raw),frames=len(captured['actions']),expert_frames=int(captured['expert'].sum()),
                        admission_kind='qualified_teacher_rollout',teacher_result_sha256=file_sha(folder/'result.json'),
                        source_task_sha256=hashlib.sha256(json.dumps(row['history_context'],sort_keys=True).encode()).hexdigest(),
                        source_partition_sha256=file_sha(origin_frozen),automatic_prefix_frames=prefix,history_context=row['history_context'])
                    items.append((raw,e));rows.append(dict(id=task['id'],reused=reuse,expert_frames=e['expert_frames'],context_frames=prefix,strict_success=row['strict_success']))
                    (a.output/'progress.json').write_text(json.dumps(dict(qualified=len(items),expected=32,new_games=new_games)))
        if len(items)!=32 or new_games!=16:raise ValueError('Incomplete fixed coverage group')
        dataset=a.output/'dataset';dataset.mkdir();episodes=[]
        for e in old.episodes:
            target=dataset/('old-'+e['id']+'.npz');os.link(old.path.parent/e['file'],target);episodes.append({**e,'file':target.name})
        for raw,e in items:
            target=dataset/(e['id']+'.npz');os.link(raw,target);episodes.append({**e,'file':target.name})
        manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
        manifest.update(episodes=episodes,parent_manifest_sha256=file_sha(old.path),rejected=[],history_identity=dict(version='actual-neutral-history-v1',arm='state-breadth32',controlled_prefix_expert=False,old_dataset_sha256=file_sha(old.path)))
        mp=dataset/'manifest.json';mp.write_text(json.dumps(manifest,indent=2));data=NavigationDataset(mp);verify_extension(data,old)
        for i in range(len(data.episodes)):data.episode(i)
        result=dict(status='complete',rows=rows,new_games=new_games,reused=16,episodes=len(episodes),
            expert_frames=sum(e['expert_frames'] for e in episodes),new_expert_frames=sum(e['expert_frames'] for _,e in items),
            manifest_sha256=file_sha(mp),learning_updates=0,elapsed_seconds=time.monotonic()-began)
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}));return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        (a.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(e),qualified=len(rows),new_games=locals().get('new_games',0),elapsed_seconds=time.monotonic()-began)))
        return 1


if __name__=='__main__':raise SystemExit(main())
