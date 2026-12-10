"""Paired real train-prefix/neutral-history intervention, zero learning updates.

Whole episodes have teacher-controlled prefixes. None of their scores are
independent-model capability scores. Only actually verified teacher suffixes
may later be considered for a separately registered training dataset.
"""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np


def select_sources(panel,data):
    if panel['split']!='train' or any(t['split']!='train' for t in panel['tasks']):
        raise ValueError('Train panel only')
    lookup={e['id']:(i,e) for i,e in enumerate(data.episodes)};chosen=[];counts={}
    for task in panel['tasks']:
        family=task['family']
        if task.get('events') or family not in ('branch-0','branch-1','branch-2','branch-3') or counts.get(family,0)>=2:continue
        i,e=lookup[task['id']];d=data.episode(i);distance=d['goals'][:,2]*25
        cuts=np.flatnonzero((distance>=1)&(distance<=2)&d['valid']&d['expert']&(d['actions'][:,0]==1)&(np.arange(e['frames'])>=4)&(np.arange(e['frames'])<300))
        if not len(cuts):continue
        chosen.append(dict(task=task,index=i,cut=int(cuts[0]),source_sha256=e['sha256']))
        counts[family]=counts.get(family,0)+1
    if len(chosen)!=8 or set(counts.values())!={2}:raise ValueError('Need two qualified sources per existing train family')
    return chosen


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','panel','original-rollouts','checkpoint','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=600)
    p.add_argument('--condition',choices=('all','teacher-short','model-long'),default='all');a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=900:raise ValueError('Fresh bounded history probe required')
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.history_context import TrainHistoryContext
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    import cv2,torch
    cv2.setNumThreads(1);torch.set_num_threads(4);a.output.mkdir();began=time.monotonic();rows=[]
    try:
        data=NavigationDataset(a.manifest);panel=json.loads(a.panel.read_text());selected=select_sources(panel,data)
        model=load_direct_policy(a.checkpoint,a.model_sha,'cuda');graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        conditions={'all':[('model-hold1',1,False),('model-hold40',40,False),('teacher-hold40',40,True)],
            'teacher-short':[('teacher-hold1',1,True)],'model-long':[('model-hold40',40,False)]}[a.condition]
        frozen=dict(schema='train-history-probe-v1',manifest_sha256=file_sha(a.manifest),panel_sha256=file_sha(a.panel),
            model_sha256=a.model_sha,sources=selected,conditions=[c[0] for c in conditions],
            max_games=8*len(conditions),max_seconds=a.seconds,learning_updates=0,teacher_suffix_not_yet_admitted=True,
            diagnosis_gate='at least two matched sources pass after 1 window but fail after 40; teacher >=7/8, no false arrival')
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2))
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for name,hold,teacher in conditions:
                    for source in selected:
                        task=source['task'];i=source['index'];d=data.episode(i)
                        truth=json.loads((a.original_rollouts/task['id']/'diagnostics.json').read_text())
                        if len(truth)!=len(d['actions']):raise ValueError('Full original teacher truth trace required')
                        context=TrainHistoryContext(data.episodes[i],d,source['cut'],hold,truth)
                        dest=a.output/name/task['id'];dest.parent.mkdir(exist_ok=True)
                        case={**task,'max_sim_seconds':min(25,task.get('max_sim_seconds',25))}
                        result=run_episode(env,a.root,graph,case,dest,began+a.seconds,
                            model=None if teacher else model,device='cuda',collect=True,history_context=context)
                        with np.load(dest/'trajectory.npz',allow_pickle=False) as captured:
                            if captured['expert'][:context.resume_step].any():raise ValueError('Controlled context mislabeled expert')
                            if not teacher and captured['expert'].any():raise ValueError('Model output became expert labels')
                        row=dict(condition=name,source_id=task['id'],result=result);rows.append(row)
                        (a.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),max_games=frozen['max_games'])))
        by={(r['condition'],r['source_id']):r['result'] for r in rows}
        affected=([s['task']['id'] for s in selected if by['model-hold1',s['task']['id']]['strict_success'] and not by['model-hold40',s['task']['id']]['strict_success']] if a.condition=='all' else [])
        teachers=[r['result'] for r in rows if r['condition']=='teacher-hold40']
        result=dict(status='complete',rows=rows,affected=affected,learning_updates=0,
            history_specific_gate=(len(affected)>=2 and sum(r['strict_success'] for r in teachers)>=7 and not any(r['false_arrival'] for r in teachers)) if a.condition=='all' else None,
            elapsed_seconds=time.monotonic()-began,independent_model_score=None)
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
        return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        (a.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(e),completed=len(rows),elapsed_seconds=time.monotonic()-began)))
        return 1


if __name__=='__main__':raise SystemExit(main())
