"""Zero-update train-state/time transfer diagnostic, not independent navigation.

Select before inspecting outcomes. The new group was not in the eight history
corrections, though its original teacher trajectories are existing TRAIN data.
Teacher suffixes remain unadmitted; no diagnostic model action becomes expert.
"""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
from navigation_history_probe import select_sources


def select_groups(panel,data):
    old=select_sources(panel,data)
    old_ids={s['task']['id'] for s in old}
    new=select_sources({**panel,'tasks':[t for t in panel['tasks'] if t['id'] not in old_ids]},data)
    if old_ids & {s['task']['id'] for s in new}:
        raise ValueError('History correction groups overlap')
    return {'old':old,'new':new}


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','panel','original-rollouts','parent','candidate','output'):
        p.add_argument('--'+n,type=Path,required=True)
    for n in ('parent-sha','candidate-sha'):p.add_argument('--'+n,required=True)
    p.add_argument('--seconds',type=int,default=750);a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=750:raise ValueError('Fresh bounded diagnostic required')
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
        data=NavigationDataset(a.manifest);panel=json.loads(a.panel.read_text());groups=select_groups(panel,data)
        models={'parent':load_direct_policy(a.parent,a.parent_sha,'cuda'),
                'candidate':load_direct_policy(a.candidate,a.candidate_sha,'cuda'),'teacher':None}
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        conditions=[('old',20,('parent','candidate')),('new',40,('parent','candidate','teacher'))]
        frozen=dict(schema='history-transfer-diagnostic-v1',manifest_sha256=file_sha(a.manifest),panel_sha256=file_sha(a.panel),
            parent_sha256=a.parent_sha,candidate_sha256=a.candidate_sha,groups=groups,conditions=conditions,
            max_games=40,max_seconds=a.seconds,learning_updates=0,expert_data_admitted=False,
            distinction='all sources train; new means not in eight history corrections, not sealed or fully unseen trajectories')
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2))
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for group,hold,actors in conditions:
                    for source in groups[group]:
                        task=source['task'];i=source['index'];d=data.episode(i)
                        truth=json.loads((a.original_rollouts/task['id']/'diagnostics.json').read_text())
                        if len(truth)!=len(d['actions']):raise ValueError('Missing complete source truth')
                        for kind in actors:
                            condition=f'{group}-hold{hold}-{kind}';dest=a.output/condition/task['id']
                            context=TrainHistoryContext(data.episodes[i],d,source['cut'],hold,truth)
                            case={**task,'max_sim_seconds':min(25,task.get('max_sim_seconds',25))}
                            result=run_episode(env,a.root,graph,case,dest,began+a.seconds,
                                model=models[kind],device='cuda',collect=True,history_context=context)
                            with np.load(dest/'trajectory.npz',allow_pickle=False) as saved:
                                if saved['expert'][:context.resume_step].any() or (kind!='teacher' and saved['expert'].any()):
                                    raise ValueError('Diagnostic/context action entered expert labels')
                            rows.append(dict(condition=condition,source_id=task['id'],result=result))
                            (a.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),max_games=40)))
        totals={condition:dict(completed=sum(r['condition']==condition for r in rows),
            success=sum(r['result']['strict_success'] for r in rows if r['condition']==condition),
            false_arrivals=sum(r['result']['false_arrival'] for r in rows if r['condition']==condition))
            for condition in sorted({r['condition'] for r in rows})}
        passed=(totals['new-hold40-candidate']['success']>=6 and
            totals['new-hold40-candidate']['success']-totals['new-hold40-parent']['success']>=3 and
            totals['old-hold20-candidate']['success']>=6 and totals['new-hold40-teacher']['success']>=7 and
            not any(t['false_arrivals'] for t in totals.values()))
        result=dict(status='complete',rows=rows,totals=totals,transfer_gate=passed,learning_updates=0,
            elapsed_seconds=time.monotonic()-began,independent_model_score=None,expert_data_admitted=False)
        (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}));return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        (a.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(e),completed=len(rows),elapsed_seconds=time.monotonic()-began)))
        return 1


if __name__=='__main__':raise SystemExit(main())
