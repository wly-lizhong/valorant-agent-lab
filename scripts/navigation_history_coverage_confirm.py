"""Frozen unused TRAIN-state confirmation, not final test or expert admission."""
import argparse,json,os,time
from pathlib import Path
from contextlib import nullcontext
import numpy as np


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','frozen','original-rollouts','baseline','candidate','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--baseline-sha',required=True);p.add_argument('--candidate-sha',required=True);a=p.parse_args()
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.history_context import TrainHistoryContext
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    import cv2,torch
    cv2.setNumThreads(1);torch.set_num_threads(4);a.output.mkdir();start=time.monotonic();data=NavigationDataset(a.manifest)
    frozen=json.loads(a.frozen.read_text());assert frozen['manifest_sha256']==file_sha(data.path)
    sources=frozen['groups']['confirmation'];assert len(sources)==8
    learned={x['task']['id'] for x in frozen['groups']['learning']};assert not learned & {x['task']['id'] for x in sources}
    models={'baseline':load_direct_policy(a.baseline,a.baseline_sha,'cuda'),'candidate':load_direct_policy(a.candidate,a.candidate_sha,'cuda'),'teacher':None}
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');rows=[]
    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for source in sources:
                task=source['task'];d=data.episode(source['index']);truth=json.loads((a.original_rollouts/task['id']/'diagnostics.json').read_text())
                assert len(truth)==len(d['actions'])
                for kind,model in models.items():
                    context=TrainHistoryContext(data.episodes[source['index']],d,source['cut'],40,truth)
                    result=run_episode(env,a.root,graph,{**task,'max_sim_seconds':25},a.output/kind/task['id'],start+360,model=model,collect=True,history_context=context)
                    rows.append(dict(controller=kind,id=task['id'],result=result))
    totals={k:sum(r['result']['strict_success'] for r in rows if r['controller']==k) for k in models}
    (a.output/'result.json').write_text(json.dumps(dict(status='complete',rows=rows,totals=totals,learning_updates=0,independent_model_score=None,elapsed_seconds=time.monotonic()-start),indent=2))
    print(json.dumps(totals))


if __name__=='__main__':main()
