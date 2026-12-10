"""Same tasks/public input for continuous rule teacher and independent model."""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext


def main():
    p=argparse.ArgumentParser()
    for key in ('root','output','panel'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=900);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--model-sha');p.add_argument('--device',default='cuda');p.add_argument('--collect',action='store_true')
    p.add_argument('--nonbackward-residual-diagnostic',action='store_true')
    p.add_argument('--localization-region',type=Path);p.add_argument('--localization-region-sha')
    p.add_argument('--record-train-context',action='store_true',
        help='Save complete actual autonomous train observations/actions; all model frames unsupervised')
    a=p.parse_args()
    import cv2
    cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.scoring import SCORING_VERSION,SELECTION_VERSION
    from valorant_lab.navigation.direct_metrics import DIRECT_SELECTION_VERSION
    a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[];error=None;model=None
    try:
        panel=json.loads(a.panel.read_text(encoding='utf-8'))
        if panel['schema']!='continuous-navigation-panel-v1' or len(panel['tasks'])>160:raise ValueError('Unbounded/wrong panel')
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        recognition=None
        if a.localization_region or a.localization_region_sha:
            if not (a.localization_region and a.localization_region_sha and a.checkpoint) or a.collect:
                raise ValueError('Recognition candidate requires paired identity and a model; never unverified expert collection')
            from valorant_lab.navigation.localization_region import load_region
            recognition=load_region(a.localization_region,a.localization_region_sha,graph=graph)
        model=None
        if a.checkpoint:
            import torch
            torch.set_num_threads(4)
            from valorant_lab.navigation.direct_actor import load_direct_policy
            model=load_direct_policy(a.checkpoint,a.model_sha,a.device)
        if a.nonbackward_residual_diagnostic:
            if model is None or a.collect or a.record_train_context:
                raise ValueError('Residual ablation is model diagnostic only, never data collection')
            from valorant_lab.navigation.nonbackward_probe import apply_probe,VERSION as ABLATION
            model=apply_probe(model,ABLATION)
        if a.collect and (model is not None or any(t['split']!='train' for t in panel['tasks'])):
            raise ValueError('Only train teacher rollouts may be collected for learning')
        if a.record_train_context and (a.collect or model is None or any(t['split']!='train' for t in panel['tasks'])):
            raise ValueError('Policy context requires a model, train-only sources, and no expert collection flag')
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for case in panel['tasks']:
                    row=run_episode(env,a.root,graph,case,a.output/case['id'],began+a.seconds,
                        model=model,device=a.device,collect=a.collect or a.record_train_context,
                        localization_region=recognition,record_train_context=a.record_train_context);rows.append(row)
                    (a.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),total=len(panel['tasks']),success=sum(r['strict_success'] for r in rows))))
    except BaseException as exc:
        error=str(exc);(a.output/'first-error.txt').write_text(traceback.format_exc())
    result=dict(status='failed' if error else 'complete',error=error,episodes=rows,completed=len(rows),
        success=sum(r['strict_success'] for r in rows),false_arrivals=sum(r['false_arrival'] for r in rows),
        elapsed_seconds=time.monotonic()-began,controller=(getattr(model,'controller_label','N1-independent') if a.checkpoint else 'A-continuous-teacher'),
        diagnostic_only=bool(getattr(model,'diagnostic_only',False)),
        model_sha256=a.model_sha,learning_updates=0,scoring_version=SCORING_VERSION,selection_version=DIRECT_SELECTION_VERSION,
        recorded_data_kind='unsupervised-policy-context' if a.record_train_context else ('teacher' if a.collect else None),
        localization_region_sha256=a.localization_region_sha)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'}));return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
