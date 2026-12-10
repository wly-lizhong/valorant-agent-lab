"""Public-observation parking substitution. Diagnostic only, never BC/default."""
import argparse,json,os,time,traceback
from pathlib import Path
from contextlib import nullcontext


class ParkingComponentProbe:
    diagnostic_only=True
    controller_label='DIAGNOSTIC public-radius parking substitution (not learned)'
    conditioning='direct-goal-v1'

    def __init__(self,model,control_stop_radius):
        if control_stop_radius!=.5:raise ValueError('Frozen v5 control stop margin required; not the scoring radius')
        self.model=model;self.control_stop_radius=control_stop_radius;self.records=[]

    def __call__(self,rgb,minimap,goals,previous,dt,**kwargs):
        if kwargs.get('labels') is not None:raise ValueError('Diagnostic is not a training policy')
        import torch
        from valorant_lab.navigation.policy import NavigationOutput
        from valorant_lab.navigation.observation import NOOP
        out=self.model(rgb,minimap,goals,previous,dt,**kwargs)
        # Existing public metric/radius only. No map, true pose, teacher or
        # temporal shortcut; the underlying memory consumes every actual frame.
        inside=(goals[...,2]*25<=self.control_stop_radius)
        actions=torch.where(inside[...,None],torch.tensor(NOOP,device=out.actions.device),out.actions)
        self.records.append(dict(inside=inside.detach().cpu().tolist(),
            original=out.actions.detach().cpu().tolist(),executed=actions.detach().cpu().tolist()))
        return NavigationOutput(out.logits,actions,out.state)


def main():
    p=argparse.ArgumentParser()
    for n in ('root','panel','checkpoint','baseline','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--model-sha',required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve diagnostics')
    import cv2,torch
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    from valorant_lab.navigation.data import file_sha
    cv2.setNumThreads(1);torch.set_num_threads(4);a.output.mkdir();start=time.monotonic();rows=[]
    def save(n,v):(a.output/n).write_text(json.dumps(v,indent=2))
    try:
        panel=json.loads(a.panel.read_text());baseline=json.loads((a.baseline/'result.json').read_text())
        if panel['split']!='dev' or len(panel['tasks'])!=16 or baseline['model_sha256']!=a.model_sha:
            raise ValueError('Fixed dev and baseline identity required')
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        stop_radius=graph.data['controller_stop_radius']
        save('frozen.json',dict(schema='parking-component-diagnostic-v2',model_sha256=a.model_sha,
            panel_sha256=file_sha(a.panel),max_games=16,max_seconds=360,learning_updates=0,train_eligible=False,
            independent_model=False,threshold=stop_radius,threshold_source='existing v5 controller_stop_radius; scoring tolerance unchanged'))
        model=ParkingComponentProbe(load_direct_policy(a.checkpoint,a.model_sha,'cuda'),stop_radius)
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for case in panel['tasks']:
                    model.records=[];folder=a.output/case['id']
                    result=run_episode(env,a.root,graph,case,folder,start+360,model=model)
                    actors=json.loads((folder/'actor.json').read_text());old=json.loads((a.baseline/case['id']/'actor.json').read_text())
                    valid=[i for i,r in enumerate(actors) if r['pose']['valid']]
                    if len(valid)!=len(model.records):raise ValueError('Diagnostic intervention chronology mismatch')
                    changed=[i for i,r in zip(valid,model.records) if r['original']!=r['executed']]
                    first=changed[0] if changed else len(actors)
                    prefix_equal=(len(old)>=first and all(x['action']==y['action'] for x,y in zip(actors[:first],old[:first])))
                    if not prefix_equal:raise ValueError('Pre-intervention actions differ from frozen baseline')
                    if not changed and len(old)!=len(actors):raise ValueError('Unmodified episode length differs')
                    detail=dict(controller=model.controller_label,model_sha256=a.model_sha,learning_updates=0,
                        train_eligible=False,model_independent_success=None,altered_windows=len(changed),
                        first_altered_step=first if changed else None,pre_intervention_actions_equal=True,records=model.records)
                    (folder/'intervention.json').write_text(json.dumps(detail))
                    rows.append(dict(id=case['id'],result=result,altered_windows=len(changed),
                        first_altered_step=first if changed else None,pre_intervention_actions_equal=True))
                    save('progress.json',dict(completed=len(rows),expected=16))
        save('result.json',dict(status='complete',episodes=rows,success=sum(r['result']['strict_success'] for r in rows),
            false_arrivals=sum(r['result']['false_arrival'] for r in rows),model_independent_success=None,
            baseline_success=baseline['success'],model_sha256=a.model_sha,learning_updates=0,train_eligible=False,
            controller=model.controller_label,elapsed_seconds=time.monotonic()-start))
        return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc());save('result.json',dict(status='failed',error=str(e),completed=len(rows),learning_updates=0));return 1


if __name__=='__main__':raise SystemExit(main())
