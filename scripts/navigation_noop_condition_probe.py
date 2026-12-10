"""Read-only causal condition interventions; outputs never reach the engine."""
import argparse,json,math,os,time,traceback
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch


def counterfactual_goal(features,*,distance=None,relative_degrees=None):
    """A coherent new public target with fixed pixel-estimated self pose/yaw.

    Diagnostic only: reachability of this hypothetical target is not asserted.
    """
    f=np.array(features,dtype=np.float32,copy=True)
    if f.shape!=(16,) or not np.isfinite(f).all():raise ValueError('Public feature vector required')
    d=float(f[2]*25) if distance is None else float(distance)
    angle=math.atan2(float(f[3]),float(f[4])) if relative_degrees is None else math.radians(relative_degrees)
    if d<0:raise ValueError('Negative target distance')
    yaw=math.atan2(float(f[9]),float(f[10]));bearing=yaw+angle
    f[0:5]=[d*math.cos(angle)/25,d*math.sin(angle)/25,d/25,math.sin(angle),math.cos(angle)]
    f[7]=f[5]+d*math.sin(bearing)/50;f[8]=f[6]-d*math.cos(bearing)/50
    return f


class ConditionProbe:
    diagnostic_only=True
    controller_label='DIAGNOSTIC unmodified model with shadow conditions'
    conditioning='direct-goal-v1'

    def __init__(self,model):
        if model.schema!='navigation-direct-goal-v1':raise ValueError('Frozen original parent required')
        self.model=model;self.calls=0;self.noops=0;self.seen=set();self.rows=[]

    def __call__(self,rgb,minimap,goals,previous,dt,**kwargs):
        if kwargs.get('labels') is not None or goals.shape!=(1,1,16):raise ValueError('Single causal inference only')
        kw=dict(kwargs);encoded=kw.pop('encoded',False)
        feature=rgb if encoded else self.model.encode(rgb[:,0])[:,None]
        out=self.model(feature,minimap,goals,previous,dt,encoded=True,**kw)
        self.calls+=1;f=goals[0,0].detach().cpu().numpy();d=float(f[2]*25)
        actual=out.actions[0,0].detach().cpu().tolist()
        noop=actual==[0,0,0,4,4,0,0,0]
        self.noops=self.noops+1 if noop else 0
        triggers=[]
        if 1<=d<=3 and 'near' not in self.seen:triggers.append('near')
        if d>1 and noop and 'first_noop' not in self.seen:triggers.append('first_noop')
        if d>1 and self.noops==10 and 'sustained_noop' not in self.seen:triggers.append('sustained_noop')
        if triggers and len(self.rows)<3:
            self.seen.update(triggers)
            def brief(pred):
                return dict(action=pred.actions[0,0].detach().cpu().tolist(),
                    forward=pred.logits[0][0,0].softmax(-1).detach().cpu().tolist(),
                    yaw=pred.logits[3][0,0].softmax(-1).detach().cpu().tolist())
            row=dict(call=self.calls-1,triggers=triggers,public_features=f.tolist(),
                     actual=brief(out),distance_counterfactuals=[],bearing_counterfactuals=[],head_conditions=[])
            for value in (.25,.5,.75,1.,1.5,2.,3.,5.,8.):
                target=torch.as_tensor(counterfactual_goal(f,distance=value),device=goals.device)[None,None]
                pred=self.model(feature,minimap,target,previous,dt,encoded=True,**kw)
                row['distance_counterfactuals'].append(dict(distance=value,**brief(pred)))
            for value in (0.,-10.,10.,-30.,30.):
                target=torch.as_tensor(counterfactual_goal(f,relative_degrees=value),device=goals.device)[None,None]
                pred=self.model(feature,minimap,target,previous,dt,encoded=True,**kw)
                row['bearing_counterfactuals'].append(dict(relative_degrees=value,**brief(pred)))
            for mode in (0,1):
                labels=out.actions.clone();labels[...,0]=1;labels[...,1]=0;labels[...,2]=mode
                pred=self.model(feature,minimap,goals,previous,dt,labels=labels,encoded=True,**kw)
                row['head_conditions'].append(dict(forward_condition=1,strafe_condition=0,mode_condition=mode,
                    yaw_argmax=int(pred.logits[3][0,0].argmax()),yaw=pred.logits[3][0,0].softmax(-1).detach().cpu().tolist()))
            self.rows.append(row)
        # All shadow h/c outputs and hypothetical commands are discarded.
        return out


def main():
    p=argparse.ArgumentParser()
    for n in ('root','panel','parent','baseline','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--model-sha',required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh diagnosis required')
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    import cv2
    cv2.setNumThreads(1);torch.set_num_threads(4);a.output.mkdir();start=time.monotonic();rows=[]
    def save(n,v):(a.output/n).write_text(json.dumps(v,indent=2))
    try:
        panel=json.loads(a.panel.read_text());names=('dev-001','dev-002','dev-005','dev-010','dev-013','dev-000','dev-007')
        cases={t['id']:t for t in panel['tasks']}
        if panel['split']!='dev' or any(cases[n]['split']!='dev' for n in names):raise ValueError('Frozen dev diagnostics only')
        model=load_direct_policy(a.parent,a.model_sha,'cuda');graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
        with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
                for name in names:
                    probe=ConditionProbe(model)
                    with torch.inference_mode():result=run_episode(env,a.root,graph,cases[name],a.output/name,start+400,model=probe)
                    old=json.loads((a.baseline/name/'actor.json').read_text());new=json.loads((a.output/name/'actor.json').read_text())
                    if len(old)!=len(new) or any(x['action']!=y['action'] for x,y in zip(old,new)):
                        raise ValueError('Shadow changed actual action sequence')
                    valid=[r['frame'] for r in new if r['pose']['valid']]
                    if len(valid)!=probe.calls:raise ValueError('Causal probe/observation mismatch')
                    for row in probe.rows:row['frame']=valid[row['call']]
                    detail=dict(id=name,diagnostic_only=True,train_eligible=False,actions_unchanged=True,
                                result=result,probe=probe.rows,goal_counterfactual_reachability='not asserted; never executed')
                    (a.output/name/'conditions.json').write_text(json.dumps(detail))
                    rows.append(detail);save('progress.json',dict(completed=len(rows),expected=7))
        save('result.json',dict(status='complete',optimizer_updates=0,model_sha256=a.model_sha,
            train_eligible=False,all_actions_unchanged=True,episodes=rows,elapsed_seconds=time.monotonic()-start))
        return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc());save('result.json',dict(status='failed',error=str(e),completed=len(rows)));return 1


if __name__=='__main__':raise SystemExit(main())
