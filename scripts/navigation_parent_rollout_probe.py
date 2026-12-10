"""TRAIN-only autonomous retention audit. Policy actions are never experts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def qualifies(result, rows):
    return (result['strict_success'] and not result['false_arrival'] and not result['recovery_interventions']
        and result['longest_no_progress_seconds'] <= 3
        and result['total_absolute_turn_degrees'] <= 360
        and bool(rows) and all(r['valid'] for r in rows))


def agreement(rows, name):
    # The last window may be replaced by the task's truthful terminal release.
    usable=[r for r in rows[:-1] if r['valid']]
    if not usable:return dict(frames=0,agreement=None,first_divergence=None,forward_to_noop=0)
    actual=np.asarray([r['actual'] for r in usable]);prediction=np.asarray([r['predictions'][name]['action'] for r in usable])
    equal=(actual[:,:4]==prediction[:,:4]).all(1)
    differences=np.flatnonzero(~equal)
    stops=(actual[:,0]==1)&(prediction[:,:2]==0).all(1)&(prediction[:,3]==4)
    forward_divergence=[]
    for r in usable:
        p=np.asarray(r['predictions']['parent']['p_forward']);q=np.asarray(r['predictions'][name]['p_forward'])
        forward_divergence.append(float((p*(np.log(np.maximum(p,1e-12))-np.log(np.maximum(q,1e-12)))).sum()))
    return dict(frames=len(usable),agreement=float(equal.mean()),different_frames=int((~equal).sum()),
        first_divergence=None if not len(differences) else usable[int(differences[0])],
        forward_to_noop=int(stops.sum()),mean_forward_kl=float(np.mean(forward_divergence)))


class Shadow:
    def __init__(self, models):
        self.models=models;self.states={k:None for k in models};self.rows=[]

    def observe(self,obs,features,executed,*,valid,label_valid):
        import torch
        if label_valid:raise ValueError('Autonomous state must not be expert-labelled')
        row=dict(frame=obs.frame_id,actual=list(executed),previous=list(obs.previous_action),valid=valid,
                 features=features.tolist(),predictions={})
        if valid:
            def t(x):return torch.as_tensor(np.array(x,copy=True),device='cuda')
            with torch.inference_mode():
                feature=self.models['parent'].encode(t(obs.rgb.transpose(2,0,1))[None])[None]
                for name,m in self.models.items():
                    out=m(feature,t(obs.minimap.transpose(2,0,1))[None,None],t(features).float()[None,None],
                          t(obs.previous_action).long()[None,None],t([obs.dt]).float()[None,None],
                          state=self.states[name],encoded=True)
                    self.states[name]=out.state
                    row['predictions'][name]=dict(action=out.actions[0,0].cpu().tolist(),
                        p_forward=out.logits[0][0,0].softmax(-1).cpu().tolist())
        self.rows.append(row)


def main():
    p=argparse.ArgumentParser()
    for k in ('root','panel','models','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel-sha',required=True);p.add_argument('--seconds',type=int,default=720)
    a=p.parse_args();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha(a.panel)==a.panel_sha and 0<a.seconds<=720 and not a.output.exists()
    panel=json.loads(a.panel.read_text());cfg=json.loads(a.models.read_text())
    assert len(panel['tasks'])==32 and all(t['split']=='train' and not t.get('events') for t in panel['tasks'])
    assert len({t['id'] for t in panel['tasks']})==32 and set(cfg)=={'parent','anchor','coverage'}
    import torch,cv2
    torch.set_num_threads(4);cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    models={k:load_direct_policy(Path(v['path']),v['sha256'],'cuda') for k,v in cfg.items()}
    for m in models.values():
        assert all(torch.equal(v,m.vision.state_dict()[k]) for k,v in models['parent'].vision.state_dict().items())
        m.requires_grad_(False)
    a.output.mkdir();start=time.monotonic();results=[];admitted=[];qualified_rows={k:[] for k in models}
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
        for case in panel['tasks']:
            probe=Shadow(models);dest=a.output/case['id']
            result=run_episode(env,a.root,graph,case,dest,start+a.seconds,model=models['parent'],
                               device='cuda',collect=True,observation_probe=probe)
            metrics={k:agreement(probe.rows,k) for k in models}
            if metrics['parent']['frames'] and metrics['parent']['different_frames']:
                (dest/'first-error-shadow.json').write_text(json.dumps(probe.rows))
                raise ValueError('Untouched shadow does not match actual parent policy')
            with np.load(dest/'trajectory.npz',allow_pickle=False) as raw:
                assert not raw['expert'].any() and not np.any(raw['phase']==2)
                assert len(raw['actions'])==len(probe.rows)
                assert np.array_equal(raw['actions'],np.asarray([x['actual'] for x in probe.rows]))
                assert np.array_equal(raw['previous_actions'][1:],raw['actions'][:-1])
            (dest/'shadow.json').write_text(json.dumps(probe.rows))
            ok=qualifies(result,probe.rows)
            row=dict(id=case['id'],source_group=case.get('source_group_id',case.get('group_id')),
                     result=result,qualified_as_policy_reference=ok,expert_frames=0,models=metrics)
            results.append(row)
            if ok:
                admitted.append(dict(id=case['id'],file=case['id']+'/trajectory.npz',sha256=sha(dest/'trajectory.npz'),
                    frames=len(probe.rows),reference_frames=len(probe.rows)-1,expert_frames=0,split='train',
                    source='frozen_parent_autonomous',source_model_sha256=cfg['parent']['sha256'],
                    result_sha256=sha(dest/'result.json'),actor_sha256=sha(dest/'actor.json'),source_group=row['source_group']))
                for k in models:qualified_rows[k].extend(probe.rows[:-1])
            (a.output/'progress.json').write_text(json.dumps(dict(completed=len(results),success=sum(x['result']['strict_success'] for x in results),qualified=len(admitted))))
    # Aggregate explicitly without dropping an extra terminal from joined rows.
    aggregate={k:agreement(rows+[dict(valid=False)],k) for k,rows in qualified_rows.items()}
    manifest=dict(schema='navigation-policy-retention-context-v1',split='train',episodes=admitted,
        source_model_sha256=cfg['parent']['sha256'],source_panel_sha256=a.panel_sha,expert_frames=0,
        intended_use='soft_policy_reference_only_not_expert',model_outputs_executed='parent_only',
        qualification='strict success,no false arrival,no recovery,stall<=3s,turn<=360deg,all poses valid',
        optimizer_updates=0)
    (a.output/'reference-context-manifest.json').write_text(json.dumps(manifest,indent=2))
    assert all(sha(Path(v['path']))==v['sha256'] for v in cfg.values())
    result=dict(status='complete',completed=len(results),success=sum(x['result']['strict_success'] for x in results),
        qualified=len(admitted),reference_frames=sum(x['reference_frames'] for x in admitted),expert_frames=0,
        aggregate=aggregate,episodes=results,models=cfg,model_unchanged=True,optimizer_updates=0,
        source_panel_sha256=a.panel_sha,reference_manifest_sha256=sha(a.output/'reference-context-manifest.json'),
        elapsed_seconds=time.monotonic()-start,
        limitation='Parent TRAIN visitation and shadow agreement; neither new expert labels nor candidate autonomous success')
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('status','success','qualified','reference_frames','aggregate','elapsed_seconds')}))


if __name__=='__main__':main()
