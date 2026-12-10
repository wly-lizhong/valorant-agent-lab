"""Bounded 20-epoch information-sufficiency probe; no production promotion."""
import argparse,json,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','yaw-manifest','panel','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();deadline=start+900
    import numpy as np,torch
    from valorant_lab.navigation.geometry_diagnostic import GeometryDiagnostic
    from valorant_lab.navigation.policy import masked_bc_loss
    from valorant_lab.navigation.data import NavigationDataset,family_weights,file_sha
    from valorant_lab.navigation.training import yaw_class_balance
    from valorant_lab.navigation.fit_audit import action_metrics
    from valorant_lab.navigation.direct_rollout import run_episode
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.env import ValorantNavigationEnv
    torch.set_num_threads(4);torch.manual_seed(627305);rng=np.random.default_rng(627305)
    try:
        data=NavigationDataset(a.manifest);weights=family_weights(data);arrays={k:[] for k in ('goals','previous_actions','actions','weights')}
        for i,e in enumerate(data.episodes):
            d=data.episode(i);m=d['expert']&d['valid']
            for k in ('goals','previous_actions','actions'):arrays[k].append(d[k][m])
            arrays['weights'].append(np.full(m.sum(),weights[e['family']],np.float32))
        arrays={k:np.concatenate(v) for k,v in arrays.items()};n=len(arrays['actions']);assert n==7256
        def t(x):return torch.as_tensor(x,device='cuda')
        tensors={k:t(v) for k,v in arrays.items()};model=GeometryDiagnostic().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
        _,wy=yaw_class_balance(NavigationDataset(a.yaw_manifest));wy=t(wy);updates=0;presented=0;history=[];learning=time.monotonic()
        frozen=dict(schema=model.schema,diagnostic_only=True,manifest_sha256=file_sha(a.manifest),seed=627305,learning_rate=.001,
            max_epochs=20,max_updates=300,max_train_seconds=120,max_total_seconds=900,batch_frames=512,
            split='train',rgb_used=False,minimap_pixel_pose_used=True,previous_actions='actual',yaw_weights=wy.tolist(),
            sequential_visual_or_memory_claim=False,baseline='r02 mixed visual independent 2/16',dev_panel_sha256=file_sha(a.panel))
        (a.output/'frozen.json').write_text(json.dumps(frozen,indent=2))
        for epoch in range(1,21):
            model.train();losses=[]
            for lo in range(0,n,512):
                if time.monotonic()-learning>120 or updates>=300:raise TimeoutError('Diagnostic train budget')
                if lo==0:order=t(rng.permutation(n))
                ids=order[lo:lo+512];g=tensors['goals'][ids,None];prev=tensors['previous_actions'][ids,None];y=tensors['actions'][ids,None]
                mask=torch.ones((len(ids),1),dtype=torch.bool,device='cuda');out=model(None,None,g,prev,None)
                loss=masked_bc_loss(out,y,mask,mask,tensors['weights'][ids,None],wy)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite geometry diagnostic loss')
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                updates+=1;presented+=len(ids);losses.append(float(loss.detach()))
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),updates=updates,presentations=presented))
            (a.output/'status.json').write_text(json.dumps(dict(phase='diagnostic_training',**history[-1])))
        torch.cuda.synchronize();train_seconds=time.monotonic()-learning;model.eval()
        with torch.inference_mode():pred=model(None,None,tensors['goals'][:,None],tensors['previous_actions'][:,None],None).actions[:,0].cpu().numpy()
        fit=action_metrics(arrays['actions'],pred,arrays['previous_actions'],np.ones(n,bool),np.ones(n,bool))
        cp=a.output/'diagnostic-only.pt';torch.save(dict(schema=model.schema,model=model.state_dict(),frozen=frozen,updates=updates,presentations=presented,diagnostic_only=True),cp)
        panel=json.loads(a.panel.read_text());assert panel['split']=='dev' and len(panel['tasks'])==16
        graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');rows=[]
        (a.output/'status.json').write_text(json.dumps(dict(phase='diagnostic_game_evaluation',updates=updates)))
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for case in panel['tasks']:
                if time.monotonic()>=deadline:raise TimeoutError('Geometry diagnostic wall budget')
                row=run_episode(env,a.root,graph,case,a.output/'episodes'/case['id'],deadline,model=model)
                row.update(controller='diagnostic-geometry-only',rgb_policy_used=False,not_full_visual_candidate=True)
                (a.output/'episodes'/case['id']/'result.json').write_text(json.dumps(row,indent=2));rows.append(row)
        result=dict(status='complete',diagnostic_only=True,model_sha256=file_sha(cp),updates=updates,presentations=presented,train_fit=fit,
            train_seconds=train_seconds,elapsed_seconds=time.monotonic()-start,history=history,episodes=rows,success=sum(x['strict_success'] for x in rows),
            false_arrivals=sum(x['false_arrival'] for x in rows),completed=len(rows),independent_actions=True,rule_rescue=False,
            limitation='No RGB/memory contribution; diagnostic of public geometry information, not a promoted navigation controller')
        (a.output/'result.json').write_text(json.dumps(result,indent=2));return 0
    except BaseException as e:
        (a.output/'first-error.txt').write_text(traceback.format_exc());(a.output/'result.json').write_text(json.dumps(dict(status='failed',error=str(e))));return 1

if __name__=='__main__':raise SystemExit(main())
