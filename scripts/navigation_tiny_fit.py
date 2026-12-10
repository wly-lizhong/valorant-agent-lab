"""Bounded train-only diagnostic: audit recorded facts, then fit four clips.

Not a new generalization candidate. Uses the unchanged BC objective and real
whole-prefix memory. Never loads development or confirmation data.
"""
import argparse,json,random,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','checkpoint','feature-cache','cache-source','output','recipe'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-sha',required=True)
    a=p.parse_args();cfg=json.loads(a.recipe.read_text())
    if (cfg['purpose']!='train_pipeline_diagnostic' or not 1<=cfg['max_updates']<=384
            or not 0<cfg['train_seconds']<=600 or len(cfg['families'])!=4):
        raise ValueError('Unregistered diagnostic bounds')
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,apply,atomic_json
    from valorant_lab.navigation.policy import masked_bc_loss
    from valorant_lab.navigation.fit_audit import audit_execution,action_metrics,tiny_fit_gate
    from valorant_lab.navigation.observation import HUD,VERSION
    start=time.monotonic();updates=0;presented=0
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    if not torch.cuda.is_available():raise RuntimeError('Cloud CUDA diagnostic only')
    try:
        data=NavigationDataset(a.manifest,split='train');audit=[];selected=[]
        for i,e in enumerate(data.episodes):
            d=data.episode(i);folder=(data.path.parent/e['file']).parent
            row=audit_execution(d,json.loads((folder/'actor.json').read_text()),json.loads((folder/'diagnostics.json').read_text()))
            row.update(id=e['id'],family=e['family']);audit.append(row)
        for family in cfg['families']:
            candidates=[i for i,e in enumerate(data.episodes) if e['family']==family]
            if not candidates:raise ValueError('Missing registered tiny-fit family')
            # Frozen deterministic first approved whole trajectory, no model-based
            # cherry-picking. Every chosen clip must contain turning and parking.
            i=candidates[0];d=data.episode(i);m=d['expert']&d['valid'];y=d['actions']
            if not (m&(y[:,3]!=4)).any() or not (m&(y[:,:2]==0).all(1)&(y[:,3]==4)).any():
                raise ValueError('Registered tiny-fit clip lacks turning or stopping')
            selected.append(i)
        atomic_json(a.output/'alignment.json',{'episodes':audit,'frames':sum(x['frames'] for x in audit),
            'missing_truth_prefix_frames':sum(x['truth_missing_prefix_frames'] for x in audit),
            'optimizer_updates':0,'split':'train'})
        # Hard yaw execution gate uses engine truth solely for diagnostics.
        if max(x['truth_yaw_error_degrees']['max'] or 0 for x in audit)>.01:
            raise ValueError('Executed yaw differs from label; do not train through alignment failure')
        model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
        features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
        windows=[w for w in data.windows(40) if w[0] in selected]
        counts={data.episodes[i]['family']:data.episodes[i]['expert_frames'] for i in selected}
        weights={f:sum(counts.values())/(len(counts)*n) for f,n in counts.items()}
        frozen={'recipe':cfg,'selected':[data.episodes[i] for i in selected],'manifest_sha256':file_sha(a.manifest),
            'parent_sha256':a.model_sha,'cache_identity_sha256':file_sha(a.feature_cache/'identity.json'),
            'windows':windows,'prefix':'full real prefix; context labels masked; teacher actual previous actions',
            'optimizer':'fresh AdamW; no inherited moments','gate':'all_joint>=.98, nonzero_yaw_exact/direction>=.95, stop_F1>=.95, changes_joint>=.90 twice',
            'promotion_allowed':False}
        atomic_json(a.output/'frozen-inputs.json',frozen)
        def assess():
            model.eval();ys=[];ps=[];prev=[];expert=[];valid=[];rows=[]
            with torch.inference_mode():
                for i in selected:
                    d=data.episode(i);state=None;parts=[]
                    for lo in range(0,len(d['actions']),40):
                        hi=min(lo+40,len(d['actions']))
                        _,batch=batch_arrays(data,features,[(i,lo,hi)],weights)
                        out=apply(model,move(batch,'cuda'),state,labels=False);state=out.state
                        parts.append(out.actions[0].cpu().numpy())
                    pred=np.concatenate(parts)
                    values=(d['actions'],pred,d['previous_actions'],d['expert'],d['valid'])
                    rows.append({'id':data.episodes[i]['id'],'metrics':action_metrics(*values)})
                    for dest,val in zip((ys,ps,prev,expert,valid),values):dest.append(val)
            return {'aggregate':action_metrics(*[np.concatenate(v) for v in (ys,ps,prev,expert,valid)]),'episodes':rows}
        memory=list(model.memory.parameters());ids={id(p) for p in memory}
        new=[p for p in model.parameters() if p.requires_grad and id(p) not in ids]
        opt=torch.optim.AdamW([{'params':new,'lr':cfg['new_lr']},{'params':memory,'lr':cfg['memory_lr']}],weight_decay=.01)
        baseline=assess();history=[dict(updates=0,assessment=baseline)]
        atomic_json(a.output/'history.json',history)
        rng=random.Random(cfg['seed']);order=[];gate_count=0;losses=[];train_start=time.monotonic()
        stop='update_limit'
        for update in range(1,cfg['max_updates']+1):
            if time.monotonic()-train_start>=cfg['train_seconds']:stop='wall_limit';break
            while len(order)<4:
                shuffled=windows.copy();rng.shuffle(shuffled);order.extend(shuffled)
            batch=order[:4];del order[:4]
            warm,main=batch_arrays(data,features,batch,weights);warm,main=move(warm,'cuda'),move(main,'cuda')
            model.train();state=None
            if warm['valid'].shape[1]:
                with torch.no_grad():state=apply(model,warm,labels=False).state
            opt.zero_grad(set_to_none=True);out=apply(model,main,state)
            loss=masked_bc_loss(out,main['actions'],main['expert'],main['valid'],main['weights'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diagnostic loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite diagnostic gradient')
            opt.step();updates=update;presented+=int((main['expert']&main['valid']).sum());losses.append(float(loss.detach()))
            if update%32==0:
                assessment=assess();passed=tiny_fit_gate(assessment['aggregate']);gate_count=gate_count+1 if passed else 0
                history.append(dict(updates=update,expert_presentations=presented,loss=float(np.mean(losses)),assessment=assessment,
                    elapsed_train_seconds=time.monotonic()-train_start))
                atomic_json(a.output/'history.json',history);losses=[]
                atomic_json(a.output/'status.json',{'phase':'tiny_fit','updates':update,'gate':passed,'elapsed_seconds':time.monotonic()-start})
                if gate_count>=2:stop='tiny_fit_gate_twice';break
        torch.cuda.synchronize();elapsed_train=time.monotonic()-train_start
        final=assess();cp=a.output/'diagnostic-last.pt'
        torch.save({'schema':model.schema,'hud':HUD,'observation':VERSION,'architecture':model.architecture,
            'input_channels':model.input_channels,'seed':cfg['seed'],'model':model.state_dict(),'optimizer':opt.state_dict(),
            'config':cfg,'updates':updates,'expert_presentations':presented,'parent_sha256':a.model_sha,
            'data_sha256':file_sha(a.manifest),'diagnostic_only':True},cp)
        result={'status':'complete','purpose':cfg['purpose'],'stop_reason':stop,'updates':updates,
            'expert_presentations':presented,'train_seconds_including_checks':elapsed_train,
            'elapsed_seconds':time.monotonic()-start,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
            'selected_ids':[data.episodes[i]['id'] for i in selected],'baseline':baseline,'final':final,
            'checkpoint':str(cp),'checkpoint_sha256':file_sha(cp),'diagnostic_gate':tiny_fit_gate(final['aggregate']),
            'promotion_allowed':False,'independent_evaluation':False}
        atomic_json(a.output/'result.json',result);atomic_json(a.output/'status.json',{'phase':'complete','updates':updates})
        print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','final')}));return 0
    except BaseException as exc:
        (a.output/'first-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        atomic_json(a.output/'result.json',{'status':'failed','error':str(exc),'updates':updates,'expert_presentations':presented,
            'elapsed_seconds':time.monotonic()-start});return 1


if __name__=='__main__':raise SystemExit(main())
