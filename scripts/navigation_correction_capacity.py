"""Bounded fit on five approved TRAIN suffixes; explicitly NOT an ability test."""
import argparse,json,time,random,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','parent','feature-cache','cache-source','output'):
        p.add_argument('--'+n,type=Path,required=True)
    for n in ('manifest-sha','parent-sha'):p.add_argument('--'+n,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve prior diagnostic outputs')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.travel import frozen_digest,action_supervision
    from valorant_lab.navigation.policy import masked_bc_loss
    from valorant_lab.navigation.fit_audit import action_metrics
    if file_sha(a.manifest)!=a.manifest_sha or file_sha(a.parent)!=a.parent_sha:raise ValueError('Input mismatch')
    if not torch.cuda.is_available():raise RuntimeError('Cloud GPU required')
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    started=time.monotonic();a.output.mkdir();save=lambda n,v:atomic_json(a.output/n,v)
    data=NavigationDataset(a.manifest,split='train',cache_mib=128)
    ids=[i for i,e in enumerate(data.episodes) if e['id'].startswith('correction-r25-')]
    if len(ids)!=5 or sum(data.episodes[i]['expert_frames'] for i in ids)!=113:raise ValueError('Exact audited five corrections required')
    model,transfer=load_direct_policy(a.parent,a.parent_sha,'cpu').with_travel_conditioning(627321)
    model.to('cuda');frozen=frozen_digest(model)
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    weights=family_weights(data);windows=[q for q in data.windows(40) if q[0] in ids]
    # Use exact stored float32 weights, rather than a rounded independent recipe.
    frozen_inputs=json.loads((a.feature_cache.parent/'frozen-inputs.json').read_text())
    yaw=torch.tensor(frozen_inputs['yaw_weights'],dtype=torch.float32,device='cuda')
    params=[v for v in model.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
    frozen_recipe=dict(diagnostic_only=True,parent_sha256=a.parent_sha,manifest_sha256=a.manifest_sha,
        selected=[data.episodes[i]['id'] for i in ids],expert_frames=113,max_updates=128,max_seconds=180,
        lr=1e-4,batch_size=4,sequence_steps=40,event_weight=8,seed=627321,full_actual_prefix=True,
        runtime_override=False,teacher_trajectories_not_autonomous_gameplay=True)
    save('frozen.json',frozen_recipe)
    presented=0;updates=0;history=[];order=[];offset=0;losses=[]
    def evaluate():
        labels=[];predictions=[];previous=[];masks=[];first=[]
        model.eval()
        with torch.no_grad():
            for i in ids:
                d=data.episode(i);state=None;pred=[];logits=[]
                for lo in range(0,len(d['actions']),40):
                    hi=min(lo+40,len(d['actions']));_,b=batch_arrays(data,features,[(i,lo,hi)],weights)
                    b=move(b,'cuda')
                    out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True)
                    state=out.state;pred.append(out.actions[0].cpu().numpy());logits.append(out.logits[0][0].cpu().numpy())
                pred=np.concatenate(pred);fl=np.concatenate(logits);mask=d['expert']&d['valid'];j=int(np.flatnonzero(mask)[0])
                first.append(dict(id=data.episodes[i]['id'],frame=j,forward_correct=bool(pred[j,0]==d['actions'][j,0]),
                    yaw_correct=bool(pred[j,3]==d['actions'][j,3]),label=d['actions'][j].tolist(),prediction=pred[j].tolist(),
                    forward_logits=fl[j].tolist()))
                labels.append(d['actions']);predictions.append(pred);previous.append(d['previous_actions']);masks.append(mask)
        y,pred,prev,mask=map(np.concatenate,(labels,predictions,previous,masks))
        m=action_metrics(y,pred,prev,mask,np.ones(len(mask),bool))
        return dict(updates=updates,presentations=presented,metrics=m,first=first,
                    onsets_correct=sum(q['forward_correct'] for q in first),elapsed_seconds=time.monotonic()-started)
    try:
        history.append(evaluate());save('history.json',history)
        for u in range(128):
            if time.monotonic()-started>=180:break
            if offset>=len(order):order=list(windows);random.Random(627321+u).shuffle(order);offset=0
            group=order[offset:offset+4];offset+=4
            warm,b=batch_arrays(data,features,group,weights,memory_only_warmup=True,event_weight=8)
            warm,b=move(warm,'cuda'),move(b,'cuda');state=warm_memory(model,warm) if warm['valid'].shape[1] else None
            model.train();optimizer.zero_grad(set_to_none=True)
            out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
            mask=action_supervision(b['actions'],b['expert'],b['valid'],b['goals'],mode='all-expert')
            loss=masked_bc_loss(out,b['actions'],mask,b['valid'],b['weights'],yaw)
            if not torch.isfinite(loss):raise FloatingPointError('First nonfinite diagnostic loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError('First nonfinite diagnostic gradient')
            optimizer.step();updates+=1;presented+=int(mask.sum());losses.append(float(loss.detach()))
            if updates%16==0:
                h=evaluate();h.update(loss=float(np.mean(losses[-16:])),gradient_norm=float(norm));history.append(h);save('history.json',history)
                if h['onsets_correct']==5 and h['metrics']['turn']['head_accuracy'][3]>=.9 and h['metrics']['all']['joint_accuracy']>=.95:break
        if history[-1]['updates']!=updates:history.append(evaluate())
        if frozen_digest(model)!=frozen:raise ValueError('Frozen parameters changed')
        # Intentionally unsupported by deployment loader; no promoted model.
        checkpoint=a.output/'diagnostic-only.pt';torch.save(dict(schema='navigation-fit-diagnostic-v1',architecture=model.architecture,
            model=model.state_dict(),recipe=frozen_recipe,updates=updates),checkpoint)
        save('result.json',dict(status='complete',diagnostic_only=True,updates=updates,presentations=presented,
            elapsed_seconds=time.monotonic()-started,checkpoint_sha256=file_sha(checkpoint),frozen_parameters_unchanged=True,
            before=history[0],after=history[-1],stop='fit_gate' if updates<128 and time.monotonic()-started<180 else 'budget',
            gate=history[-1]['onsets_correct']==5 and history[-1]['metrics']['turn']['head_accuracy'][3]>=.9 and history[-1]['metrics']['all']['joint_accuracy']>=.95))
    except BaseException:
        (a.output/'first-error.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
