"""Zero-update decomposition of correction and retention gradients."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','feature-cache','cache-source','models','fit','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh pressure diagnostic output required')
    import torch,numpy as np
    from valorant_lab.navigation.data import NavigationDataset,family_weights,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.retention import retained_correction_loss,retained_margin_barrier
    torch.set_num_threads(4);start=time.monotonic()
    cfg=json.loads((a.fit/'frozen-inputs.json').read_text());spec=json.loads(a.models.read_text())
    if cfg['parent_sha256']!=spec['parent']['sha256'] or cfg['manifest_sha256']!=file_sha(a.manifest):
        raise ValueError('Training input identity mismatch')
    data=NavigationDataset(a.manifest,cache_mib=0)
    if len(data.episodes)!=361 or any(e['split']!='train' for e in data.episodes):raise ValueError('Exact train data required')
    model=load_direct_policy(Path(spec['candidate']['path']),spec['candidate']['sha256'],'cuda').train()
    reference=load_direct_policy(Path(spec['parent']['path']),spec['parent']['sha256'],'cuda').requires_grad_(False).train()
    if model.schema!='navigation-direct-goal-v16':raise ValueError('Frozen-state residual only')
    params=[v for v in model.parameters() if v.requires_grad]
    if sum(v.numel() for v in params)!=70034:raise ValueError('Unexpected gradient scope')
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    view=ValidatedBatchView(data,cache_mib=512);weights=family_weights(data)
    # This is the actual already executed plan and fixed normalizers, not a new sampler.
    plan=json.loads((a.fit/'batch-plan.json').read_text())
    yaw=torch.tensor(json.loads((a.cache_source.parent.parent/'r25-current-failure-correction/learning-r1/fit/frozen-inputs.json').read_text())['yaw_weights'],device='cuda')
    rows=[]
    for index in (0,63,127):
        if time.monotonic()-start>120:raise TimeoutError('Pressure audit budget')
        group=plan[index];warm,b=batch_arrays(view,features,group,weights,memory_only_warmup=True,event_weight=8)
        warm,b=move(warm,'cuda'),move(b,'cuda')
        old=torch.tensor([not data.episodes[q[0]]['id'].startswith('correction-r56collection-') for q in group],device='cuda')
        with torch.no_grad():
            state=warm_memory(model,warm);rs=warm_memory(reference,warm)
            ref=reference(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=rs,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
        out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
        _,parts=retained_correction_loss(out,ref,b['actions'],b['expert'],b['valid'],b['weights'],yaw,old,cfg['normalizers'],1.,anchor_mask=cfg['anchor_mask'])
        losses=dict(correction=.5*parts['correction'],old_ce=.5*parts['old'],kl=parts['kl'],
                    barrier=retained_margin_barrier(out,ref,b['actions'],b['expert'],b['valid'],b['weights'],old))
        gradients={}
        for name,loss in losses.items():
            grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
            gradients[name]=torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p,v in zip(params,grads)])
        g=gradients['correction'];gn=g.norm();terms={}
        for name,v in gradients.items():
            norm=v.norm();dot=torch.dot(g,v)
            terms[name]=dict(loss=float(losses[name].detach()),norm=float(norm),
                             cosine_to_correction=float(dot/(gn*norm+1e-12)),
                             projection_relative_to_correction=float(dot/(gn*gn+1e-12)))
        rows.append(dict(batch=index,terms=terms,new_source=data.episodes[group[-1][0]]['id']))
    pressured=sum(r['terms']['barrier']['projection_relative_to_correction'] < -1. for r in rows)
    atomic_json(a.output,dict(status='complete',rows=rows,optimizer_updates=0,engine_games=0,
                dominated_batches=pressured,remove_barrier_hypothesis=pressured>=2,
                models=spec,manifest_sha256=file_sha(a.manifest),seconds=time.monotonic()-start,
                limitation='First-order local gradient evidence at R71 final weights; no optimization step or gameplay conclusion.'))


if __name__=='__main__':main()
