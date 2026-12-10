"""Zero-update TRAIN gradient conflict audit on an already frozen sequence plan."""
import argparse, json, time, hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for key in ('root','run','cache','cache-source','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh bounded diagnostic output required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.retention import retained_correction_loss
    torch.set_num_threads(4);start=time.monotonic();a.output.mkdir()
    save=lambda n,v:atomic_json(a.output/n,v)
    cfg=json.loads((a.run/'fit/frozen-inputs.json').read_text())
    frozen=json.loads((a.run/'frozen.json').read_text());result=json.loads((a.run/'fit/result.json').read_text())
    admission=json.loads((a.run/'admission.json').read_text());mp=Path(admission['ancestry'][-1]['path'])
    if file_sha(mp)!=cfg['manifest_sha256']:raise ValueError('Manifest identity changed')
    data=NavigationDataset(mp,cache_mib=0)
    if len(data.episodes)!=361 or any(e['split']!='train' for e in data.episodes):raise ValueError('Exact train identity required')
    # The run frozen file and result identify both checkpoints; no latest-file selection.
    parent_path=Path(frozen['parent_path']) if 'parent_path' in frozen else a.run.parents[1]/'r54-backward-conditional-residual/fit/checkpoint-last-v12.pt'
    parent=load_direct_policy(parent_path,cfg['parent_sha256'],'cpu').to('cuda')
    candidate=load_direct_policy(a.run/'fit'/result['checkpoint'],result['checkpoint_sha256'],'cpu').to('cuda')
    models={'parent':parent,'candidate':candidate};original={}
    def digest(m):
        h=hashlib.sha256()
        for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    for name,m in models.items():
        original[name]=digest(m);m.requires_grad_(False);m.heads.requires_grad_(True)
    features=reuse_features(parent,data,a.cache,a.cache_source,a.root)
    view=ValidatedBatchView(data,cache_mib=512);weights=family_weights(data)
    plan=json.loads((a.run/'fit/batch-plan.json').read_text())
    if hashlib.sha256(json.dumps(plan).encode()).hexdigest()!=cfg['batch_plan_sha256']:raise ValueError('Frozen plan mismatch')
    recipe_path=Path(frozen['weight_recipe']) if 'weight_recipe' in frozen else a.run.parents[1]/'r25-current-failure-correction/learning-r1/fit/frozen-inputs.json'
    if file_sha(recipe_path)!=cfg['weight_recipe_sha256']:raise ValueError('Frozen loss recipe mismatch')
    yaw=torch.tensor(json.loads(recipe_path.read_text())['yaw_weights'],device='cuda');old_rows=torch.tensor([True,True,True,False],device='cuda')
    save('frozen.json',dict(parent_sha256=cfg['parent_sha256'],candidate_sha256=result['checkpoint_sha256'],manifest_sha256=cfg['manifest_sha256'],plan_sha256=cfg['batch_plan_sha256'],batches=16,max_seconds=180,updates=0,engine_games=0,scope='TRAIN current-label supervised gradients; no actions executed'))
    rows=[];sums={};stored={};prior_ids=set(e['id'] for e in data.episodes if e['id'].startswith(('correction-r41','correction-r42')))
    coverage=torch.zeros(4,device='cuda');coverage_total=0
    def vector(loss,params):return torch.cat([x.flatten() for x in torch.autograd.grad(loss,params,retain_graph=True)]).detach()
    def stats(g,h):
        ng=float(g.norm());nh=float(h.norm());dot=float(torch.dot(g,h))
        return dict(dot=dot,norm_first=ng,norm_second=nh,cosine=dot/max(ng*nh,1e-20),conflicting=bool(dot<0))
    for batch_index,group in enumerate(plan[:16]):
        if time.monotonic()-start>=180:raise TimeoutError('Frozen diagnostic time budget')
        warm,b=batch_arrays(view,features,group,weights,memory_only_warmup=True,event_weight=8)
        warm,b=move(warm,'cuda'),move(b,'cuda')
        with torch.no_grad():
            ref_state=warm_memory(parent,warm) if warm['valid'].shape[1] else None
            parent.train();ref=parent(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=ref_state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
        for name,m in models.items():
            with torch.no_grad():state=warm_memory(m,warm) if warm['valid'].shape[1] else None
            captured=[]
            hook=m.heads[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
            m.train();out=m(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True);hook.remove()
            loss,parts=retained_correction_loss(out,ref,b['actions'],b['expert'],b['valid'],b['weights'],yaw,old_rows,cfg['normalizers'],1.)
            params=list(m.heads.parameters());gnew=vector(.5*parts['correction'],params);gold=vector(.5*parts['old'],params);gkl=vector(parts['kl'],params)
            _,selective=retained_correction_loss(out,ref,b['actions'],b['expert'],b['valid'],b['weights'],yaw,old_rows,cfg['normalizers'],1.,anchor_mask='reference-correct-expert-heads-v1')
            gselected=vector(selective['kl'],params)
            if batch_index==0 and not torch.allclose(vector(loss,params),gnew+gold+gkl,atol=1e-5,rtol=1e-4):
                raise ValueError('Gradient decomposition does not match actual training objective')
            keep=gold+gkl
            rows.append(dict(batch=batch_index,model=name,old_loss=float(parts['old'].detach()),new_loss=float(parts['correction'].detach()),kl=float(parts['kl'].detach()),new_vs_old=stats(gnew,gold),new_vs_retention=stats(gnew,keep)))
            if name not in sums:sums[name]=[torch.zeros_like(gnew) for _ in range(4)]
            for dst,src in zip(sums[name],[gnew,gold,gkl,gselected]):dst.add_(src)
            if name=='parent':
                eligible=b['expert']&b['valid']&old_rows[:,None];coverage_total+=int(eligible.sum())
                for j,logits in enumerate(ref.logits):coverage[j]+=(eligible&(logits.argmax(-1)==b['actions'][:,:,j])).sum()
                z=torch.stack(captured,1).cpu().numpy()
                masks=(b['expert']&b['valid']).cpu().numpy();ys=b['actions'].cpu().numpy();prev=b['previous'].cpu().numpy();goals=b['goals'].cpu().numpy()
                for row,(i,lo,hi) in enumerate(group):
                    mask=masks[row]
                    for j in np.flatnonzero(mask):
                        key=(int(i),int(lo+j));stored[key]=dict(z=z[row,j],label=ys[row,j,:4].tolist(),previous=prev[row,j].tolist(),goal=goals[row,j].tolist(),new=row==3,prior=data.episodes[i]['id'] in prior_ids)
            del out,loss,parts
    gradients={}
    for name,(gn,go,gk,gs) in sums.items():
        gradients[name]=dict(new_vs_old=stats(gn,go),new_vs_retention=stats(gn,go+gk),new_vs_anchor=stats(gn,gk),new_vs_selective_retention=stats(gn,go+gs),new_vs_selective_anchor=stats(gn,gs),conflicting_batches=sum(v['new_vs_retention']['conflicting'] for v in rows if v['model']==name),batches=16)
    near=[];old=[(k,v) for k,v in stored.items() if not v['new']]
    old_z=np.stack([v['z'] for k,v in old]);old_norm=np.linalg.norm(old_z,axis=1)
    for (i,frame),v in stored.items():
        if not v['new'] or frame>=77:continue
        cos=old_z@v['z']/np.maximum(old_norm*np.linalg.norm(v['z']),1e-12)
        for prior in (False,True):
            candidates=[j for j,(k,w) in enumerate(old) if w['prior']==prior]
            if not candidates:continue
            j=max(candidates,key=lambda j:float(cos[j]));(oi,of),o=old[j]
            near.append(dict(id=data.episodes[i]['id'],frame=frame,label=v['label'],previous=v['previous'],nearest_group='prior-recovery' if prior else 'old355',nearest_id=data.episodes[oi]['id'],nearest_frame=of,nearest_label=o['label'],nearest_previous=o['previous'],cosine=float(cos[j]),euclidean=float(np.linalg.norm(v['z']-o['z'])),same_exact_features=bool(np.array_equal(v['z'],o['z'])),goal=v['goal'],nearest_goal=o['goal']))
    assert all(digest(m)==original[name] for name,m in models.items())
    save('result.json',dict(status='complete',optimizer_updates=0,engine_games=0,models_unchanged=True,gradients=gradients,batches=rows,nearest=near,unique_frames=len(stored),selective_anchor_frames=coverage.int().tolist(),old_expert_presentations=coverage_total,elapsed_seconds=time.monotonic()-start,limitation='Gradient opposition is local interference evidence, not proof of representation impossibility or autonomous success. Nearest features from bounded train sample only.'))


if __name__=='__main__':main()
