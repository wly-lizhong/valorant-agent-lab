"""Read-only audit of a frozen correction run; no optimizer or game actions."""
import argparse,hashlib,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--feature-cache',type=Path);p.add_argument('--cache-source',type=Path)
    p.add_argument('--models',type=Path)
    a=p.parse_args()
    if a.output.exists() or not 1<=a.seconds<=180:raise ValueError('Fresh bounded diagnostic required')
    if bool(a.feature_cache)!=bool(a.cache_source):raise ValueError('Explicit cache identity pair required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.training import reuse_features,atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.parking import PARKING_LOGIT
    start=time.monotonic();torch.set_num_threads(4);a.output.mkdir()
    frozen=json.loads((a.run/'frozen.json').read_text());fit=json.loads((a.run/'fit/frozen-inputs.json').read_text())
    admission=json.loads((a.run/'admission.json').read_text());mp=Path(admission['ancestry'][-1]['path'])
    assert file_sha(mp)==frozen['manifest_sha256'];data=NavigationDataset(mp,cache_mib=0)
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    admitted,_=verify_correction_admission(data,a.run/'admission.json',fit['admission']['admission_sha256'])
    assert len(data.episodes)==admission['total_episodes'] and all(e['split']=='train' for e in data.manifest['episodes'])
    oldmp=Path(admission['ancestry'][0]['path']);assert file_sha(oldmp)==admission['ancestry'][0]['sha256']
    old_ids={e['id'] for e in json.loads(oldmp.read_text())['episodes']}
    new={i for i,e in enumerate(data.episodes) if e['id'] not in old_ids};assert new==admitted
    plan=json.loads((a.run/'fit/batch-plan.json').read_text())
    assert hashlib.sha256(json.dumps(plan).encode()).hexdigest()==fit['batch_plan_sha256']
    completed=json.loads((a.run/'fit/result.json').read_text())['updates'];plan=plan[:completed]
    weights=family_weights(data);records={};counts=np.zeros((2,3),np.int64);weighted=np.zeros((2,3));yaw_counts=np.zeros((2,9),np.int64)
    for i,e in enumerate(data.episodes):
        if time.monotonic()-start>a.seconds:raise TimeoutError('Audit wall budget')
        # File hash was verified by NavigationDataset. Metadata audit avoids
        # decoding old RGB; actual model inputs below use the full validator.
        with np.load(mp.parent/e['file'],allow_pickle=False) as z:
            actions=z['actions'];previous=z['previous_actions'];expert=z['expert'];valid=z['valid'];phase=z['phase']
        mask=expert&valid
        assert int(mask.sum())==e['expert_frames'] and not np.any(expert&(phase!=2))
        assert np.array_equal(previous[1:],actions[:-1])
        mass=mask*weights[e['family']]*event_multipliers(actions,previous,expert,valid,8)
        group=int(i in new);records[i]=(actions,mask,mass)
        counts[group]+=np.bincount(actions[mask,0],minlength=3)
        weighted[group]+=np.bincount(actions[:,0],weights=mass,minlength=3)
        yaw_counts[group]+=np.bincount(actions[mask,3],minlength=9)
    presentations=np.zeros((2,3),np.int64);effective=np.zeros((2,3));seen={i:np.zeros(len(records[i][0]),np.int64) for i in new}
    for batch in plan:
        assert len(batch)==4 and all(q[0] not in new for q in batch[:3]) and batch[3][0] in new
        for i,lo,hi in batch:
            actions,mask,mass=records[i];g=int(i in new);m=mask[lo:hi]
            presentations[g]+=np.bincount(actions[lo:hi][m,0],minlength=3)
            effective[g]+=.5/4/fit['normalizers'][g][0]*np.bincount(actions[lo:hi,0],weights=mass[lo:hi],minlength=3)
            if i in seen:seen[i][lo:hi]+=m
    result=dict(status='running',optimizer_updates=0,engine_episodes=0,manifest_sha256=file_sha(mp),batch_plan_sha256=fit['batch_plan_sha256'],
        completed_updates=completed,forward_class_counts=counts.tolist(),event_family_weighted_mass=weighted.tolist(),
        actual_forward_presentations=presentations.tolist(),effective_ce_coefficients=effective.tolist(),yaw_counts=yaw_counts.tolist(),
        correction_sources=[dict(id=data.episodes[i]['id'],family=data.episodes[i]['family'],
            backward_frames=[dict(frame=int(j),presentations=int(seen[i][j])) for j in np.flatnonzero(records[i][1]&(records[i][0][:,0]==2))]) for i in sorted(new)])
    assert int(presentations.sum())==json.loads((a.run/'fit/result.json').read_text())['raw_expert_presentations']
    atomic_json(a.output/'mass.json',result)
    models=json.loads((a.models or a.run/'models.json').read_text());loaded={name:load_direct_policy(Path(v['path']),v['sha256'],'cuda').requires_grad_(False).eval() for name,v in models.items()}
    cache=a.feature_cache or Path(json.loads((a.run/'feature-cache/result.json').read_text())['cache'])
    features=reuse_features(next(iter(loaded.values())),data,cache,a.cache_source or a.run/'source',a.run/'source')
    details=[]
    with torch.inference_mode():
        for i in sorted(new):
            if time.monotonic()-start>a.seconds:raise TimeoutError('Audit wall budget')
            d=data.episode(i);states={name:None for name in loaded};rows={name:[] for name in loaded}
            for lo in range(0,len(d['actions']),40):
                hi=min(lo+40,len(d['actions']))
                def t(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
                x=t(features[i][lo:hi]).float();mm=t(d['minimap'][lo:hi].transpose(0,3,1,2));g=t(d['goals'][lo:hi]).float()
                prev=t(d['previous_actions'][lo:hi]).long();dt=t(d['dt'][lo:hi,None]).float();valid=t(d['valid'][lo:hi]);labels=t(d['actions'][lo:hi]).long()
                for name,m in loaded.items():
                    before=states[name];m.eval();out=m(x,mm,g,prev,dt,state=before,valid=valid,encoded=True);states[name]=out.state
                    m.train();tf=m(x,mm,g,prev,dt,state=before,valid=valid,encoded=True,labels=labels,travel_training=True)
                    assert all(torch.equal(v,w) for v,w in zip(out.state,tf.state))
                    free_logits=[v[0].cpu().numpy() for v in out.logits];tf_logits=[v[0].cpu().numpy() for v in tf.logits];pred=out.actions[0].cpu().numpy()
                    park=(out.parking_logits[0]>=PARKING_LOGIT).cpu().numpy()
                    for j in range(lo,hi):
                        if not d['expert'][j] or not d['valid'][j]:continue
                        label=d['actions'][j];k=j-lo
                        if label[0]!=2 and label[3] not in (0,8) and not (label[0]!=0 and d['previous_actions'][j,0]==0):continue
                        def probs(logit):
                            v=np.exp(logit-logit.max());return (v/v.sum()).astype(float).tolist()
                        rows[name].append(dict(frame=j,label=label.tolist(),previous=d['previous_actions'][j].tolist(),prediction=pred[k].tolist(),
                            goals=d['goals'][j].astype(float).tolist(),parking=bool(park[k]),forward_logits=free_logits[0][k].astype(float).tolist(),
                            forward_probs=probs(free_logits[0][k]),yaw_logits=free_logits[3][k].astype(float).tolist(),
                            yaw_probs=probs(free_logits[3][k]),teacher_yaw_probs=probs(tf_logits[3][k]),presentations=int(seen[i][j])))
            details.append(dict(id=data.episodes[i]['id'],models=rows))
    assert all(file_sha(Path(v['path']))==v['sha256'] for v in models.values()) and file_sha(mp)==frozen['manifest_sha256']
    result.update(status='complete',model_identities=models,elapsed_seconds=time.monotonic()-start,
        head_parameters={name:dict(forward_bias=m.heads[0].bias.cpu().tolist(),forward_row_norm=m.heads[0].weight.norm(dim=1).cpu().tolist()) for name,m in loaded.items()},
        limitation='Train-only exact-history/logit audit; no autonomous improvement claim; old RGB not decompressed for metadata counts.')
    atomic_json(a.output/'details.json',details);atomic_json(a.output/'result.json',result)
    print(json.dumps({k:result[k] for k in ('status','elapsed_seconds','forward_class_counts','actual_forward_presentations','effective_ce_coefficients')}))


if __name__=='__main__':main()
