"""Train-only nearest-state label audit, with actual complete visual histories.

No nearest neighbour is an actor or a proposed expert label. This diagnoses
whether the frozen representation conflates old skills and new corrections.
"""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','feature-cache','cache-source','checkpoint','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-sha',required=True)
    p.add_argument('--seconds',type=int,default=600)
    a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=900:raise ValueError('Fresh bounded audit required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,atomic_json
    a.output.mkdir();start=time.monotonic();torch.set_num_threads(4)
    data=NavigationDataset(a.manifest,cache_mib=0)
    if len(data.episodes)!=361 or any(e['split']!='train' for e in data.episodes):
        raise ValueError('Expected exact audited train dataset')
    model=load_direct_policy(a.checkpoint,a.model_sha,'cuda').requires_grad_(False).eval()
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    values=[];indices=[];labels=[];previous=[];goals=[];queries=[];parts=[]
    handle=model.fusion.register_forward_hook(lambda module,args,out:parts.append(out.detach()))
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if time.monotonic()-start>a.seconds:raise TimeoutError('Representation audit budget')
            d=data.episode(i);state=None
            selected=np.flatnonzero(d['expert']&d['valid'])
            for lo in range(0,len(d['actions']),40):
                hi=min(lo+40,len(d['actions']));parts.clear()
                def t(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
                out=model(t(features[i][lo:hi]).float(),t(d['minimap'][lo:hi].transpose(0,3,1,2)),
                          t(d['goals'][lo:hi]).float(),t(d['previous_actions'][lo:hi]).long(),
                          t(d['dt'][lo:hi,None]).float(),state=state,valid=t(d['valid'][lo:hi]),encoded=True)
                state=out.state;z=torch.cat(parts).cpu().numpy()
                if z.shape!=(hi-lo,256):raise ValueError('Unexpected frozen representation shape')
                for j in selected[(selected>=lo)&(selected<hi)]:
                    row=len(values);values.append(z[j-lo]);indices.append((i,int(j)))
                    labels.append(d['actions'][j]);previous.append(d['previous_actions'][j]);goals.append(d['goals'][j])
                    if e['id'].startswith('correction-r56collection-') and j in selected[:5]:queries.append(row)
            if i%40==0:atomic_json(a.output/'progress.json',dict(episodes=i+1,total=361,seconds=time.monotonic()-start))
    handle.remove()
    z=np.asarray(values);prev=np.asarray(previous);g=np.asarray(goals);y=np.asarray(labels)
    old=np.asarray([not data.episodes[i]['id'].startswith('correction-r56collection-') for i,j in indices])
    report=[]
    for q in queries:
        qi,qj=indices[q];qd=data.episode(qi)
        distance=np.sqrt(np.mean((z-z[q])**2,axis=1))
        cosine=(z@z[q])/(np.linalg.norm(z,axis=1)*np.linalg.norm(z[q])+1e-12)
        candidates={}
        for kind,mask in [('old_all',old),('old_same_previous',old&np.all(prev==prev[q],axis=1))]:
            pool=np.flatnonzero(mask);chosen=pool[np.argsort(distance[pool])[:3]];rows=[]
            for k in chosen:
                ki,kj=indices[k];kd=data.episode(ki)
                rows.append(dict(episode=data.episodes[ki]['id'],frame=kj,action=y[k].tolist(),previous=prev[k].tolist(),
                                 latent_rms=float(distance[k]),cosine=float(cosine[k]),
                                 goal_max_abs=float(np.max(np.abs(g[k]-g[q]))),
                                 rgb_mean_abs=float(np.abs(kd['rgb'][kj].astype(float)-qd['rgb'][qj]).mean()),
                                 minimap_mean_abs=float(np.abs(kd['minimap'][kj].astype(float)-qd['minimap'][qj]).mean()),
                                 equal_public_inputs=bool(np.array_equal(kd['rgb'][kj],qd['rgb'][qj])
                                   and np.array_equal(kd['minimap'][kj],qd['minimap'][qj])
                                   and np.array_equal(g[k],g[q]) and np.array_equal(prev[k],prev[q])),
                                 same_action=bool(np.array_equal(y[k,:4],y[q,:4]))))
            candidates[kind]=rows
        report.append(dict(episode=data.episodes[qi]['id'],frame=qj,action=y[q].tolist(),previous=prev[q].tolist(),neighbours=candidates))
    result=dict(status='complete',model_sha256=a.model_sha,manifest_sha256=file_sha(a.manifest),
                optimizer_updates=0,engine_games=0,episodes=len(data.episodes),expert_frames=len(values),queries=report,
                seconds=time.monotonic()-start,
                limitation='Latent proximity is not proof of identical observations or irreducible conflict; no labels changed or exported for learning.')
    atomic_json(a.output/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='queries'}))


if __name__=='__main__':main()
