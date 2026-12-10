"""TRAIN-only no-update check of new-action autoregressive conditioning."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('base','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh audit output required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.conditioning_audit import constant_shift_intervals
    torch.set_num_threads(4);start=time.monotonic();a.output.mkdir()
    r46=a.base/'r46-motion-feasibility';r51=a.base/'r51-isolated-backward-learning'
    r43=a.base/'r43-blockage-correction-fit'
    outcome=json.loads((r51/'summary.json').read_text())
    assert outcome['status']=='complete' and outcome['metrics']['old-train']['retained']==16
    cp=r51/'fit'/outcome['fit']['checkpoint'];cs=outcome['fit']['checkpoint_sha256']
    m=load_direct_policy(cp,cs,'cpu').requires_grad_(False).eval()
    source=json.loads((r43/'models.json').read_text())['parent']
    parent=load_direct_policy(Path(source['path']),source['sha256'],'cpu').requires_grad_(False).eval()
    for name,value in parent.state_dict().items():
        other=m.state_dict()[name]
        if name in ('heads.0.weight','heads.0.bias'):value,other=value[:2],other[:2]
        if not torch.equal(value,other):raise ValueError('Cached fused descriptor source differs')
    audit=json.loads((r46/'audit/result.json').read_text())
    descriptor=r46/'audit/train-descriptors.npz'
    assert audit['source_model']==source and file_sha(descriptor)==audit['descriptor_sha256']
    admission=json.loads((r43/'admission.json').read_text());mp=Path(admission['ancestry'][-1]['path'])
    assert file_sha(mp)==audit['manifest_sha256']==admission['ancestry'][-1]['sha256']
    data=NavigationDataset(mp,cache_mib=0)
    assert len(data.episodes)==359 and all(e['split']=='train' for e in data.episodes)
    by_id={e['id']:i for i,e in enumerate(data.episodes)};episode_cache={};identities=[];labels=[]
    with np.load(descriptor,allow_pickle=False) as cached:
        chosen=np.flatnonzero(cached['backward']);assert len(chosen)==9
        features=np.array(cached['z'][chosen],copy=True)
        for j in chosen:
            name=str(cached['episodes'][j]);frame=int(cached['frame'][j]);index=by_id[name]
            if name not in episode_cache:episode_cache[name]=data.episode(index)
            d=episode_cache[name];assert d['expert'][frame] and d['valid'][frame] and d['phase'][frame]==2
            assert d['actions'][frame,0]==2 and d['goals'][frame,2]*25>.5
            assert data.episodes[index]['group_id']==str(cached['groups'][j])
            identities.append(dict(episode=name,frame=frame));labels.append(d['actions'][frame,:4].tolist())
    y=torch.tensor(labels);z=torch.from_numpy(features).float();modes={}
    with torch.inference_mode():
        for mode in ('free','expert_upstream'):
            conditions=[];logits=[];predictions=[]
            for i,head in enumerate(m.heads):
                value=head(torch.cat([z,*conditions],-1));prediction=value.argmax(-1)
                logits.append(value.numpy());predictions.append(prediction.numpy())
                conditions.append(m.condition[i](prediction if mode=='free' else y[:,i]))
            predicted=np.stack(predictions,-1)
            modes[mode]=dict(head_correct=(predicted==y.numpy()).sum(0).tolist(),
                predictions=predicted.tolist(),logits=[v.tolist() for v in logits])
    assert modes['free']['head_correct'][0]==9
    bounds={str(i):constant_shift_intervals(modes['expert_upstream']['logits'][i],y[:,i].numpy(),identities) for i in range(1,4)}
    evidence=[]
    for name in ('fresh-r38-011','fresh-r38-013'):
        actors=json.loads((r51/'new-train'/name/'actor.json').read_text())
        evidence.append(dict(episode=name,actual_backward_steps=sum(r['action'][0]==2 for r in actors),
            first_invalid=next((r['frame'] for r in actors if not r['pose']['valid']),None)))
    result=dict(status='complete',policy_updates=0,diagnostic_updates=0,engine_episodes=0,
        model_sha256=cs,descriptor_sha256=file_sha(descriptor),manifest_sha256=file_sha(mp),
        cached_representation_verified=True,identities=identities,labels=labels,modes=modes,
        downstream_shift_bounds=bounds,any_constant_shift_impossible=any(v['conflicting_pairs'] for v in bounds.values()),
        actual_execution=evidence,seconds=time.monotonic()-start,
        limitation='Only TRAIN algebra under correct upstream expert labels; no rollout or learned candidate; pairwise pass does not prove feasible embedding.')
    assert file_sha(cp)==cs and file_sha(Path(source['path']))==source['sha256']
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('status','seconds','any_constant_shift_impossible')}))


if __name__=='__main__':main()
