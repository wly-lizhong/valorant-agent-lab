"""TRAIN-only terminal label/representation audit, zero optimizer updates."""
import argparse,json,time,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','feature-cache','cache-source','parent','candidate','plan','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('manifest-sha','parent-sha','candidate-sha'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--seconds',type=int,default=240);a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=300:raise ValueError('Fresh bounded audit required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,atomic_json
    from valorant_lab.navigation.reference_retention import base_digest,decode
    from valorant_lab.navigation.supervision import event_multipliers
    from valorant_lab.navigation.parking import PARKING_LOGIT
    from valorant_lab.navigation.observation import NOOP
    if file_sha(a.manifest)!=a.manifest_sha:raise ValueError('Wrong data identity')
    data=NavigationDataset(a.manifest,cache_mib=0)
    if len(data.episodes)!=363 or any(e['split']!='train' for e in data.episodes):raise ValueError('Exact approved TRAIN data required')
    torch.set_num_threads(4);a.output.mkdir();start=time.monotonic()
    parent=load_direct_policy(a.parent,a.parent_sha,'cuda').requires_grad_(False).eval()
    candidate=load_direct_policy(a.candidate,a.candidate_sha,'cuda').requires_grad_(False).eval()
    basis=base_digest(parent)
    if basis!=base_digest(candidate):raise ValueError('Head comparison requires exactly equal inherited representation')
    features=reuse_features(parent,data,a.feature_cache,a.cache_source,a.root);weights=family_weights(data)
    plan=json.loads(a.plan.read_text())['batches'];frequency=[np.zeros(e['frames'],np.int32) for e in data.episodes]
    for batch in plan:
        for i,lo,hi in batch:frequency[i][lo:hi]+=1
    bags={k:[] for k in ('fusion','episode','frame','label','previous','goals','weight','presentations','parent','candidate')};parts=[]
    handle=parent.fusion.register_forward_hook(lambda module,args,out:parts.append(out.detach()))
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if time.monotonic()-start>a.seconds:raise TimeoutError('Terminal audit budget')
            d=data.episode(i);state=None;selected=np.flatnonzero(d['expert']&d['valid'])
            mass=weights[e['family']]*event_multipliers(d['actions'],d['previous_actions'],d['expert'],d['valid'],8)
            for lo in range(0,len(d['actions']),40):
                hi=min(lo+40,len(d['actions']));parts.clear()
                def t(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
                out=parent(t(features[i][lo:hi]).float(),t(d['minimap'][lo:hi].transpose(0,3,1,2)),t(d['goals'][lo:hi]).float(),
                    t(d['previous_actions'][lo:hi]).long(),t(d['dt'][lo:hi,None]).float(),state=state,valid=t(d['valid'][lo:hi]),encoded=True)
                state=out.state;z=torch.cat(parts);_,pred=decode(candidate,z);_,check=decode(parent,z)
                park=(out.parking_logits[0]>=PARKING_LOGIT)&t(d['valid'][lo:hi])[0]
                for value in (pred,check):value[park]=torch.tensor(NOOP[:4],device='cuda')
                if not torch.equal(check,out.actions[0,:,:4]):raise ValueError('Shared representation decoder differs from actual parent')
                ids=selected[(selected>=lo)&(selected<hi)];q=ids-lo
                if not len(q):continue
                q=torch.as_tensor(q,device='cuda');bags['fusion'].append(z[q].cpu().numpy());bags['parent'].append(check[q].cpu().numpy());bags['candidate'].append(pred[q].cpu().numpy())
                for k,v in [('episode',np.full(len(ids),i)),('frame',ids),('label',d['actions'][ids,:4]),('previous',d['previous_actions'][ids]),('goals',d['goals'][ids]),('weight',mass[ids]),('presentations',frequency[i][ids])]:bags[k].append(v)
            if i%64==0:atomic_json(a.output/'progress.json',dict(episodes=i+1,total=363,seconds=time.monotonic()-start))
    handle.remove();v={k:np.concatenate(rows) for k,rows in bags.items()}
    def kind(y):return np.where((y[:,:2]!=0).any(1),0,np.where(y[:,3]!=4,1,2))
    y=kind(v['label']);distance=v['goals'][:,2]*25;groups=np.array(['drift' if data.episodes[i]['id'].startswith('correction-r84-') else 'continuation' if data.episodes[i]['id'].startswith('correction-r56collection-') else 'retained' for i in v['episode']]);rows=[]
    for group in ('all','retained','continuation','drift'):
        for lo,hi in ((0,.46),(.46,.5),(.5,.6),(.6,.8),(.8,1.2),(1.2,3),(3,1000)):
            use=(distance>lo)&(distance<=hi)&((groups==group) if group!='all' else True)
            row=dict(group=group,distance_m=[lo,hi],frames=int(use.sum()),episodes=int(len(set(v['episode'][use].tolist()))),labels={})
            for j,name in enumerate(('move','turn_only','idle')):
                mask=use&(y==j);row['labels'][name]=dict(unique_frames=int(mask.sum()),presentations=int(v['presentations'][mask].sum()),weighted_presentations=float((v['presentations'][mask]*v['weight'][mask]).sum()))
            for name in ('parent','candidate'):
                pred=kind(v[name]);matrix=np.zeros((3,3),np.int64);np.add.at(matrix,(y[use],pred[use]),1)
                row[name]=dict(confusion=matrix.tolist(),false_idle=int((use&(y!=2)&(pred==2)).sum()),missed_idle=int((use&(y==2)&(pred!=2)).sum()))
            rows.append(row)
    np.savez_compressed(a.output/'train-representations.npz',**v)
    result=dict(status='complete',learning_updates=0,engine_games=0,expert_frames=len(y),base_sha256=basis,manifest_sha256=a.manifest_sha,
        parent_sha256=a.parent_sha,candidate_sha256=a.candidate_sha,plan_sha256=file_sha(a.plan),cache_sha256=file_sha(a.output/'train-representations.npz'),rows=rows,
        class_order=['move','turn_only','idle'],seconds=time.monotonic()-start,
        limitation='Actual expert-history TRAIN observations only; no autonomous or unseen success claim; weighted count is forward-head expert mass, not yaw-class weighting')
    atomic_json(a.output/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()
