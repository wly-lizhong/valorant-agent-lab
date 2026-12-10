"""Bounded, zero-update diagnosis on approved TRAIN trajectories only.

Both decoders receive actual expert previous actions; this is an offline
measurement, not autonomous navigation or a new model-selection score.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','checkpoint','feature-cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-sha',required=True)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--per-family',type=int,default=2)
    a=p.parse_args()
    if not 1<=a.seconds<=180 or not 1<=a.per_family<=2:
        raise ValueError('Bounded diagnosis required')
    if a.output.exists():raise ValueError('Preserve prior diagnostic evidence')
    a.output.mkdir(parents=True)
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features
    from valorant_lab.navigation.policy import NAV_SIZES
    torch.set_num_threads(4)
    start=time.monotonic();deadline=start+a.seconds
    data=NavigationDataset(a.manifest,split='train')
    model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
    features=reuse_features(model,data,a.feature_cache,a.root,a.root)
    families=defaultdict(list)
    for i,e in enumerate(data.episodes):families[e['family']].append(i)
    selected=[]
    rng=np.random.default_rng(627210)
    for family in sorted(families):
        selected.extend(rng.permutation(families[family])[:a.per_family].tolist())
    def fresh():return {'n':0,'correct':[0]*4,'joint':0,
        'truth':[np.zeros(n,dtype=np.int64) for n in NAV_SIZES],
        'predicted':[np.zeros(n,dtype=np.int64) for n in NAV_SIZES]}
    metrics={mode:{name:fresh() for name in ('all','first_five','changed_action','stop','turn')}
             for mode in ('free_head_decode','teacher_forced_heads')}
    rows=[]
    def observe(stats,y,pred):
        stats['n']+=len(y)
        stats['joint']+=int((y==pred).all(1).sum())
        for j,n in enumerate(NAV_SIZES):
            stats['correct'][j]+=int((y[:,j]==pred[:,j]).sum())
            stats['truth'][j]+=np.bincount(y[:,j],minlength=n)
            stats['predicted'][j]+=np.bincount(pred[:,j],minlength=n)
    with torch.inference_mode():
        for index in selected:
            d=data.episode(index);state=None;predictions={mode:[] for mode in metrics}
            for lo in range(0,len(d['actions']),40):
                if time.monotonic()>=deadline:raise TimeoutError('Offline diagnosis budget expired')
                hi=min(lo+40,len(d['actions']))
                def t(value):return torch.as_tensor(np.array(value,copy=True),device='cuda')[None]
                args=(t(features[index][lo:hi]),t(d['minimap'][lo:hi].transpose(0,3,1,2)),
                      t(d['goals'][lo:hi]),t(d['previous_actions'][lo:hi]).long(),t(d['dt'][lo:hi,None]).float())
                free=model(*args,state=state,encoded=True)
                forced=model(*args,state=state,encoded=True,labels=t(d['actions'][lo:hi]).long())
                state=free.state
                predictions['free_head_decode'].append(free.actions[0,:,:4].cpu().numpy())
                predictions['teacher_forced_heads'].append(torch.stack([v[0].argmax(-1) for v in forced.logits],-1).cpu().numpy())
            y=d['actions'][:,:4];valid=d['expert']&d['valid']
            first=np.zeros(len(y),bool);first[np.flatnonzero(valid)[:5]]=True
            masks={'all':valid,'first_five':valid&first,
                'changed_action':valid&(y!=d['previous_actions'][:,:4]).any(1),
                'stop':valid&(y[:,:2]==0).all(1)&(y[:,3]==4),
                'turn':valid&(y[:,3]!=4)}
            row=dict(id=data.episodes[index]['id'],family=data.episodes[index]['family'],expert_frames=int(valid.sum()))
            for mode,parts in predictions.items():
                pred=np.concatenate(parts)
                for group,mask in masks.items():observe(metrics[mode][group],y[mask],pred[mask])
                row[mode+'_joint_correct']=int((y[valid]==pred[valid]).all(1).sum())
            rows.append(row)
    for groups in metrics.values():
        for stats in groups.values():
            stats['accuracy']=[v/max(1,stats['n']) for v in stats['correct']]
            stats['joint_accuracy']=stats['joint']/max(1,stats['n'])
            for k in ('truth','predicted'):stats[k]=[v.tolist() for v in stats[k]]
    result=dict(status='complete',model_sha256=a.model_sha,manifest_sha256=file_sha(a.manifest),
        episodes=rows,metrics=metrics,seconds=time.monotonic()-start,optimizer_updates=0,
        limitations='TRAIN only; expert previous actions and actual RGB prefix; no closed-loop claim',
        selection='Two seeded whole trajectories per family; no dev/test data loaded')
    (a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','episodes')}))


if __name__=='__main__':main()
