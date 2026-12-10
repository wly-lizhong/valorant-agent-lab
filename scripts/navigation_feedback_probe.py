"""Zero-update train-only feedback errors, stratified by distance and transition.

Actual full prefixes are replayed through memory. Metrics use free heads, never
the teacher labels echoed by teacher forcing. No gameplay or dataset mutation.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','checkpoint','feature-cache','cache-source','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-sha',required=True)
    p.add_argument('--seconds',type=int,default=180)
    a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=240:raise ValueError('Fresh bounded diagnostic required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,apply
    from valorant_lab.navigation.fit_audit import action_metrics
    began=time.monotonic();torch.set_num_threads(4)
    data=NavigationDataset(a.manifest);model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    weights={e['family']:1 for e in data.episodes};acc={};examples=[];rows=[]
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if time.monotonic()-began>a.seconds:raise TimeoutError('Feedback probe budget')
            d=data.episode(i);state=None;pred=[]
            for lo in range(0,e['frames'],40):
                _,batch=batch_arrays(data,features,[(i,lo,min(lo+40,e['frames']))],weights)
                out=apply(model,move(batch,'cuda'),state,labels=False);state=out.state
                pred.append(out.actions[0].cpu().numpy())
            pred=np.concatenate(pred);y=d['actions'];valid=d['valid']&d['expert']
            dist=d['goals'][:,2]*25
            changed=np.any(y[:,:4]!=d['previous_actions'][:,:4],axis=1)
            kind=('local-goal' if e['id'].startswith('local-') else
                  'contrast' if e['id'].startswith('contrast-') else
                  'correction' if e['id'].startswith('correction-') else 'original')
            masks={'all':valid,'changed':valid&changed,'start_move':valid&(y[:,0]!=0)&(d['previous_actions'][:,0]==0),
                   'brake':valid&(y[:,0]==0)&(d['previous_actions'][:,0]!=0)}
            for name,lo,hi in [('d0-.1',0,.1),('d.1-.5',.1,.5),('d.5-.8',.5,.8),('d.8-1.5',.8,1.5),('d1.5-3',1.5,3),('d3+',3,1e9)]:
                masks[name]=valid&(dist>=lo)&(dist<hi)
            for group in ('all',kind):
                for name,mask in masks.items():
                    if not mask.any():continue
                    key=group+'/'+name;acc.setdefault(key,[[],[],[],[],[]])
                    for dst,x in zip(acc[key],(y[mask],pred[mask],d['previous_actions'][mask],np.ones(mask.sum(),bool),np.ones(mask.sum(),bool))):dst.append(x)
            bad=np.flatnonzero(valid&np.any(y[:,:4]!=pred[:,:4],axis=1))
            rows.append(dict(id=e['id'],expert=int(valid.sum()),wrong=int(len(bad))))
            # One earliest actual error per trajectory: small, traceable evidence.
            if len(bad):
                k=int(bad[0]);examples.append(dict(id=e['id'],frame=k,distance=float(dist[k]),
                    goals=d['goals'][k].tolist(),expected=y[k].tolist(),predicted=pred[k].tolist(),
                    previous=d['previous_actions'][k].tolist()))
    metrics={key:action_metrics(*[np.concatenate(v) for v in arrays]) for key,arrays in acc.items()}
    result=dict(schema='navigation-feedback-probe-v1',status='complete',train_only=True,learning_updates=0,
        manifest_sha256=file_sha(a.manifest),model_sha256=a.model_sha,metrics=metrics,
        first_errors=examples,episodes=rows,elapsed_seconds=time.monotonic()-began,
        limitation='Expert-prefix prediction, not autonomous navigation performance')
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status='complete',episodes=len(rows),elapsed_seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
