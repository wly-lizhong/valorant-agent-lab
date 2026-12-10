"""Train-only, zero-update audit of actual correction prefixes and input reliance.

Counterfactual previous-action/reset variants are diagnostic only. They are
never executed, admitted as demonstrations, or reported as gameplay capability.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','feature-cache','cache-source','models','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=180)
    a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=240:raise ValueError('Fresh bounded output required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,apply
    from valorant_lab.navigation.fit_audit import action_metrics
    from valorant_lab.navigation.observation import NOOP
    began=time.monotonic();torch.set_num_threads(4)
    data=NavigationDataset(a.manifest);specs=json.loads(a.models.read_text())
    if len(specs)!=2:raise ValueError('Exactly the frozen paired models required')
    selected=[i for i,e in enumerate(data.episodes) if e['id'].startswith('correction-r07-')]
    if len(selected)!=13:raise ValueError('Expected thirteen exact r07 train corrections')
    results=[]
    for spec in specs:
        model=load_direct_policy(spec['checkpoint'],spec['sha256'],'cuda')
        features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
        acc={};first=[];all_rows=[]
        with torch.inference_mode():
            for index in selected:
                e=data.episodes[index];d=data.episode(index);state=None;rows=[]
                for lo in range(0,e['frames'],40):
                    _,arrays=batch_arrays(data,features,[(index,lo,min(lo+40,e['frames']))],{e['family']:1})
                    batch=move(arrays,'cuda')
                    for j in range(batch['features'].shape[1]):
                        if time.monotonic()-began>a.seconds:raise TimeoutError('Dependence audit budget')
                        k=lo+j;one={key:v[:,j:j+1] for key,v in batch.items()};before=state
                        actual=apply(model,one,before,labels=False);state=actual.state
                        if not (d['valid'][k] and d['expert'][k]):continue
                        pred={'actual':actual.actions[0,0].cpu().numpy()}
                        changed=dict(one);changed['previous']=torch.tensor(NOOP,device='cuda')[None,None]
                        pred['diagnostic_previous_noop']=apply(model,changed,before,labels=False).actions[0,0].cpu().numpy()
                        pred['diagnostic_memory_reset']=apply(model,one,None,labels=False).actions[0,0].cpu().numpy()
                        for name,value in pred.items():
                            acc.setdefault(name,[[],[],[],[],[]])
                            for dst,v in zip(acc[name],(d['actions'][k],value,d['previous_actions'][k],True,True)):dst.append(v)
                        row=dict(id=e['id'],frame=k,distance=float(d['goals'][k,2]*25),
                            relative_bearing_degrees=float(np.degrees(np.arctan2(d['goals'][k,3],d['goals'][k,4]))),
                            expected=d['actions'][k].tolist(),previous=d['previous_actions'][k].tolist(),
                            predictions={n:v.tolist() for n,v in pred.items()},
                            forward_probabilities=actual.logits[0][0,0].softmax(-1).cpu().tolist(),
                            yaw_probabilities=actual.logits[3][0,0].softmax(-1).cpu().tolist())
                        rows.append(row)
                first.extend(rows[:1]);all_rows.extend(rows)
        metrics={name:action_metrics(*[np.asarray(v) for v in values]) for name,values in acc.items()}
        results.append(dict(name=spec['name'],model_sha256=spec['sha256'],metrics=metrics,first_expert=first,rows=all_rows))
        del model
    a.output.write_text(json.dumps(dict(schema='navigation-correction-dependence-v1',status='complete',
        train_only=True,learning_updates=0,manifest_sha256=file_sha(a.manifest),results=results,
        elapsed_seconds=time.monotonic()-began,
        limitation='Only actual is contract-valid; all ablations are offline diagnostics, not candidate policies'),indent=2))


if __name__=='__main__':main()
