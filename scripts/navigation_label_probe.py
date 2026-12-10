"""Zero-update full TRAIN label probe; different from a gameplay evaluation."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for k in ('root','manifest','checkpoint','feature-cache','cache-source','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=150)
    a=p.parse_args()
    if not 0<a.seconds<=180 or a.output.exists():raise ValueError('Fresh bounded train probe required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,apply
    from valorant_lab.navigation.fit_audit import action_metrics
    torch.set_num_threads(4);start=time.monotonic()
    data=NavigationDataset(a.manifest,split='train');model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    outputs=[[],[],[],[],[]];rows=[];weights={e['family']:1 for e in data.episodes}
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if time.monotonic()-start>=a.seconds:raise TimeoutError('Train probe time limit')
            d=data.episode(i);state=None;parts=[]
            for lo in range(0,len(d['actions']),40):
                hi=min(lo+40,len(d['actions']))
                _,batch=batch_arrays(data,features,[(i,lo,hi)],weights)
                out=apply(model,move(batch,'cuda'),state,labels=False);state=out.state
                parts.append(out.actions[0].cpu().numpy())
            pred=np.concatenate(parts);values=(d['actions'],pred,d['previous_actions'],d['expert'],d['valid'])
            rows.append({'id':e['id'],'family':e['family'],'metrics':action_metrics(*values)})
            for dest,value in zip(outputs,values):dest.append(value)
    result={'status':'complete','split':'train','model_sha256':a.model_sha,'manifest_sha256':file_sha(a.manifest),
        'optimizer_updates':0,'elapsed_seconds':time.monotonic()-start,'metrics':action_metrics(*[np.concatenate(x) for x in outputs]),
        'episodes':rows,'actual_expert_previous_actions':True,'independent_evaluation':False}
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','episodes')}))


if __name__=='__main__':main()
