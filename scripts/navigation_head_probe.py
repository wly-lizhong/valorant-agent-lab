"""Zero-update TRAIN probe: free heads vs teacher-forced heads vs history ablation.

Teacher-forced current actions are diagnostic only, never used for gameplay.
All prediction metrics use logits argmax, not the labels echoed by forward().
"""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for k in ('root','manifest','checkpoint','feature-cache','cache-source','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=240);a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=300:raise ValueError('Fresh bounded head diagnostic required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,apply
    from valorant_lab.navigation.fit_audit import action_metrics
    from valorant_lab.navigation.observation import NOOP
    start=time.monotonic();torch.set_num_threads(4);data=NavigationDataset(a.manifest);model=load_direct_policy(a.checkpoint,a.model_sha,'cuda')
    features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root);weights={e['family']:1 for e in data.episodes}
    aggregates={};rows=[]
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if time.monotonic()-start>a.seconds:raise TimeoutError('Head probe limit')
            d=data.episode(i);state=None;parts={k:[] for k in ('free','teacher_heads','previous_noop')}
            for lo in range(0,len(d['actions']),40):
                _,batch=batch_arrays(data,features,[(i,lo,min(lo+40,len(d['actions'])))],weights);batch=move(batch,'cuda');before=state
                out=apply(model,batch,before,labels=False);state=out.state;parts['free'].append(out.actions[0].cpu().numpy())
                teacher=apply(model,batch,before,labels=True)
                pred=teacher.actions.clone()
                for head,logits in enumerate(teacher.logits):pred[:,:,head]=logits.argmax(-1)
                parts['teacher_heads'].append(pred[0].cpu().numpy())
                batch['previous']=torch.tensor(NOOP,device='cuda').expand_as(batch['previous']).clone()
                parts['previous_noop'].append(apply(model,batch,before,labels=False).actions[0].cpu().numpy())
            kind='correction' if e['id'].startswith('correction-') else 'original';r=dict(id=e['id'],kind=kind,metrics={})
            for mode,values in parts.items():
                prediction=np.concatenate(values);args=(d['actions'],prediction,d['previous_actions'],d['expert'],d['valid'])
                r['metrics'][mode]=action_metrics(*args)
                aggregates.setdefault((kind,mode),[[],[],[],[],[]])
                for out,value in zip(aggregates[kind,mode],args):out.append(value)
            rows.append(r)
    metrics={}
    for (kind,mode),values in aggregates.items():
        arrays=[np.concatenate(x) for x in values];metrics.setdefault(kind,{})[mode]=action_metrics(*arrays)
        y,pred,prev,expert,valid=arrays;m=expert&valid
        transitions={}
        for name,selected in {'restart':m&(y[:,0]!=0)&(prev[:,0]==0),'brake':m&(y[:,0]==0)&(prev[:,0]!=0)}.items():
            transitions[name]=dict(n=int(selected.sum()),forward_correct=int((y[selected,0]==pred[selected,0]).sum()),
                yaw_correct=int((y[selected,3]==pred[selected,3]).sum()))
        metrics[kind][mode]['transitions']=transitions
    result=dict(status='complete',model_sha256=a.model_sha,manifest_sha256=file_sha(a.manifest),optimizer_updates=0,
        elapsed_seconds=time.monotonic()-start,metrics=metrics,episodes=rows,
        diagnostic_only=['teacher_heads uses current expert head conditions','previous_noop removes actual-history features'],independent_gameplay=False)
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','episodes')}))

if __name__=='__main__':main()
