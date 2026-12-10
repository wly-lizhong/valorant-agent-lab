"""Zero-update, real-history TRAIN diagnostics; never a gameplay score."""
import argparse,json,time,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for key in ('root','manifest','feature-cache','cache-source','models','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--episode-prefix',help='Diagnostic subset only; still warm each complete actual prefix')
    p.add_argument('--seconds',type=int,default=600);a=p.parse_args()
    if a.output.exists() or not 1<=a.seconds<=600:raise ValueError('Fresh bounded probe required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.training import reuse_features,atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.fit_audit import action_metrics
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.parking import PARKING_LOGIT
    torch.set_num_threads(4);start=time.monotonic();a.output.mkdir()
    data=NavigationDataset(a.manifest,cache_mib=0)
    if any(e['split']!='train' for e in data.manifest['episodes']):raise ValueError('TRAIN only')
    cfg=json.loads(a.models.read_text());models={};states={};originals={}
    def digest(m):
        h=hashlib.sha256()
        for n,v in sorted(m.state_dict().items()):h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    for name,row in cfg.items():
        m=load_direct_policy(Path(row['path']),row['sha256'],'cpu')
        if row.get('diagnostic_transform'):
            from valorant_lab.navigation.nonbackward_probe import apply_probe
            m=apply_probe(m,row['diagnostic_transform'])
        if m.schema=='navigation-direct-goal-v6':m,_=m.with_travel_conditioning(627321)
        if m.schema not in ('navigation-direct-goal-v7','navigation-direct-goal-v8','navigation-direct-goal-v9','navigation-direct-goal-v10','navigation-direct-goal-v11','navigation-direct-goal-v12','navigation-direct-goal-v13','navigation-direct-goal-v14','navigation-direct-goal-v15','navigation-direct-goal-v16','navigation-direct-goal-v17','navigation-direct-goal-v18','navigation-direct-goal-v19','navigation-direct-goal-v20'):raise ValueError('Only explicit retained travel schemas')
        m.requires_grad_(False);models[name]=m.to('cuda');originals[name]=digest(m)
    features=reuse_features(next(iter(models.values())),data,a.feature_cache,a.cache_source,a.root)
    accumulated={};episodes=[]
    def metrics(y,pred,prev,mask,goals):
        v=action_metrics(y,pred,prev,mask,np.ones(len(mask),bool));d=goals[:,2]*25
        bearing=np.arctan2(goals[:,3],goals[:,4])*180/np.pi
        groups={'near_small_bearing':mask&(d>.5)&(d<=3)&(np.abs(bearing)<=30),
                'starting':mask&(y[:,0]!=0)&(prev[:,0]==0),
                'backward':mask&(y[:,0]==2),
                'after_backward':mask&(y[:,0]==1)&(prev[:,0]==2),
                'leave_backward':mask&(y[:,0]!=2)&(prev[:,0]==2),
                'braking':mask&(y[:,0]==0)&(prev[:,0]!=0)}
        for n,z in groups.items():
            v[n]={'n':int(z.sum()),'forward_correct':int((z&(y[:,0]==pred[:,0])).sum()),
                'mode_correct':int((z&(y[:,2]==pred[:,2])).sum()),
                'yaw_correct':int((z&(y[:,3]==pred[:,3])).sum()),
                'full_noop_predicted':int((z&(pred[:,:2]==0).all(1)&(pred[:,3]==4)).sum())}
        wrong=mask&(y[:,0]==1)&(pred[:,:2]==0).all(1)&(pred[:,3]==4)
        negatives=mask&(y[:,0]!=2)
        v['false_backward']={'negative_frames':int(negatives.sum()),'predicted':int((negatives&(pred[:,0]==2)).sum())}
        v['wrong_stop_distance']={'n':int(wrong.sum()),'values_metres':d[wrong].astype(float).tolist()}
        return v
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            if a.episode_prefix and not e['id'].startswith(a.episode_prefix):continue
            if time.monotonic()-start>a.seconds:raise TimeoutError('Probe compute budget')
            d=data.episode(i);states={k:None for k in models};parts={(k,mode):[] for k in models for mode in ('free','teacher_heads')}
            for lo in range(0,len(d['actions']),40):
                hi=min(lo+40,len(d['actions']))
                def t(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
                x=t(features[i][lo:hi]).float();mm=t(d['minimap'][lo:hi].transpose(0,3,1,2));g=t(d['goals'][lo:hi]).float()
                # Raw dt is float64; production batch_arrays explicitly uses
                # float32. Keep that verified input conversion in this probe.
                prev=t(d['previous_actions'][lo:hi]).long();dt=t(d['dt'][lo:hi,None]).float();valid=t(d['valid'][lo:hi]);labels=t(d['actions'][lo:hi]).long()
                for name,m in models.items():
                    before=states[name];m.eval()
                    out=m(x,mm,g,prev,dt,state=before,valid=valid,encoded=True);states[name]=out.state
                    parts[name,'free'].append(out.actions[0].cpu().numpy())
                    # Current expert-head conditioning is diagnostic only. No
                    # dropout/running-stat layers execute in this encoded path.
                    m.train();tf=m(x,mm,g,prev,dt,state=before,valid=valid,encoded=True,labels=labels,travel_training=True)
                    pred=tf.actions.clone()
                    for h,logits in enumerate(tf.logits):pred[:,:,h]=logits.argmax(-1)
                    park=(tf.parking_logits>=PARKING_LOGIT)&valid
                    pred=torch.where(park[...,None],torch.tensor(NOOP,device='cuda'),pred)
                    if not all(torch.equal(v,w) for v,w in zip(out.state,tf.state)):raise ValueError('Labels affected recurrent state')
                    parts[name,'teacher_heads'].append(pred[0].cpu().numpy())
            kind=('actual_correction' if e.get('source_context_sha256') and e.get('raw_sha256') else
                  'near_new' if e['id'].startswith('near-') else ('local_old' if e['id'].startswith('local-') else 'other_old'))
            row=dict(id=e['id'],group=e['group_id'],kind=kind,models={})
            for (name,mode),values in parts.items():
                pred=np.concatenate(values);args=(d['actions'],pred,d['previous_actions'],d['expert']&d['valid'],d['goals'])
                row['models'].setdefault(name,{})[mode]=metrics(*args)
                if a.episode_prefix:
                    indices=np.flatnonzero(d['expert']&d['valid'])[:16]
                    row['models'][name][mode]['first_expert_steps']=[dict(
                        frame=int(j),previous=d['previous_actions'][j].tolist(),
                        label=d['actions'][j].tolist(),prediction=pred[j].tolist(),
                        visible_distance_m=float(d['goals'][j,2]*25)) for j in indices]
                bag=accumulated.setdefault((kind,name,mode),[[],[],[],[],[]])
                for target,value in zip(bag,args):target.append(value)
            episodes.append(row)
            if i%32==0:atomic_json(a.output/'status.json',dict(episodes=i+1,total=len(data.episodes),elapsed_seconds=time.monotonic()-start,updates=0))
    if not episodes:raise ValueError('Diagnostic subset matched no real trajectories')
    summary={}
    for (kind,name,mode),values in accumulated.items():summary.setdefault(kind,{}).setdefault(name,{})[mode]=metrics(*[np.concatenate(v) for v in values])
    if any(digest(m)!=originals[n] for n,m in models.items()):raise ValueError('Probe mutated model')
    result=dict(status='complete',optimizer_updates=0,engine_episodes=0,models_unchanged=True,models=cfg,
        manifest_sha256=file_sha(a.manifest),episodes=len(episodes),summary=summary,episode_prefix=a.episode_prefix,
        elapsed_seconds=time.monotonic()-start,limitation='TRAIN fit under genuine expert image/action history; not autonomous success. teacher_heads never executed.')
    atomic_json(a.output/'episodes.json',episodes);atomic_json(a.output/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('summary','models')}))


if __name__=='__main__':main()
