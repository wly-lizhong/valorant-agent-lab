"""TRAIN-only binary representation audit. Classifiers never control the game."""
import argparse,json,time,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,atomic_json
    from valorant_lab.navigation.visible_motion import visible_motion_features,VERSION
    start=time.monotonic();torch.set_num_threads(4);torch.manual_seed(628046);a.output.mkdir()
    def check():
        if time.monotonic()-start>540:raise TimeoutError('Representation audit budget')
    ad=json.loads((a.run/'admission.json').read_text());mp=Path(ad['ancestry'][-1]['path']);assert file_sha(mp)==ad['ancestry'][-1]['sha256']
    data=NavigationDataset(mp,cache_mib=0);assert len(data.episodes)==359 and all(e['split']=='train' for e in data.manifest['episodes'])
    modelrow=json.loads((a.run/'models.json').read_text())['parent'];m=load_direct_policy(Path(modelrow['path']),modelrow['sha256'],'cuda').requires_grad_(False).eval()
    cr=json.loads((a.run/'feature-cache/result.json').read_text());features=reuse_features(m,data,Path(cr['cache']),a.run/'source',a.root)
    captured=[];hook=m.fusion.register_forward_hook(lambda module,inputs,output:captured.append(output.detach()))
    xs=[];motion=[];labels=[];groups=[];episodes=[];indices=[]
    with torch.inference_mode():
        for i,e in enumerate(data.episodes):
            check();d=data.episode(i);state=None;parts=[]
            for lo in range(0,len(d['actions']),40):
                check();hi=min(lo+40,len(d['actions']));captured.clear()
                def t(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
                out=m(t(features[i][lo:hi]).float(),t(d['minimap'][lo:hi].transpose(0,3,1,2)),t(d['goals'][lo:hi]).float(),
                    t(d['previous_actions'][lo:hi]).long(),t(d['dt'][lo:hi,None]).float(),state=state,valid=t(d['valid'][lo:hi]),encoded=True)
                state=out.state;assert len(captured)==hi-lo;parts.append(torch.stack(captured,1)[0].cpu().numpy())
            mask=d['expert']&d['valid'];z=np.concatenate(parts);assert len(z)==len(mask)
            hist=visible_motion_features(d['public_pose'],d['previous_actions'],d['goal_revision'],d['capture_time'])
            xs.append(z[mask]);motion.append(hist[mask]);labels.append(d['actions'][mask,0]==2)
            groups.extend([e['group_id']]*int(mask.sum()));episodes.extend([e['id']]*int(mask.sum()));indices.extend(np.flatnonzero(mask).tolist())
            if i%32==0:atomic_json(a.output/'status.json',dict(phase='causal_feature_audit',episodes=i+1,total=359,seconds=time.monotonic()-start,policy_updates=0))
    hook.remove();z=np.concatenate(xs);hist=np.concatenate(motion);y=np.concatenate(labels);g=np.asarray(groups);ep=np.asarray(episodes);idx=np.asarray(indices)
    assert len(y)==16998 and int(y.sum())==9 and np.isfinite(z).all() and np.isfinite(hist).all()
    positive_groups=sorted(set(g[y]));assert len(positive_groups)==2
    np.savez_compressed(a.output/'train-descriptors.npz',z=z,motion=hist,backward=y,groups=g,episodes=ep,frame=idx)
    feature_seconds=time.monotonic()-start;results=[];negative_groups=sorted(set(g)-set(positive_groups))
    negative_hold={name for name in negative_groups if int(hashlib.sha256(name.encode()).hexdigest()[:8],16)%5==0}
    full_y=torch.from_numpy(y.astype(np.float32)).to('cuda');total_updates=0
    for held in positive_groups:
        train=(g!=held)&~np.isin(g,list(negative_hold));test=~train
        assert 0<int(y[train].sum())<9 and int(y[test].sum())>0 and not set(g[train])&set(g[test])
        train_t=torch.from_numpy(train).to('cuda');test_t=torch.from_numpy(test).to('cuda')
        for mode,values in [('fused',z),('fused_plus_visible_motion',np.concatenate((z,hist),1))]:
            check();begin=time.monotonic();v=torch.from_numpy(values).to('cuda');mean=v[train_t].mean(0);std=v[train_t].std(0).clamp_min(.05);v=(v-mean)/std
            classifier=torch.nn.Linear(v.shape[1],1,device='cuda');torch.nn.init.zeros_(classifier.weight);torch.nn.init.zeros_(classifier.bias)
            opt=torch.optim.AdamW(classifier.parameters(),lr=.01,weight_decay=.01);positive=train_t&(full_y>0);negative=train_t&(full_y==0)
            for update in range(200):
                check();opt.zero_grad(set_to_none=True);logits=classifier(v[train_t]).squeeze(-1);target=full_y[train_t]
                loss=.5*(torch.nn.functional.softplus(-logits[target>0]).mean()+torch.nn.functional.softplus(logits[target==0]).mean())
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite binary diagnostic loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(classifier.parameters(),1.);opt.step();total_updates+=1
            torch.cuda.synchronize()
            with torch.no_grad():prob=classifier(v).squeeze(-1).sigmoid().cpu().numpy()
            def metrics(mask):
                pos=mask&y;neg=mask&~y
                return dict(positive_frames=int(pos.sum()),positive_correct=int((prob[pos]>=.5).sum()),negative_frames=int(neg.sum()),false_positive=int((prob[neg]>=.5).sum()),
                    positive_probabilities=prob[pos].astype(float).tolist(),negative_max=float(prob[neg].max()),false_positive_fraction=float((prob[neg]>=.5).mean()))
            first=int(np.flatnonzero(test&y)[0]);row=dict(held_group=held,mode=mode,train=metrics(train),held=metrics(test),first_held_positive=dict(episode=str(ep[first]),frame=int(idx[first]),probability=float(prob[first]),predicted=bool(prob[first]>=.5)),updates=200,seconds=time.monotonic()-begin,loss=float(loss.detach()))
            results.append(row);atomic_json(a.output/'fold-results.json',results)
    assert file_sha(Path(modelrow['path']))==modelrow['sha256'] and file_sha(mp)==ad['ancestry'][-1]['sha256']
    summary=dict(status='complete',policy_updates=0,diagnostic_classifier_updates=total_updates,engine_episodes=0,source_model=modelrow,manifest_sha256=file_sha(mp),
        descriptor_sha256=file_sha(a.output/'train-descriptors.npz'),feature_version=VERSION,feature_seconds=feature_seconds,seconds=time.monotonic()-start,
        independent_split='complete train source groups; one of two positive sources held out per fold; hash-defined negative groups shared across modes',
        folds=results,threshold=.5,maximum_negative_fpr=.001,
        interpretation='Representational feasibility only; four small diagnostic fits, not policy candidates or navigation scores; no dev/final-test read and no checkpoint promoted.')
    summary['motion_has_independent_signal']=all(r['first_held_positive']['predicted'] and r['held']['false_positive_fraction']<=.001 for r in results if r['mode']=='fused_plus_visible_motion')
    atomic_json(a.output/'result.json',summary);print(json.dumps({k:summary[k] for k in ('status','seconds','diagnostic_classifier_updates','motion_has_independent_signal')}))


if __name__=='__main__':main()
