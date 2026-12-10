"""Single registered precision-cost diagnostic on frozen TRAIN descriptors."""
from pathlib import Path
import argparse,json,time


def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output required')
    import numpy as np,torch,hashlib
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.training import atomic_json
    start=time.monotonic();torch.set_num_threads(4);torch.manual_seed(628046);a.output.mkdir()
    ref=json.loads((a.audit/'result.json').read_text());desc=a.audit/'train-descriptors.npz'
    assert ref['status']=='complete' and file_sha(desc)==ref['descriptor_sha256']
    with np.load(desc,allow_pickle=False) as f:z=f['z'];y=f['backward'];g=f['groups'];ep=f['episodes'];idx=f['frame']
    assert len(y)==16998 and int(y.sum())==9 and z.shape==(16998,256)
    positive_groups=sorted(set(g[y]));assert len(positive_groups)==2
    negative_hold={n for n in set(g)-set(positive_groups) if int(hashlib.sha256(n.encode()).hexdigest()[:8],16)%5==0}
    v0=torch.from_numpy(z).to('cuda');target=torch.from_numpy(y.astype(np.float32)).to('cuda');results=[];total=0
    def fit(train,label):
        nonlocal total
        t=torch.from_numpy(train).to('cuda');mean=v0[t].mean(0);std=v0[t].std(0).clamp_min(.05);v=(v0-mean)/std
        head=torch.nn.Linear(256,1,device='cuda');torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
        opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01)
        for i in range(200):
            if time.monotonic()-start>100:raise TimeoutError('Precision diagnostic wall budget')
            opt.zero_grad(set_to_none=True);logit=head(v[t]).squeeze(-1);truth=target[t]
            loss=.1*torch.nn.functional.softplus(-logit[truth>0]).mean()+.9*torch.nn.functional.softplus(logit[truth==0]).mean()
            if not torch.isfinite(loss):raise FloatingPointError('First nonfinite precision loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();total+=1
        torch.cuda.synchronize()
        with torch.no_grad():prob=head(v).squeeze(-1).sigmoid().cpu().numpy()
        def metrics(mask):
            pos=mask&y;neg=mask&~y;fp=np.flatnonzero(neg&(prob>=.5));order=fp[np.argsort(-prob[fp])][:10]
            return dict(positive_n=int(pos.sum()),positive_correct=int((prob[pos]>=.5).sum()),positive_probs=prob[pos].astype(float).tolist(),negative_n=int(neg.sum()),false_positives=len(fp),negative_fpr=float((prob[neg]>=.5).mean()),
                false_positive_examples=[dict(episode=str(ep[i]),frame=int(idx[i]),group=str(g[i]),probability=float(prob[i])) for i in order])
        row=dict(name=label,train=metrics(train),updates=200,loss=float(loss.detach()))
        if not train.all():
            test=~train;first=int(np.flatnonzero(test&y)[0]);row.update(held=metrics(test),first_held_positive=dict(episode=str(ep[first]),frame=int(idx[first]),probability=float(prob[first]),predicted=bool(prob[first]>=.5)))
        return row,dict(weight=head.weight.detach().cpu(),bias=head.bias.detach().cpu(),mean=mean.cpu(),std=std.cpu(),descriptor_sha256=ref['descriptor_sha256'],parent_sha256=ref['source_model']['sha256'],manifest_sha256=ref['manifest_sha256'],schema='diagnostic-backward-linear-v1',threshold=.5,positive_loss_mixture=.1,negative_loss_mixture=.9,updates=200)
    for held in positive_groups:
        train=(g!=held)&~np.isin(g,list(negative_hold));assert not set(g[train])&set(g[~train]);row,_=fit(train,held);results.append(row)
    gate=all(r['first_held_positive']['predicted'] and r['held']['negative_fpr']<=.001 for r in results)
    full=None
    if gate:
        full,weights=fit(np.ones(len(y),bool),'full-train-diagnostic');torch.save(weights,a.output/'diagnostic-readout.pt');full['checkpoint_sha256']=file_sha(a.output/'diagnostic-readout.pt')
    result=dict(status='complete',policy_updates=0,diagnostic_classifier_updates=total,engine_episodes=0,folds=results,precision_gate=gate,full=full,descriptor_sha256=ref['descriptor_sha256'],parent_sha256=ref['source_model']['sha256'],manifest_sha256=ref['manifest_sha256'],
        seconds=time.monotonic()-start,recipe={'positive_mixture':.1,'negative_mixture':.9,'max_updates_per_fit':200,'max_fits':3,'learning_rate':.01,'weight_decay':.01,'clip':1.,'threshold':.5},
        limitation='Same consumed TRAIN internal folds, not final validation; no navigation candidate or gameplay claim; no automatic integration.')
    atomic_json(a.output/'result.json',result);print(json.dumps(dict(status='complete',precision_gate=gate,seconds=result['seconds'])))


if __name__=='__main__':main()
