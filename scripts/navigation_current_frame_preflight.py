"""Cloud-only parent parity and causal readout check; no learner updates."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from valorant_lab.navigation.policy import NavigationPolicy,sha256,masked_bc_loss
from valorant_lab.navigation.data import NavigationDataset


def main():
    ap=argparse.ArgumentParser()
    for name in ('reference-source','parent','manifest','cache','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--parent-sha',required=True);a=ap.parse_args()
    start=time.monotonic();torch.set_num_threads(4)
    assert torch.cuda.is_available() and sha256(a.parent)==a.parent_sha
    saved=torch.load(a.parent,map_location='cpu',weights_only=True)
    spec=importlib.util.spec_from_file_location('valorant_lab.navigation._frozen_policy',
        a.reference_source/'src/valorant_lab/navigation/policy.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    old=reference.NavigationPolicy(saved['architecture'],input_channels=saved['input_channels'],seed=saved['seed'])
    base=NavigationPolicy(saved['architecture'],input_channels=saved['input_channels'],seed=saved['seed'])
    old.load_state_dict(saved['model'],strict=True);base.load_state_dict(saved['model'],strict=True)
    candidate,receipt=base.with_current_frame(627314)
    models=[x.to('cuda').eval() for x in (old,base,candidate)]
    data=NavigationDataset(a.manifest)
    identity=json.loads((a.cache/'identity.json').read_text())
    assert identity['manifest_sha256']==sha256(a.manifest)
    checked=[];last=None
    def t(x):return torch.as_tensor(np.array(x,copy=True),device='cuda')
    with torch.inference_mode():
        for episode in range(4):
            d=data.episode(episode);row=identity['rows'][episode]
            assert row['episode_sha256']==data.episodes[episode]['sha256']
            cache=a.cache/row['features'];assert sha256(cache)==row['sha256']
            feature=np.load(cache,mmap_mode='r',allow_pickle=False);states=[None]*3
            for frame in range(min(3,len(d['rgb']))):
                rgb=t(d['rgb'][frame].transpose(2,0,1))[None]
                x=t(feature[frame])[None,None]
                assert torch.equal(base.encode(rgb),x[:,0])
                args=(x,t(d['minimap'][frame].transpose(2,0,1))[None,None],
                    t(d['goals'][frame])[None,None],t(d['previous_actions'][frame]).long()[None,None],
                    t([[float(d['dt'][frame])]])[None].float())
                outputs=[m(*args,state=state,encoded=True) for m,state in zip(models,states)]
                for out in outputs[1:]:
                    assert torch.equal(outputs[0].actions,out.actions)
                    assert all(torch.equal(l,r) for l,r in zip(outputs[0].logits,out.logits))
                    assert all(torch.equal(l,r) for l,r in zip(outputs[0].state,out.state))
                states=[o.state for o in outputs]
                checked.append(dict(episode=data.episodes[episode]['id'],frame=frame))
                last=args
        times={}
        for name,model in (('base',base),('current_frame',candidate)):
            samples=[];state=None
            for i in range(110):
                torch.cuda.synchronize();tick=time.perf_counter()
                out=model(*last,state=state,encoded=True);state=out.state
                torch.cuda.synchronize()
                if i>=10:samples.append((time.perf_counter()-tick)*1000)
            times[name]={k:float(np.percentile(samples,p)) for k,p in (('p50_ms',50),('p95_ms',95),('p99_ms',99))}
    # Real feature shape and actual approved label; no optimizer step or file save.
    args=tuple(x.clone() for x in last)
    labels=t(d['actions'][frame]).long()[None,None]
    out=candidate(*args,encoded=True,labels=labels)
    mask=torch.ones((1,1),device='cuda',dtype=torch.bool)
    loss=masked_bc_loss(out,labels,mask,mask);loss.backward()
    assert torch.isfinite(loss) and candidate.current_frame[-1].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in candidate.vision.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in candidate.parameters())
    value=dict(status='pass',parent_sha256=a.parent_sha,receipt=receipt,checked=checked,
        zero_upgrade_logits_actions_memory_exact=True,old_default_unchanged=True,
        raw_cached_encoder_exact=True,finite_gradient=True,encoder_frozen=True,
        updates=0,inference_encoded_only=times,elapsed_seconds=time.monotonic()-start,
        timing_limitation='device forward only, not original-speed end-to-end control')
    a.output.write_text(json.dumps(value,indent=2))
    print(json.dumps({k:value[k] for k in ('status','updates','elapsed_seconds','inference_encoded_only')}))


if __name__=='__main__':main()
