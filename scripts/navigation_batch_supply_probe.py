"""Thirty-update numerical/performance probe, never a gameplay candidate."""
import argparse,hashlib,json,random,time,traceback
from pathlib import Path


def digest(value):
    import numpy as np
    import torch
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):v=v.detach().cpu().numpy()
        if isinstance(v,np.ndarray):
            h.update(str((str(v.dtype),v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());add(v[k])
        elif isinstance(v,(tuple,list)):
            for x in v:add(x)
        else:h.update(repr(v).encode())
    add(value);return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','parent','feature-cache','feature-source','yaw-receipt','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--parent-sha',required=True);p.add_argument('--manifest-sha',required=True)
    p.add_argument('--variant',choices=('baseline','projected'),required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh engineering probe required')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights
    from valorant_lab.navigation.training import batch_arrays,reuse_features,move,warm_memory
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.policy import masked_bc_loss
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.travel import frozen_digest
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    if not torch.cuda.is_available():raise ValueError('Cloud CUDA required')
    a.output.mkdir();start=time.monotonic();rows=[]
    save=lambda n,v:(a.output/n).write_text(json.dumps(v,indent=2))
    try:
        if file_sha(a.manifest)!=a.manifest_sha:raise ValueError('Data SHA mismatch')
        data=NavigationDataset(a.manifest);weights=family_weights(data)
        parent=load_direct_policy(a.parent,a.parent_sha,'cpu');model,transfer=parent.with_travel_conditioning(627321);del parent
        model.to('cuda').train();params=[v for v in model.parameters() if v.requires_grad]
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
        receipt=json.loads(a.yaw_receipt.read_text());yaw=torch.tensor(receipt['yaw_weights'],device='cuda')
        if receipt['manifest_sha256']!=a.manifest_sha or receipt['parent_sha256']!=a.parent_sha:raise ValueError('Yaw receipt identity mismatch')
        features=reuse_features(model,data,a.feature_cache,a.feature_source,a.root)
        view=ValidatedBatchView(data,cache_mib=4096) if a.variant=='projected' else data
        windows=list(data.windows(40));random.Random(627322).shuffle(windows)
        # Same randomized ten real batches, three passes. Report cold and warm
        # separately, and include the cold pass in the headline elapsed time.
        order=[windows[i:i+4] for i in range(0,40,4)]*3
        save('frozen.json',dict(variant=a.variant,updates=30,window_order=order,parent_sha=a.parent_sha,
            manifest_sha=a.manifest_sha,cache_limit_mib=4096 if a.variant=='projected' else 512,
            performance_scope='sampled ten batches, three passes including cold; not full corpus throughput',
            optimizer='fresh AdamW',lr=1e-4,weight_decay=.01,precision='FP32',seed=627321))
        init=time.monotonic()-start
        for i,group in enumerate(order):
            if time.monotonic()-start>300:raise TimeoutError('Probe deadline')
            t=time.monotonic();warm,main=batch_arrays(view,features,group,weights,memory_only_warmup=True)
            supply=time.monotonic()-t;t=time.monotonic();inputs=digest(dict(warm=warm,main=main));fingerprint=time.monotonic()-t
            t=time.monotonic();warm,main=move(warm,'cuda'),move(main,'cuda');torch.cuda.synchronize();transfer_seconds=time.monotonic()-t
            t=time.monotonic();state=warm_memory(model,warm) if warm['valid'].shape[1] else None
            opt.zero_grad(set_to_none=True)
            out=model(main['features'],main['minimap'],main['goals'],main['previous'],main['dt'],state=state,
                valid=main['valid'],labels=main['actions'],encoded=True,travel_training=True)
            loss=masked_bc_loss(out,main['actions'],main['expert'],main['valid'],main['weights'],yaw)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
            torch.cuda.synchronize();compute=time.monotonic()-t;t=time.monotonic()
            gradient=digest({n:p.grad for n,p in model.named_parameters() if p.requires_grad});fingerprint+=time.monotonic()-t
            t=time.monotonic();opt.step();torch.cuda.synchronize();compute+=time.monotonic()-t
            rows.append(dict(update=i+1,pass_index=i//10,input_sha256=inputs,gradient_sha256=gradient,
                loss=float(loss.detach()),expert_frames=int((main['expert']&main['valid']).sum()),
                supply_seconds=supply,transfer_seconds=transfer_seconds,compute_seconds=compute,
                fingerprint_seconds=fingerprint))
        if frozen_digest(model)!=transfer['frozen_sha256']:raise ValueError('Frozen tensors changed')
        save('result.json',dict(status='complete',diagnostic_only=True,ability_updates=0,probe_optimizer_updates=30,
            variant=a.variant,initialization_seconds=init,elapsed_seconds=time.monotonic()-start,rows=rows,
            model_sha256=digest(model.state_dict()),optimizer_sha256=digest(opt.state_dict()),
            cache=view.stats() if a.variant=='projected' else dict(budget_bytes=data.cache_limit),
            cuda_peak_bytes=torch.cuda.max_memory_allocated()));return 0
    except BaseException as exc:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        save('result.json',dict(status='failed',error=str(exc),updates=len(rows),elapsed_seconds=time.monotonic()-start));return 1


if __name__=='__main__':raise SystemExit(main())
