"""One bounded, train-only fit of an opt-in terminal output. No route learning."""
import argparse,collections,json,time,traceback
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    for name in ('manifest','parent','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--manifest-sha',required=True);parser.add_argument('--parent-sha',required=True)
    parser.add_argument('--source-sha',required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Fresh isolated output required')
    import numpy as np
    import torch
    from torch.nn import functional as F
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.parking import LearnedParking,parking_labels,parking_head_holdout,parking_metrics,PARKING_VERSION
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import VERSION,HUD
    torch.set_num_threads(4);torch.manual_seed(627319);args.output.mkdir();started=time.monotonic()
    def save(name,value):(args.output/name).write_text(json.dumps(value,indent=2))
    try:
        if file_sha(args.manifest)!=args.manifest_sha or file_sha(args.parent)!=args.parent_sha:
            raise ValueError('Frozen data/parent identity mismatch')
        data=NavigationDataset(args.manifest,split='train',cache_mib=0)
        if not data.direct or any(e['split']!='train' for e in data.manifest['episodes']):
            raise ValueError('Only approved direct-goal train manifest is allowed')
        rows=[];manifest=[]
        for e in data.episodes:
            with np.load(data.path.parent/e['file'],allow_pickle=False) as f:
                action=f['actions'];expert=f['expert'];valid=f['valid'];phase=f['phase']
                labels,mask=parking_labels(action,expert,valid,phase)
                n=len(action);distance=f['goals'][:,2]*25
                if n!=e['frames'] or int(mask.sum())!=e['expert_frames']:
                    raise ValueError('Expert frame identity mismatch')
                if (not np.isfinite(distance).all() or (distance<0).any() or
                    not np.allclose(distance,np.linalg.norm(f['goal_coordinates'][:,:2]-f['public_pose'][:,:2],axis=1),atol=2e-5)):
                    raise ValueError('Public-distance provenance mismatch')
                if (not np.array_equal(f['previous_actions'][1:],action[:-1]) or
                    not np.allclose(f['dt'],.05) or (np.diff(f['frame_id'])<=0).any()):
                    raise ValueError('Actual action/observation alignment mismatch')
            held=parking_head_holdout(e['group_id'])
            rows.append((distance[mask],labels[mask],e['family'],held))
            manifest.append(dict(id=e['id'],sha256=e['sha256'],group=e['group_id'],family=e['family'],
                                 head_split='held_train_group' if held else 'fit_train_group',expert_frames=int(mask.sum())))
        counts=collections.Counter()
        for distance,labels,family,held in rows:
            if not held:counts[family]+=len(distance)
        if not counts or not any(r[3] for r in rows):raise ValueError('Both whole-source head partitions required')
        arrays={}
        for split in (False,True):
            chosen=[r for r in rows if r[3]==split]
            arrays[split]=(torch.from_numpy(np.concatenate([r[0] for r in chosen])).float(),
                           torch.from_numpy(np.concatenate([r[1] for r in chosen])).float())
        weights=torch.from_numpy(np.concatenate([np.full(len(d),1/counts[f],dtype=np.float32) for d,y,f,h in rows if not h]))
        weights/=weights.sum()
        save('head-data.json',dict(manifest_sha256=args.manifest_sha,episodes=manifest,
            fit_frames=len(arrays[False][0]),held_frames=len(arrays[True][0]),family_expert_counts=dict(counts),
            caveat='head-only grouped holdout; frozen parent already saw these train groups'))
        head=LearnedParking();opt=torch.optim.LBFGS(head.parameters(),lr=1.,max_iter=128,max_eval=200,
            tolerance_grad=1e-9,tolerance_change=1e-12,history_size=16,line_search_fn='strong_wolfe')
        fit_start=time.monotonic();calls=0;losses=[]
        def closure():
            nonlocal calls
            if calls>=256 or time.monotonic()-fit_start>=60:raise RuntimeError('Parking fit hard budget reached')
            calls+=1;opt.zero_grad();logit=head(arrays[False][0])
            loss=(F.binary_cross_entropy_with_logits(logit,arrays[False][1],reduction='none')*weights).sum()
            loss=loss+1e-6*sum(p.square().sum() for p in head.parameters())
            if not torch.isfinite(loss):raise ValueError('Nonfinite parking objective')
            loss.backward();losses.append(float(loss.detach()));return loss
        opt.step(closure)
        fit_seconds=time.monotonic()-fit_start;iterations=opt.state[head.bias]['n_iter']
        metrics={str(key):parking_metrics(head,*arrays[key]) for key in (False,True)}
        boundary=head.boundary();held=metrics['True']
        gate=(all(torch.isfinite(p).all() for p in head.parameters()) and 0<boundary<=.5 and
              held['precision']>=.99 and held['recall']>=.95)
        receipt=dict(version=PARKING_VERSION,head_gate_passed=bool(gate),seed=627319,
            manifest_sha256=args.manifest_sha,parent_sha256=args.parent_sha,source_sha256=args.source_sha,
            optimizer='LBFGS',precision='FP32',device='cloud CPU (two parameters)',
            max_iterations=128,max_closures=256,max_fit_seconds=60,regularization=1e-6,
            iterations=int(iterations),closures=calls,fit_seconds=fit_seconds,losses=losses,
            bias=float(head.bias.detach()),raw_slope=float(head.raw_slope.detach()),boundary_metres=boundary,
            fixed_probability=.9,fit=metrics['False'],held_train_groups=held,
            parent_parameters_unchanged=None,checkpoint=None,checkpoint_sha256=None)
        # Persist the tiny fit before real-weight engineering checks, including
        # failures. No full candidate is approved or published at this point.
        save('fit-receipt.json',receipt)
        torch.save(head.state_dict(),args.output/'fitted-head.pt')
        if gate:
            if not torch.cuda.is_available():raise RuntimeError('Real parent parity and gameplay require cloud CUDA')
            parent=load_direct_policy(args.parent,args.parent_sha,'cpu')
            candidate,transfer=parent.with_parking(627319)
            # Real parent, real data, identical memory/logits/actions before fit.
            sample=data.episode(0);count=min(3,len(sample['actions']))
            tensors=[torch.from_numpy(sample[k][:count]).to('cuda') for k in ('rgb','minimap','goals','previous_actions','dt')]
            inputs=(tensors[0].permute(0,3,1,2)[None],tensors[1].permute(0,3,1,2)[None],
                    tensors[2].float()[None],tensors[3].long()[None],tensors[4].float()[None,:,None])
            parent.to('cuda').eval();candidate.to('cuda').eval()
            with torch.inference_mode():
                old=parent(*inputs);unfit=candidate(*inputs)
                if (not torch.equal(old.actions,unfit.actions) or
                    not all(torch.equal(x,y) for x,y in zip(old.logits,unfit.logits)) or
                    not all(torch.equal(x,y) for x,y in zip(old.state,unfit.state))):
                    raise ValueError('Initial real-parent parity failed')
            candidate.parking.load_state_dict(head.state_dict(),strict=True)
            if any(not torch.equal(value,candidate.state_dict()[key]) for key,value in parent.state_dict().items()):
                raise ValueError('Frozen navigation parameters changed')
            receipt.update(parent_parameters_unchanged=True,initial_actual_parent_parity=True,transfer=transfer)
            candidate.cpu();path=args.output/'checkpoint-parking-v6.pt'
            torch.save(dict(schema=candidate.schema,architecture=candidate.architecture,hud=HUD,observation=VERSION,
                input_channels=candidate.input_channels,seed=627319,model=candidate.state_dict(),
                data_sha256=args.manifest_sha,parent_sha256=args.parent_sha,updates=int(iterations),epoch=None,
                parking_training=dict(receipt)),path)
            receipt.update(checkpoint=path.name,checkpoint_sha256=file_sha(path))
            loaded=load_direct_policy(path,receipt['checkpoint_sha256'],'cpu')
            if any(not torch.equal(v,loaded.state_dict()[k]) for k,v in candidate.state_dict().items()):
                raise ValueError('Saved candidate roundtrip mismatch')
        save('result.json',dict(status='complete',gate_passed=bool(gate),receipt=receipt,
                               elapsed_seconds=time.monotonic()-started))
        return 0
    except BaseException as exc:
        (args.output/'first-error.txt').write_text(traceback.format_exc())
        save('result.json',dict(status='failed',error=str(exc),elapsed_seconds=time.monotonic()-started));return 1


if __name__=='__main__':raise SystemExit(main())
