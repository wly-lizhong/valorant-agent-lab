"""Bounded paired-compatible BC using the existing trajectory/cache pipeline."""
import argparse,json,random,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','weight-manifest','parent','output','feature-cache','feature-source'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('manifest-sha','weight-manifest-sha','parent-sha','source-sha'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--mode',choices=('all-expert','nonterminal-expert'),required=True)
    p.add_argument('--max-presentations',type=int,default=130712)
    p.add_argument('--seconds',type=int,default=1150)
    p.add_argument('--original-manifest',type=Path)
    p.add_argument('--batch-view-cache-mib',type=int,default=0)
    p.add_argument('--train-scope',choices=('frozen-memory-v1','forward-head-only-v1'),default='frozen-memory-v1')
    p.add_argument('--action-event-weight',type=float,default=1.)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Fresh isolated output required')
    if not 1<=args.max_presentations<=130712 or not 60<=args.seconds<=1150 or not 0<=args.batch_view_cache_mib<=4096 or not 1<=args.action_event_weight<=8:
        raise ValueError('Invalid bounded learning budget')
    import numpy as np
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha,family_weights,cap_expert_mask,verify_weight_reference
    from valorant_lab.navigation.training import reuse_features,extend_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.policy import masked_bc_loss
    from valorant_lab.navigation.travel import action_supervision,frozen_digest,VERSION as TRAVEL_VERSION
    from valorant_lab.navigation.observation import VERSION,HUD
    if not torch.cuda.is_available():raise RuntimeError('Cloud CUDA required')
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    args.output.mkdir();began=time.monotonic();deadline=began+args.seconds
    save=lambda n,v:atomic_json(args.output/n,v)
    presented=supervised=updates=skipped=0;history=[];timing={k:0. for k in ('data','transfer','warmup','optimization','checkpoint')}
    try:
        for path,expected in ((args.manifest,args.manifest_sha),(args.weight_manifest,args.weight_manifest_sha),(args.parent,args.parent_sha)):
            if file_sha(path)!=expected:raise ValueError('Frozen input identity mismatch')
        data=NavigationDataset(args.manifest,split='train')
        reference=NavigationDataset(args.weight_manifest,split='train',cache_mib=0)
        if not data.direct or any(e['split']!='train' for e in data.manifest['episodes']):raise ValueError('Train-only direct data required')
        original=NavigationDataset(args.original_manifest,cache_mib=0) if args.original_manifest else None
        verify_weight_reference(data,reference,original)
        parent=load_direct_policy(args.parent,args.parent_sha,'cpu')
        model,transfer=parent.with_travel_conditioning(627321,scope=args.train_scope);frozen=transfer['frozen_sha256']
        del parent
        weights=family_weights(data);counts=np.zeros(9,np.int64)
        for e in reference.episodes:
            with np.load(reference.path.parent/e['file'],allow_pickle=False) as f:
                mask=f['expert']&f['valid'];counts+=np.bincount(f['actions'][mask,3],minlength=9)
        values=np.ones(9,np.float32);observed=counts>0
        raw=1/np.sqrt(counts[observed].astype(np.float64));raw/=float(np.sum(raw*counts[observed])/counts.sum())
        values[observed]=np.minimum(raw,4.)
        model.to('cuda');yaw_weights=torch.from_numpy(values).to('cuda')
        cache_start=time.monotonic()
        if original is not None:
            features=extend_features(model,data,args.feature_cache,original,args.feature_source,args.root,
                args.output/'rgb-feature-cache','cuda',deadline)
        else:features=reuse_features(model,data,args.feature_cache,args.feature_source,args.root)
        training_data=data
        if args.batch_view_cache_mib:
            from valorant_lab.navigation.batch_view import ValidatedBatchView
            training_data=ValidatedBatchView(data,cache_mib=args.batch_view_cache_mib)
        cache_seconds=time.monotonic()-cache_start
        windows=list(data.windows(40));params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
        config=dict(mode=args.mode,seed=627321,batch_size=4,sequence_steps=40,max_epochs=8,max_updates=1600,
            max_raw_expert_presentations=args.max_presentations,max_seconds=args.seconds,learning_rate=1e-4,
            clip_grad_norm=1.,precision='FP32',optimizer='fresh AdamW',weight_decay=.01,
            feature_cache_sha256=file_sha(args.feature_cache/'identity.json'),full_actual_prefix=True,
            raw_expert_frames_per_epoch=sum(e['expert_frames'] for e in data.episodes),
            family_weights=weights,yaw_counts=counts.tolist(),yaw_weights=values.tolist(),
            manifest_sha256=args.manifest_sha,weight_manifest_sha256=args.weight_manifest_sha,
            parent_sha256=args.parent_sha,source_sha256=args.source_sha,transfer=transfer)
        config.update(train_scope=args.train_scope,batch_view_cache_mib=args.batch_view_cache_mib,
            action_event_weight=args.action_event_weight,event_definition='whole-trajectory expert onset or label differs from actual previous navigation action',
            original_manifest_sha256=file_sha(args.original_manifest) if args.original_manifest else None)
        save('frozen-inputs.json',config)
        # Real-data migration and gradient gate before optimizer updates. The
        # training result includes its timing; no synthetic skill score.
        warm,first=batch_arrays(training_data,features,windows[:4],weights,memory_only_warmup=True,event_weight=args.action_event_weight)
        warm,first=move(warm,'cuda'),move(first,'cuda');state=warm_memory(model,warm) if warm['valid'].shape[1] else None
        model.eval()
        with torch.no_grad():
            old=load_direct_policy(args.parent,args.parent_sha,'cuda')
            a=old(first['features'],first['minimap'],first['goals'],first['previous'],first['dt'],state=state,valid=first['valid'],encoded=True)
            b=model(first['features'],first['minimap'],first['goals'],first['previous'],first['dt'],state=state,valid=first['valid'],encoded=True)
            if (not torch.equal(a.actions,b.actions) or not all(torch.equal(x,y) for x,y in zip(a.logits,b.logits))
                    or not all(torch.equal(x,y) for x,y in zip(a.state,b.state))):raise ValueError('Real v6/v7 parity failed')
            del old,a,b
        model.train();out=model(first['features'],first['minimap'],first['goals'],first['previous'],first['dt'],
            state=state,valid=first['valid'],labels=first['actions'],encoded=True,travel_training=True)
        mask=action_supervision(first['actions'],first['expert'],first['valid'],first['goals'],mode=args.mode)
        loss=masked_bc_loss(out,first['actions'],mask,first['valid'],first['weights'],yaw_weights);loss.backward()
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise ValueError('Frozen parameter gradient')
        if not any(p.grad is not None and p.grad.abs().sum()>0 for p in params):raise ValueError('No travel gradients')
        opt.zero_grad(set_to_none=True);del warm,first,state,out,mask,loss
        torch.cuda.synchronize();save('mechanism.json',dict(real_parent_parity=True,frozen_gradient_gate=True,
            optimizer_updates=0,elapsed_seconds=time.monotonic()-began))
        stop='epoch_limit';torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,9):
            order=list(windows);random.Random(627321+epoch).shuffle(order)
            losses=[];epoch_raw=epoch_action=0;epoch_start=time.monotonic()
            for offset in range(0,len(order),4):
                if presented>=args.max_presentations or updates>=1600 or time.monotonic()>=deadline:
                    stop='presentation_limit' if presented>=args.max_presentations else 'update_limit' if updates>=1600 else 'wall_limit';break
                t=time.monotonic()
                warm,main=batch_arrays(training_data,features,order[offset:offset+4],weights,memory_only_warmup=True,event_weight=args.action_event_weight)
                n=cap_expert_mask(main,args.max_presentations-presented);timing['data']+=time.monotonic()-t
                t=time.monotonic();warm,main=move(warm,'cuda'),move(main,'cuda');torch.cuda.synchronize();timing['transfer']+=time.monotonic()-t
                mask=action_supervision(main['actions'],main['expert'],main['valid'],main['goals'],mode=args.mode)
                k=int(mask.sum());presented+=n;epoch_raw+=n;supervised+=k;epoch_action+=k
                if not k:skipped+=1;continue
                t=time.monotonic();state=warm_memory(model,warm) if warm['valid'].shape[1] else None
                torch.cuda.synchronize();timing['warmup']+=time.monotonic()-t
                t=time.monotonic();opt.zero_grad(set_to_none=True)
                out=model(main['features'],main['minimap'],main['goals'],main['previous'],main['dt'],
                    state=state,valid=main['valid'],labels=main['actions'],encoded=True,travel_training=True)
                loss=masked_bc_loss(out,main['actions'],mask,main['valid'],main['weights'],yaw_weights)
                if not torch.isfinite(loss):raise FloatingPointError('First nonfinite loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
                if not torch.isfinite(norm):raise FloatingPointError('First nonfinite gradient')
                opt.step();updates+=1;losses.append(float(loss.detach()));torch.cuda.synchronize();timing['optimization']+=time.monotonic()-t
                if updates%10==0:save('status.json',dict(phase='training',epoch=epoch,updates=updates,
                    raw_expert_presentations=presented,action_expert_presentations=supervised,elapsed_seconds=time.monotonic()-began))
            seconds=time.monotonic()-epoch_start
            history.append(dict(epoch=epoch,raw_expert_frames=epoch_raw,action_expert_frames=epoch_action,updates=updates,
                loss=float(np.mean(losses)) if losses else None,seconds=seconds,
                action_expert_frames_per_second=epoch_action/max(seconds,1e-9)))
            save('history.json',history)
            if stop!='epoch_limit':break
        if frozen_digest(model)!=frozen:raise ValueError('Frozen memory/vision/parking changed')
        receipt=dict(version=args.train_scope,mode=args.mode,frozen_sha256=frozen,frozen_parameters_unchanged=True,
            parking_parent_verified=True,parent_sha256=args.parent_sha,source_sha256=args.source_sha,
            manifest_sha256=args.manifest_sha,updates=updates,raw_expert_presentations=presented,
            action_expert_presentations=supervised,terminal_only_noop_audit=True)
        t=time.monotonic();checkpoint=args.output/('checkpoint-last-v8.pt' if args.train_scope=='forward-head-only-v1' else 'checkpoint-last-v7.pt')
        saved=dict(schema=model.schema,architecture=model.architecture,model={k:v.cpu() for k,v in model.state_dict().items()},
            observation=VERSION,hud=HUD,input_channels=model.input_channels,seed=627321,config=config,
            optimizer=opt.state_dict(),epoch=len(history),updates=updates,data_sha256=args.manifest_sha,
            parent_sha256=args.parent_sha,travel_training=receipt)
        torch.save(saved,checkpoint);checkpoint_sha=file_sha(checkpoint)
        loaded=load_direct_policy(checkpoint,checkpoint_sha,'cpu')
        if any(not torch.equal(v,loaded.state_dict()[k]) for k,v in saved['model'].items()):raise ValueError('Checkpoint roundtrip mismatch')
        timing['checkpoint']=time.monotonic()-t
        result=dict(status='complete',stop_reason=stop,updates=updates,raw_expert_presentations=presented,
            action_expert_presentations=supervised,skipped_batches=skipped,epochs=len(history),history=history,
            elapsed_seconds=time.monotonic()-began,cache_seconds=cache_seconds,stage_seconds=timing,
            cuda_peak_bytes=torch.cuda.max_memory_allocated(),checkpoint=checkpoint.name,checkpoint_sha256=checkpoint_sha,
            receipt=receipt,checkpoint_selection='last only; no intermediate dev selection')
        if training_data is not data:result['batch_view_cache']=training_data.stats()
        save('result.json',result);save('status.json',{k:v for k,v in result.items() if k!='history'});return 0
    except BaseException as exc:
        (args.output/'first-error.txt').write_text(traceback.format_exc())
        save('result.json',dict(status='failed',error=str(exc),updates=updates,raw_expert_presentations=presented,
            action_expert_presentations=supervised,elapsed_seconds=time.monotonic()-began));return 1


if __name__=='__main__':raise SystemExit(main())
