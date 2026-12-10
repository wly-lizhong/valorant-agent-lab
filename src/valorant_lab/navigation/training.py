"""Bounded trajectory BC. Training and closed-loop dev are separate processes.

Only frozen RGB features may be cached. Minimap is encoded each update. Rebuild
each window's full causal prefix without gradients, so no invented zero state
after arbitrary cuts. First 20 steps remain supervised when at episode start.
"""
import json
import ast
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from .data import NavigationDataset,family_weights,file_sha,verify_extension,cap_expert_mask,verify_weight_reference
from .observation import HUD,VERSION,NOOP
from .policy import NavigationPolicy,masked_bc_loss


def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)


def build_features(model,data,cache,device,budget_end):
    cache.mkdir(parents=True,exist_ok=False);manifest=[]
    model.eval()
    for i,e in enumerate(data.episodes):
        if time.monotonic()>=budget_end:raise TimeoutError('Feature cache budget expired')
        episode=data.episode(i);chunks=[]
        # Preserve historical validated single-frame encoder arithmetic, but all
        # subsequent sequence batching/transfer is consolidated on the host.
        with torch.inference_mode():
            for rgb in episode['rgb']:
                t=torch.as_tensor(np.ascontiguousarray(rgb.transpose(2,0,1)),device=device)[None]
                chunks.append(model.encode(t)[0].cpu().numpy())
        p=cache/f'{i:04d}.npy';np.save(p,np.stack(chunks),allow_pickle=False)
        manifest.append({'episode_sha256':e['sha256'],'features':p.name,'sha256':file_sha(p)})
    atomic_json(cache/'identity.json',{'parent_sha256':data.manifest['parent_sha256'],
        'manifest_sha256':file_sha(data.path),'input_channels':model.input_channels,'precision':'float32','rows':manifest})
    return [np.load(cache/f'{i:04d}.npy',mmap_mode='r',allow_pickle=False) for i in range(len(data.episodes))]


def reuse_features(model,data,cache,original_source,current_source):
    """Reuse only identical frozen encoder/preprocessing/cache arithmetic.

    Historical cache lacks a preprocessing digest, so compare its frozen source
    directly. Do not relabel or mutate the old cache's identity receipt.
    """
    def function_tree(root,file,name):
        tree=ast.parse((root/file).read_text(encoding='utf-8'))
        return [ast.dump(n,include_attributes=False) for n in ast.walk(tree)
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name]
    for filename,name in [('src/valorant_lab/navigation/policy.py','encode'),
                          ('src/valorant_lab/navigation/training.py','build_features')]:
        old=function_tree(original_source,filename,name);new=function_tree(current_source,filename,name)
        if len(old)!=1 or old!=new:raise ValueError('Feature cache arithmetic differs')
    for filename in ('src/valorant_lab/sequence/keras_compat.py','src/valorant_lab/sequence/policy.py'):
        if (original_source/filename).read_bytes()!=(current_source/filename).read_bytes():
            raise ValueError('Visual encoder or preprocessing changed')
    identity=json.loads((cache/'identity.json').read_text(encoding='utf-8'))
    if (identity['parent_sha256']!=data.manifest['parent_sha256'] or identity['manifest_sha256']!=file_sha(data.path)
            or identity['precision']!='float32' or identity['input_channels']!=model.input_channels
            or len(identity['rows'])!=len(data.episodes)):
        raise ValueError('Incompatible feature cache identity')
    features=[]
    for e,row in zip(data.episodes,identity['rows']):
        p=(cache/row['features']).resolve()
        if not p.is_relative_to(cache.resolve()) or row['episode_sha256']!=e['sha256'] or file_sha(p)!=row['sha256']:
            raise ValueError('Feature cache trajectory identity mismatch')
        f=np.load(p,mmap_mode='r',allow_pickle=False)
        if len(f)!=e['frames'] or f.dtype!=np.float32:raise ValueError('Invalid frozen feature array')
        features.append(f)
    return features


def batch_arrays(dataset,features,windows,weights,*,memory_only_warmup=False,event_weight=1.):
    # Prefix + supervised suffix from the SAME actual whole trajectory. Padding
    # never changes memory; no batching across reset, no expert label on prefix.
    prefix=max(start for _,start,_ in windows);length=max(end-start for _,start,end in windows)
    b=len(windows);shape=features[0].shape[1:]
    def empty(t):
        return {'features':np.zeros((b,t,*shape),np.float32),'minimap':np.zeros((b,t,3,224,224),np.uint8),
            'goals':np.zeros((b,t,getattr(dataset,'goal_size',12)),np.float32),'previous':np.tile(np.array(NOOP,np.int64),(b,t,1)),
            'actions':np.tile(np.array(NOOP,np.int64),(b,t,1)),'dt':np.full((b,t,1),.05,np.float32),
            'valid':np.zeros((b,t),bool),'expert':np.zeros((b,t),bool),'weights':np.ones((b,t),np.float32)}
    warm=({'features':np.zeros((b,prefix,*shape),np.float32),'valid':np.zeros((b,prefix),bool)}
          if memory_only_warmup else empty(prefix));main=empty(length)
    for row,(i,start,end) in enumerate(windows):
        d=dataset.episode(i)
        if event_weight!=1.:
            from .supervision import event_multipliers
            # Compute on the whole actual trajectory, before cutting windows.
            events=event_multipliers(d['actions'],d['previous_actions'],d['expert'],d['valid'],event_weight)
        for dest,lo,hi in [(warm,0,start),(main,start,end)]:
            n=hi-lo
            dest['features'][row,:n]=features[i][lo:hi]
            dest['valid'][row,:n]=d['valid'][lo:hi]
            if dest is warm and memory_only_warmup:continue
            dest['minimap'][row,:n]=d['minimap'][lo:hi].transpose(0,3,1,2)
            for dst,key in [('goals','goals'),('previous','previous_actions'),('actions','actions'),('valid','valid')]:dest[dst][row,:n]=d[key][lo:hi]
            dest['dt'][row,:n,0]=d['dt'][lo:hi]
            dest['weights'][row,:n]=weights[dataset.episodes[i]['family']]
            if event_weight!=1.:dest['weights'][row,:n]*=events[lo:hi]
        main['expert'][row,:end-start]=d['expert'][start:end]
    return warm,main


def extend_features(model,data,cache,original,original_source,current_source,output,device,deadline):
    """Re-use SHA-identical old frames; encode genuinely new actual prefixes once."""
    verify_extension(data,original)
    old=reuse_features(model,original,cache,original_source,current_source)
    rows=json.loads((cache/'identity.json').read_text(encoding='utf-8'))['rows']
    by_sha={e['sha256']:(f,r) for e,f,r in zip(original.episodes,old,rows)}
    output.mkdir(exist_ok=False);manifest=[];features=[];reused=0
    model.eval()
    for i,e in enumerate(data.episodes):
        if time.monotonic()>=deadline:raise TimeoutError('Extended feature cache budget expired')
        target=output/f'{i:04d}.npy'
        if e['sha256'] in by_sha:
            _,row=by_sha[e['sha256']];os.link(cache/row['features'],target);reused+=1
        else:
            episode=data.episode(i);chunks=[]
            with torch.inference_mode():
                for rgb in episode['rgb']:
                    t=torch.as_tensor(np.ascontiguousarray(rgb.transpose(2,0,1)),device=device)[None]
                    chunks.append(model.encode(t)[0].cpu().numpy())
            np.save(target,np.stack(chunks),allow_pickle=False)
        features.append(np.load(target,mmap_mode='r',allow_pickle=False))
        manifest.append(dict(episode_sha256=e['sha256'],features=target.name,sha256=file_sha(target)))
    atomic_json(output/'identity.json',dict(parent_sha256=data.manifest['parent_sha256'],manifest_sha256=file_sha(data.path),
        input_channels=model.input_channels,precision='float32',rows=manifest,reused_rows=reused,
        ancestor_cache_identity_sha256=file_sha(cache/'identity.json')))
    return features


def move(batch,device):
    return {k:torch.from_numpy(v).to(device) for k,v in batch.items()}


def apply(model,batch,state=None,labels=True):
    return model(batch['features'],batch['minimap'],batch['goals'],batch['previous'],batch['dt'],
        state=state,valid=batch['valid'],labels=batch['actions'] if labels else None,encoded=True)


def warm_memory(model,batch):
    """Exact causal visual memory; unused heads/minimap never feed h/c.

    Only for full prefixes from one episode, with no reset inside a prefix.
    This is not truncated burn-in or re-use of another checkpoint's h/c.
    """
    state=None
    with torch.no_grad():
        for i in range(batch['features'].shape[1]):
            proposed=model.memory(batch['features'][:,i],state)
            prior=tuple(torch.zeros_like(s) for s in proposed) if state is None else state
            state=tuple(torch.where(batch['valid'][:,i,None,None,None],n,o) for n,o in zip(proposed,prior))
    return state


def yaw_class_balance(data):
    """Counts only approved train expert frames; no dev or automatic prefix."""
    counts=np.zeros(9,np.int64)
    for i in range(len(data.episodes)):
        d=data.episode(i);m=d['expert']&d['valid']
        counts+=np.bincount(d['actions'][m,3],minlength=9)
    if not counts.sum():raise ValueError('No yaw supervision')
    observed=counts>0;weights=np.ones(9,np.float32)
    raw=1/np.sqrt(counts[observed].astype(np.float64))
    raw/=float(np.sum(raw*counts[observed])/counts.sum())
    weights[observed]=np.minimum(raw,4.)
    return counts,weights


def train(args):
    from .scoring import SCORING_VERSION,SELECTION_VERSION
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    required={'max_epochs','max_updates','max_seconds','batch_size','sequence_steps','seed','new_lr','memory_lr','eval_every','patience'}
    if not required<=cfg.keys() or not 1<=cfg['max_epochs']<=20 or not 1<=cfg['max_updates']<=4000:
        raise ValueError('Explicit bounded navigation recipe required')
    if not 0<cfg['max_seconds']<=7200 or not 1<=cfg['batch_size']<=8 or cfg['sequence_steps']!=40 or cfg['patience']!=3:
        raise ValueError('Unregistered sequence/resource budget')
    if args.output.exists() or args.output.resolve()==args.parent.resolve().parent:raise ValueError('Fresh output required; preserve parent')
    if not torch.cuda.is_available() or args.device!='cuda':raise RuntimeError('This training entry is cloud CUDA only')
    args.output.mkdir(parents=True);lock=args.output/'writer.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    began=time.monotonic();deadline=began+cfg['max_seconds'];updates=0;presented=0;error=None;stop='max_epochs';history=[]
    best=None;no_gain=0;features=None;epoch=0
    try:
        torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
        data=NavigationDataset(args.manifest,split='train');weights=family_weights(data)
        if data.direct != (cfg.get('conditioning')=='direct-goal-v1'):
            raise ValueError('Direct-goal and waypoint data cannot be silently mixed')
        from .direct_metrics import DIRECT_SELECTION_VERSION,selection_score
        selection_version=DIRECT_SELECTION_VERSION if data.direct else SELECTION_VERSION
        model,transfer=NavigationPolicy.from_b003(args.parent,expected_sha=data.manifest['parent_sha256'],seed=cfg['seed'],conditioning=cfg.get('conditioning','raw-v1'))
        resume_sha=None;extension=None
        if getattr(args,'resume_checkpoint',None):
            resume_sha=file_sha(args.resume_checkpoint)
            if not args.resume_sha or resume_sha!=args.resume_sha:raise ValueError('Resume model SHA mismatch')
            saved=torch.load(args.resume_checkpoint,map_location='cpu',weights_only=True)
            if (saved.get('schema')!=model.schema or saved.get('architecture')!=model.architecture
                    or saved.get('hud')!=HUD or saved.get('observation')!=VERSION
                    or saved.get('input_channels')!=model.input_channels or saved.get('diagnostic_only')):
                raise ValueError('Incompatible/unapproved diagnostic or data identity for resume')
            if saved.get('data_sha256')!=file_sha(args.manifest):
                original_path=getattr(args,'resume_manifest',None)
                if not original_path or file_sha(original_path)!=saved.get('data_sha256'):
                    raise ValueError('Explicit original manifest required for new training data')
                extension=verify_extension(data,NavigationDataset(original_path))
            # Cache reuse depends on actual frozen vision weights as well as code.
            if any(not torch.equal(value,saved['model'].get(name))
                   for name,value in model.state_dict().items() if name.startswith('vision.')):
                raise ValueError('Resume visual encoder differs from approved cache parent')
            model.load_state_dict(saved['model'],strict=True)
            transfer['resume']={'sha256':resume_sha,'all_parameters_strict':True,'optimizer':'fresh',
                'prior_updates':saved['updates'],'prior_epoch':saved.get('epoch')}
        if cfg.get('geometry_residual'):
            if cfg['geometry_residual']!='v1' or not resume_sha:raise ValueError('Explicit direct parent required for geometry residual')
            model,transfer['geometry_residual']=model.with_geometry_residual(cfg['seed'])
        if cfg.get('goal_representation'):
            if not resume_sha or cfg.get('geometry_residual'):
                raise ValueError('Goal comparison requires original direct parent, not a residual candidate')
            model,transfer['goal_representation']=model.with_goal_representation(cfg['goal_representation'],cfg['seed'])
        if cfg.get('spatial_goal'):
            if (cfg['spatial_goal']!='public-goal-minimap-gaussian-v1' or not resume_sha
                    or cfg.get('geometry_residual') or cfg.get('goal_representation')):
                raise ValueError('Explicit original direct parent required for spatial goal')
            model,transfer['spatial_goal']=model.with_spatial_goal(cfg['seed'])
        if cfg.get('current_frame'):
            if (cfg['current_frame']!='pooled-residual-v1' or not resume_sha
                    or any(cfg.get(k) for k in ('geometry_residual','goal_representation','spatial_goal'))):
                raise ValueError('Explicit original direct parent required for current-frame readout')
            model,transfer['current_frame']=model.with_current_frame(cfg['seed'])
        if cfg.get('yaw_balance','none') not in ('none','inverse_sqrt_capped4_v1'):
            raise ValueError('Unregistered yaw weighting')
        yaw_weights=None;yaw_receipt=None
        if cfg.get('yaw_balance')=='inverse_sqrt_capped4_v1':
            reference=getattr(args,'yaw_balance_manifest',None)
            weight_data=NavigationDataset(reference) if reference else data
            intermediate_path=getattr(args,'resume_manifest',None)
            intermediate=NavigationDataset(intermediate_path) if intermediate_path else None
            ancestry=verify_weight_reference(data,weight_data,intermediate)
            counts,values=yaw_class_balance(weight_data)
            yaw_weights=torch.as_tensor(values,device=args.device)
            yaw_receipt={'version':cfg['yaw_balance'],'train_expert_counts':counts.tolist(),'weights':values.tolist(),
                'reference_manifest_sha256':file_sha(weight_data.path),'reference_ancestry':ancestry}
        model=model.to(args.device)
        memory=list(model.memory.parameters());memory_ids={id(p) for p in memory}
        new=[p for p in model.parameters() if p.requires_grad and id(p) not in memory_ids]
        opt=torch.optim.AdamW([{'params':new,'lr':cfg['new_lr']},{'params':memory,'lr':cfg['memory_lr']}],weight_decay=.01)
        frozen={'recipe':cfg,'scoring_version':SCORING_VERSION,'selection_version':selection_version,
            'manifest_sha256':file_sha(args.manifest),'parent_sha256':file_sha(args.parent),
            'dev_panel_sha256':file_sha(args.dev_panel),'transfer':transfer,'effective_expert_frames_per_epoch':sum(e['expert_frames'] for e in data.episodes),
            'prefix_rule':'full real prefix no-grad (at least requested 20 when available); no start-frame loss',
            'windows':len(list(data.windows(cfg['sequence_steps']))),'source_identity':args.source_identity,
            'resume_sha256':resume_sha,'yaw_balance':yaw_receipt,'data_extension':extension}
        atomic_json(args.output/'frozen-inputs.json',frozen)
        atomic_json(args.output/'status.json',{'phase':'feature_cache','updates':0,'epoch':0})
        cache_start=time.monotonic()
        if getattr(args,'feature_cache',None):
            if not args.feature_cache_source:raise ValueError('Frozen source required to reuse historical cache')
            original_path=getattr(args,'feature_cache_manifest',None)
            if original_path and file_sha(original_path)!=file_sha(data.path):
                features=extend_features(model,data,args.feature_cache,NavigationDataset(original_path),args.feature_cache_source,
                    args.root,args.output/'rgb-feature-cache',args.device,deadline)
            else:features=reuse_features(model,data,args.feature_cache,args.feature_cache_source,args.root)
            atomic_json(args.output/'cache-reuse.json',{'identity_sha256':file_sha(args.feature_cache/'identity.json'),
                'frozen_source_comparison':'encoder/cache builder AST and preprocessing sources identical','minimap_cached':False})
        else:features=build_features(model,data,args.output/'rgb-feature-cache',args.device,deadline)
        cache_seconds=time.monotonic()-cache_start
        expert_limit=cfg.get('max_expert_presentations')
        if expert_limit is not None and (not isinstance(expert_limit,int) or not 1<=expert_limit<=20*sum(e['expert_frames'] for e in data.episodes)):
            raise ValueError('Invalid bounded expert presentation limit')
        for epoch in range(1,cfg['max_epochs']+1):
            if time.monotonic()>=deadline:stop='wall_limit';break
            windows=list(data.windows(cfg['sequence_steps']));random.Random(cfg['seed']+epoch).shuffle(windows)
            losses=[];expert_epoch=0;train_start=time.monotonic();model.train()
            for offset in range(0,len(windows),cfg['batch_size']):
                if updates>=cfg['max_updates'] or time.monotonic()>=deadline:
                    stop='update_limit' if updates>=cfg['max_updates'] else 'wall_limit';break
                warm,main=batch_arrays(data,features,windows[offset:offset+cfg['batch_size']],weights,
                    memory_only_warmup=cfg.get('memory_only_warmup',False))
                if expert_limit is not None:
                    if presented>=expert_limit:stop='expert_limit';break
                    cap_expert_mask(main,expert_limit-presented)
                warm,main=move(warm,args.device),move(main,args.device)
                state=None
                if warm['valid'].shape[1]:
                    if cfg.get('memory_only_warmup',False):state=warm_memory(model,warm)
                    else:
                        with torch.no_grad():state=apply(model,warm,labels=False).state
                opt.zero_grad(set_to_none=True);out=apply(model,main,state)
                loss=masked_bc_loss(out,main['actions'],main['expert'],main['valid'],main['weights'],yaw_weights)
                if not torch.isfinite(loss):raise FloatingPointError('First nonfinite training loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                if not torch.isfinite(norm):raise FloatingPointError('First nonfinite gradient')
                opt.step();updates+=1;n=int((main['expert']&main['valid']).sum());presented+=n;expert_epoch+=n;losses.append(float(loss.detach()))
                if updates%10==0:atomic_json(args.output/'status.json',{'phase':'training','epoch':epoch,'updates':updates,'expert_presentations':presented,'elapsed':time.monotonic()-began})
                if expert_limit is not None and presented>=expert_limit:stop='expert_limit';break
            torch.cuda.synchronize();train_seconds=time.monotonic()-train_start
            evaluate=(epoch%cfg['eval_every']==0 or stop=='expert_limit') and time.monotonic()+30<deadline
            save_checkpoint=not cfg.get('checkpoint_at_eval_only',False) or evaluate or stop!='max_epochs' or epoch==cfg['max_epochs']
            cp=args.output/f'checkpoint-e{epoch:02d}-u{updates:04d}.pt'
            if save_checkpoint:torch.save({'schema':model.schema,'hud':HUD,'observation':VERSION,'architecture':model.architecture,'input_channels':model.input_channels,
                'seed':cfg['seed'],'model':model.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'epoch':epoch,'updates':updates,
                'expert_presentations':presented,'parent_sha256':frozen['parent_sha256'],'data_sha256':frozen['manifest_sha256'],
                'resume_sha256':resume_sha,'yaw_balance':yaw_receipt},cp)
            row={'epoch':epoch,'updates':updates,'expert_presentations':presented,'epoch_expert_frames':expert_epoch,'loss':float(np.mean(losses)) if losses else None,
                'training_seconds':train_seconds,'effective_expert_frames_per_second':expert_epoch/max(train_seconds,1e-9),
                'checkpoint':cp.name if save_checkpoint else None,'checkpoint_sha256':file_sha(cp) if save_checkpoint else None,'cuda_peak_bytes':torch.cuda.max_memory_allocated()}
            if evaluate:
                atomic_json(args.output/'status.json',{'phase':'dev_evaluation','epoch':epoch,'updates':updates,'expert_presentations':presented})
                dest=args.output/f'dev-e{epoch:02d}';remaining=min(600,int(deadline-time.monotonic()))
                evaluation_script='navigation_direct_evaluate.py' if data.direct else 'navigation_evaluate.py'
                command=[sys.executable,str(args.root/'scripts'/evaluation_script),'--root',str(args.root),'--output',str(dest),
                    '--panel',str(args.dev_panel),'--seconds',str(max(1,remaining-5)),'--checkpoint',str(cp),'--model-sha',row['checkpoint_sha256'],'--device',args.device]
                with (args.output/f'dev-e{epoch:02d}.log').open('wb') as stream:
                    subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=remaining)
                dev=json.loads((dest/'result.json').read_text());row['dev']={k:dev[k] for k in ('completed','success','false_arrivals','elapsed_seconds')}
                if dev.get('scoring_version')!=SCORING_VERSION:raise ValueError('Scoring version mismatch; do not mix old checkpoint selection')
                score=selection_score(dev) if data.direct else (dev['success'],-dev['false_arrivals'],-sum(x['longest_no_progress_seconds'] for x in dev['episodes']))
                if best is None or score>tuple(best['score']):
                    best={'score':score,'checkpoint':cp.name,'sha256':row['checkpoint_sha256'],
                        'selection_version':selection_version,'scoring_version':SCORING_VERSION,
                        'selection':'closed-loop dev success, false-arrival, then cumulative translation stalls (whole episode for direct-goal-v2)'};no_gain=0
                else:no_gain+=1
            history.append(row);atomic_json(args.output/'history.json',history)
            if best:atomic_json(args.output/'selected.json',best)
            if no_gain>=cfg['patience']:stop='three_closed_loop_checks_no_gain';break
            if stop!='max_epochs':break
        result={'status':'complete','stop_reason':stop,'updates':updates,'expert_presentations':presented,'epochs':len(history),
            'elapsed_seconds':time.monotonic()-began,'feature_cache_seconds':cache_seconds,'selected':best,'history':history}
        atomic_json(args.output/'result.json',result);atomic_json(args.output/'status.json',{k:v for k,v in result.items() if k!='history'})
        return 0
    except BaseException as exc:
        (args.output/'first-error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        atomic_json(args.output/'result.json',{'status':'failed','error':str(exc),'updates':updates,'expert_presentations':presented,'epoch':epoch,'elapsed_seconds':time.monotonic()-began})
        return 1
    finally:
        if lock.exists():lock.unlink()
