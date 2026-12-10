"""Bounded classifier-only coverage adaptation; never action supervision.

Rehearse the retained classifier's probabilities on old images. New positive
labels come from visible train heads; new negatives come only from a verified
enemy-free train collection. Aim, recurrent policy and encoder are untouched.
"""
from pathlib import Path
import argparse
import json
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from ..dataset import sha256, write_json
from .auxiliary_visual import approved_origins, load_bundle
from .candidate_readout import CandidateReadout, READOUT_INPUTS


def validate_recipe(c):
    if (c.get('schema') != 'classifier-coverage-adaptation-v1'
            or c.get('proposal_mode') != 'all_components' or c.get('batch_size') != 64
            or c.get('sampling') != 'teacher32-positive16-background16-v1'):
        raise ValueError('Registered classifier-only recipe required')
    for name, limit in [('max_updates',64), ('max_presentations',4096), ('max_seconds',120)]:
        if type(c[name]) is not int or not 1 <= c[name] <= limit:
            raise ValueError('Bounded ' + name)
    if not 0 < c['learning_rate'] <= .00005 or type(c['seed']) is not int:
        raise ValueError('Conservative learning rate and explicit seed required')
    guard=c.get('rejection_guard')
    if guard is not None and guard!=dict(schema='fit-negative-monotonic-v1',top_k=128,weight=4.,max_presentations=1000000):
        raise ValueError('One preregistered rejection-retention guard required')


def coverage_pools(labels, holdout, domain, probabilities):
    """Frozen training pools. Holdout mistakes never enter hard mining."""
    y,h,d,p = [np.asarray(x) for x in (labels, holdout, domain, probabilities)]
    if (y.ndim != 1 or any(x.shape != y.shape for x in (h,d,p)) or h.dtype != bool
            or not np.isin(y,[0,1]).all() or not np.isin(d,[0,1,2]).all()
            or not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
        raise ValueError('Aligned finite binary coverage inputs required')
    masks = [(d==0)&(y==1), (d==0)&(y==0), (d==1)&(y==1), d==2,
             (d==2)&(p>=.5)]
    if np.any((d==2)&(y!=0)):
        raise ValueError('Background collection must be unambiguous negatives')
    pools = [np.flatnonzero(m&~h) for m in masks]
    if any(not len(a) for a in pools):
        raise ValueError('All preregistered fit pools must have evidence')
    return pools


def mixed_indices(pools, rng):
    counts=(16,16,16,8,8)
    if len(pools)!=len(counts):
        raise ValueError('Five frozen pools required')
    return torch.cat([p[torch.randint(len(p),(n,),device=p.device,generator=rng)]
                      for p,n in zip(pools,counts)])


def rejection_pool(labels,holdout,domain,initial_probabilities):
    # Preserve already correct negative decisions, not the teacher's known
    # false positives. Ambiguous negative examples receive no new hard label.
    y,h,d,p=[np.asarray(v) for v in (labels,holdout,domain,initial_probabilities)]
    coverage_pools(y,h,d,p)
    ids=np.flatnonzero(~h&(d<2)&(y==0)&(p<.5))
    if not len(ids):raise ValueError('No fit rejection cohort')
    return ids


def rejection_loss(logits,teacher_probabilities,top_k):
    if logits.ndim!=1 or logits.shape!=teacher_probabilities.shape or not len(logits):
        raise ValueError('Aligned frozen rejection cohort required')
    # A probability increase is penalized; improved rejection is not. The
    # worst fixed-size tail prevents easy negatives diluting rare regressions.
    growth=F.relu(logits.sigmoid()-teacher_probabilities.detach()).square()
    return growth.topk(min(top_k,len(growth))).values.mean()


def classification_groups(probabilities, labels, holdout, domain):
    predicted=probabilities>=.5
    result={}
    for index,name in enumerate(('old','rollout','background')):
        for held,part in ((False,'fit'),(True,'holdout')):
            mask=(domain==index)&(holdout==held);positive=labels==1
            result[name+'_'+part] = dict(n=int(mask.sum()),positive=int((mask&positive).sum()),
                tp=int((mask&positive&predicted).sum()),fn=int((mask&positive&~predicted).sum()),
                fp=int((mask&~positive&predicted).sum()),tn=int((mask&~positive&~predicted).sum()))
    return result


def offline_gate(metrics, limits):
    actual=dict(rollout_fit_fn_max=metrics['rollout_fit']['fn'],background_fit_fp_max=metrics['background_fit']['fp'],
        old_holdout_tp_min=metrics['old_holdout']['tp'],rollout_holdout_tp_min=metrics['rollout_holdout']['tp'],
        old_holdout_fp_max=metrics['old_holdout']['fp'],rollout_holdout_fp_max=metrics['rollout_holdout']['fp'],
        background_holdout_fp_max=metrics['background_holdout']['fp'])
    if set(limits)!=set(actual):
        raise ValueError('Full preregistered retention gate required')
    failed={k:dict(actual=v,limit=limits[k]) for k,v in actual.items()
            if (v>limits[k] if k.endswith('_max') else v<limits[k])}
    return dict(passed=not failed,failed=failed,actual=actual,limits=limits)


def load_features(config, initial):
    cache=Path(config['cache']);identity_path=cache/'cache-identity.json'
    if sha256(identity_path)!=config['cache_identity_sha256']:
        raise ValueError('Verified feature-cache receipt changed')
    identity=json.loads(identity_path.read_text())
    if (identity['encoder']!=initial['encoder'] or identity['parent_sha256']!=config['parent_sha256']
            or identity['readout_sha256']!=config['initializer_sha256'] or identity['gradient_updates']!=0
            or identity['old_recipe_sha256']!=config['old_recipe_sha256']
            or identity['rollouts_sha256']!=config['rollouts_sha256']):
        raise ValueError('Cache belongs to a different model or corpus')
    names={d+'-'+suffix for d in ('old','rollout') for suffix in
           ('vectors.npy','holdout.npy','initial-probabilities.npy','rows.json')}
    if set(identity['files'])!=names:
        raise ValueError('Exact reviewed feature cache required')
    for name in names:
        if sha256(cache/name)!=identity['files'][name]:
            raise ValueError('Frozen features or labels changed')
    recipe=json.loads(Path(config['old_recipe']).read_text());origins=approved_origins(recipe)
    if recipe['parent_sha256']!=config['parent_sha256']:
        raise ValueError('Different rehearsal parent')
    arrays=[];rows=[];holds=[]
    for d in ('old','rollout'):
        x=np.load(cache/(d+'-vectors.npy'),allow_pickle=False)
        h=np.load(cache/(d+'-holdout.npy'),allow_pickle=False)
        r=json.loads((cache/(d+'-rows.json')).read_text())
        expected=np.asarray([origins[t['episode']]['role']=='holdout' for t in r])
        if (x.shape!=(len(r),READOUT_INPUTS) or x.dtype!=np.float32 or not np.isfinite(x).all()
                or h.dtype!=bool or not np.array_equal(h,expected)):
            raise ValueError('Whole-origin partition or feature contract changed')
        arrays.append(x);rows.append(r);holds.append(h)
    if rows[0]!=json.loads(Path(recipe['samples']).read_text()):
        raise ValueError('Old image supervision differs from audited input')
    x,r,h=load_bundle(config['rollouts'],config['rollouts_sha256'],encoder=initial['encoder'],parent_sha256=config['parent_sha256'])
    if r!=rows[1] or not np.array_equal(x,arrays[1]) or not np.array_equal(h,holds[1]):
        raise ValueError('Cached rollout differs from approved bundle')
    background=Path(config['background']);manifest=json.loads((background/'manifest.json').read_text())
    x,r,h=load_bundle(background,config['background_sha256'],encoder=initial['encoder'],parent_sha256=config['parent_sha256'])
    collection=manifest.get('collection',{})
    if (collection.get('schema')!='policy-with-controlled-train-camera-v1'
            or collection.get('expert_action_labels') is not False or collection.get('path')!='collection.json'
            or sha256(background/'collection.json')!=collection.get('sha256')):
        raise ValueError('Explicit nonexpert controlled collection required')
    if any(o['scenario']['enemy_probability']!=0 for o in manifest['origins'].values()):
        raise ValueError('Negative coverage must originate from existing empty scenes')
    if (any(t['episode'] not in origins or t['role']!=origins[t['episode']]['role'] for t in r)
            or any(t['label']!=0 or t['reason']!='no_visible_head' for t in r)):
        raise ValueError('Background role or label changed')
    arrays.append(x);rows.append(r);holds.append(h)
    flat=[t for group in rows for t in group]
    return (np.concatenate(arrays),np.asarray([t['label'] for t in flat]),np.concatenate(holds),
            np.concatenate([np.full(len(r),i) for i,r in enumerate(rows)]),flat,identity['encoder'])


def adapt_validity(config, output):
    validate_recipe(config)
    parent=Path(config['parent']);initializer=Path(config['initializer']);out=Path(output)
    if out.exists() or out.resolve() in (parent.parent.resolve(),initializer.parent.resolve()):
        raise FileExistsError('Fresh independent candidate directory required')
    protected=[(parent,'parent_sha256'),(initializer,'initializer_sha256'),(Path(config['old_recipe']),'old_recipe_sha256')]
    for path,key in protected:
        if sha256(path)!=config[key]:raise ValueError('Frozen input identity changed')
    out.mkdir(parents=True);write_json(out/'config.json',config)
    updates=presentations=guard_presentations=0;begin=time.monotonic()
    try:
        torch.set_num_threads(4);torch.manual_seed(config['seed'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available():raise RuntimeError('Cloud GPU required')
        initial=torch.load(initializer,map_location='cpu',weights_only=True)
        if initial['schema']!='visible-candidate-readout-v1':raise ValueError('Classifier-only initializer required')
        data,labels,hold,domain,rows,encoder=load_features(config,initial)
        head=CandidateReadout().cuda();head.load_state_dict(initial['readout'],strict=True)
        normalization={k:v.clone() for k,v in head.named_buffers()}
        x=torch.from_numpy(data).cuda();y=torch.tensor(labels,device='cuda',dtype=torch.float32)
        def probabilities():
            with torch.inference_mode():
                return torch.cat([head(x[i:i+512]).sigmoid() for i in range(0,len(x),512)])
        teacher=probabilities().detach().clone();before_p=teacher.cpu().numpy()
        pools=coverage_pools(labels,hold,domain,before_p)
        guard=config.get('rejection_guard');guard_ids=None
        if guard is not None:
            ids=rejection_pool(labels,hold,domain,before_p)
            if len(ids)*config['max_updates']>guard['max_presentations']:
                raise ValueError('Rejection cohort exceeds frozen presentation budget')
            guard_ids=torch.tensor(ids,device='cuda')
            write_json(out/'rejection-cohort.json',dict(indices=ids.tolist(),fit_only=True,initial_correct_negatives=True,
                weight=guard['weight'],top_k=guard['top_k'],max_presentations=guard['max_presentations']))
        write_json(out/'sampling.json',dict(pool_sizes=[len(p) for p in pools],counts=[16,16,16,8,8],
            indices=pools_to_lists(pools),fit_only=True,teacher_frozen=True,labels='auxiliary_visual_not_actions'))
        pools=[torch.tensor(p,device='cuda') for p in pools]
        before=classification_groups(before_p,labels,hold,domain)
        rng=torch.Generator(device='cuda').manual_seed(config['seed']);optimizer=torch.optim.Adam(head.parameters(),lr=config['learning_rate'])
        torch.cuda.synchronize();training_start=time.monotonic();head.train()
        while updates<config['max_updates'] and presentations+64<=config['max_presentations']:
            if time.monotonic()-training_start>=config['max_seconds']:break
            ids=mixed_indices(pools,rng);targets=y[ids].clone();targets[:32]=teacher[ids[:32]]
            loss=F.binary_cross_entropy_with_logits(head(x[ids]),targets)
            if guard_ids is not None:
                loss=loss+guard['weight']*rejection_loss(head(x[guard_ids]),teacher[guard_ids],guard['top_k'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite classifier loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
            updates+=1;presentations+=64
            if guard_ids is not None:guard_presentations+=len(guard_ids)
            if updates%32==0:write_json(out/'status.json',dict(phase='learning',updates=updates,presentations=presentations,guard_presentations=guard_presentations))
        torch.cuda.synchronize();train_seconds=time.monotonic()-training_start;head.eval()
        after_p=probabilities().cpu().numpy();after=classification_groups(after_p,labels,hold,domain)
        for name,value in head.named_buffers():
            if not torch.equal(value,normalization[name]):raise ValueError('Frozen normalization changed')
        checkpoint=out/'readout-final.pt';torch.save(dict(schema='visible-candidate-readout-v1',encoder=encoder,
            parent_sha256=config['parent_sha256'],config=config,updates=updates,presentations=presentations,
            readout={k:v.cpu() for k,v in head.state_dict().items()}),checkpoint)
        for path,key in protected:
            if sha256(path)!=config[key]:raise ValueError('Retained model/input changed during learning')
        np.save(out/'probabilities-final.npy',after_p,allow_pickle=False)
        result=dict(status='completed',updates=updates,presentations=presentations,guard_presentations=guard_presentations,policy_updates=0,encoder_updates=0,aim_updates=0,
            initializer_sha256=config['initializer_sha256'],parent_sha256=config['parent_sha256'],checkpoint=str(checkpoint),
            checkpoint_sha256=sha256(checkpoint),before=before,after=after,offline_gate=offline_gate(after,config['offline_gate']),
            train_seconds=train_seconds,visual_presentations_per_second=presentations/max(train_seconds,1e-6),wall_seconds=time.monotonic()-begin,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),selection='Final only; not a gameplay result',not_promoted=True)
        write_json(out/'result.json',result);return result
    except BaseException as e:
        write_json(out/'first-error.json',dict(error=repr(e),traceback=traceback.format_exc(),updates=updates,presentations=presentations));raise


def pools_to_lists(pools):
    return [p.tolist() for p in pools]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(adapt_validity(json.loads(args.config.read_text()),args.output)))


if __name__=='__main__':main()
