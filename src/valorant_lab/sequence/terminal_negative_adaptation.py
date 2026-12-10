"""Bounded RGB classifier repair using audited terminal-scene negatives.

World state is used only to audit offline labels. No action policy, encoder,
aim readout, runtime threshold, or original checkpoint is changed here.
"""
from pathlib import Path
import argparse
import json
import math
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from ..dataset import sha256, write_json
from .auxiliary_visual import load_bundle
from .candidate_readout import CandidateReadout
from .candidate_validity_adaptation import load_features, classification_groups


def validate_recipe(c):
    if (c.get('schema') != 'terminal-negative-adaptation-v1'
            or c.get('proposal_mode') != 'all_components'
            or c.get('sampling') != 'teacher16-positive16-negative16-terminal16-hard-v1'
            or c.get('batch_size') != 64
            or c.get('guard_weight') != 4. or c.get('guard_top_k') != 128):
        raise ValueError('Explicit terminal-negative recipe required')
    for key, cap in [('max_updates',64),('max_presentations',4096),
                     ('max_seconds',180),('max_guard_presentations',2000000)]:
        if type(c.get(key)) is not int or not 1 <= c[key] <= cap:
            raise ValueError('Bounded '+key)
    lr=c.get('learning_rate')
    if (isinstance(lr,bool) or not isinstance(lr,(int,float))
            or not math.isfinite(lr) or not 0 < lr <= 1e-5
            or type(c.get('seed')) is not int):
        raise ValueError('Conservative finite rate and explicit seed required')


def cohorts(labels, holdout, terminal, probabilities):
    y,h,t,p=[np.asarray(v) for v in (labels,holdout,terminal,probabilities)]
    if (y.ndim != 1 or any(v.shape != y.shape for v in (h,t,p))
            or h.dtype != bool or t.dtype != bool or not np.isin(y,[0,1]).all()
            or not np.isfinite(p).all() or ((p<0)|(p>1)).any()
            or np.any(t&(y!=0))):
        raise ValueError('Aligned audited binary visual inputs required')
    fit=~h
    masks=[fit&~t&(y==1),fit&~t&(y==0),fit&t,fit&t&(p>=.5)]
    pools=[np.flatnonzero(m) for m in masks]
    if any(not len(v) for v in pools):
        raise ValueError('Every fit cohort requires actual evidence')
    guard=np.flatnonzero(fit&((p>=.5)==(y==1)))
    return pools,guard


def sample_indices(pools, generator):
    if len(pools)!=4 or any(not len(p) for p in pools):
        raise ValueError('Four nonempty fit-only cohorts required')
    return torch.cat([p[torch.randint(len(p),(16,),device=p.device,generator=generator)] for p in pools])


def decision_retention_loss(logits, prior, labels, top_k=128):
    if (logits.ndim!=1 or logits.shape!=prior.shape or logits.shape!=labels.shape or not len(logits)):
        raise ValueError('Matched retained decisions required')
    sign=1.-2.*labels.to(logits.dtype)
    deterioration=F.relu((logits.sigmoid()-prior.detach())*sign).square()
    return deterioration.topk(min(top_k,len(deterioration))).values.mean()


def terminal_counts(probabilities, terminal, holdout):
    return {part:dict(n=int((terminal&(holdout==held)).sum()),
                     fp=int((terminal&(holdout==held)&(probabilities>=.5)).sum()))
            for held,part in [(False,'fit'),(True,'holdout')]}


def evaluate_gate(before, after, before_terminal, after_terminal):
    """Fixed rule: halve fit terminal FP, no held-out/old decision regression."""
    failures={}
    for group,old in before.items():
        new=after[group]
        if (old['n'],old['positive']) != (new['n'],new['positive']):
            raise ValueError('Same images required for before/after gate')
        if new['tp']<old['tp']:failures[group+'_tp']={'before':old['tp'],'after':new['tp']}
        if new['fp']>old['fp']:failures[group+'_fp']={'before':old['fp'],'after':new['fp']}
    for part in ('fit','holdout'):
        if before_terminal[part]['n']!=after_terminal[part]['n']:
            raise ValueError('Same terminal cohort required')
        limit=before_terminal[part]['fp']//2 if part=='fit' else before_terminal[part]['fp']
        if after_terminal[part]['fp']>limit:
            failures['terminal_'+part]={'limit':limit,'after':after_terminal[part]['fp']}
    return dict(passed=not failures,failures=failures,
                rule='halve-fit-terminal-fp-and-preserve-all-old-groups-v1')


def _verified(path, wanted):
    path=Path(path)
    if sha256(path)!=wanted:raise ValueError('Frozen input changed: '+path.name)
    return path


def validate_terminal_row(row, trace, death_time):
    state=trace['before']
    age=state['simulation_time']-death_time
    if (row.get('terminal_negative') is not True or row.get('label')!=0
            or not math.isfinite(age) or age<.4999
            or not math.isfinite(row['death_age']) or abs(row['death_age']-age)>1e-5
            or trace['index']!=row['index'] or state['step']!=row['index']
            or trace['rgb_sha256']!=row['rgb_sha256'] or trace['expert'] is not False
            or trace.get('policy_action_supervision') is not False
            or state['enemies_spawned']<=0 or not state['enemy_states']
            or not all(e['dead'] for e in state['enemy_states'])):
        raise ValueError('Unverified negative label or nonexpert boundary')


def audited_inputs(c, initial):
    old_path=_verified(c['old_config'],c['old_config_sha256'])
    old_config=json.loads(old_path.read_text())
    data,y,h,d,rows,encoder=load_features(old_config,initial)
    audit=json.loads(_verified(c['old_audit'],c['old_audit_sha256']).read_text())
    dead=np.load(_verified(c['old_death_mask'],c['old_death_mask_sha256']),allow_pickle=False)
    age=np.load(_verified(c['old_death_age'],c['old_death_age_sha256']),allow_pickle=False)
    if (audit['status']!='completed' or audit['rows']!=len(rows)
            or dead.dtype!=bool or dead.shape!=(len(rows),) or age.shape!=dead.shape
            or not np.isfinite(age).all()):
        raise ValueError('Audited old terminal cohort identity mismatch')
    terminal=dead&(age>=.5)
    bundle=Path(c['new_bundle'])
    nx,nr,nh=load_bundle(bundle,c['new_bundle_sha256'],encoder=encoder,parent_sha256=initial['parent_sha256'])
    manifest=json.loads((bundle/'manifest.json').read_text());collection=manifest.get('collection',{})
    if (collection.get('schema')!='replayed-train-postdeath-camera-v1'
            or collection.get('expert_action_labels') is not False or collection.get('min_death_age')!=.5):
        raise ValueError('Audited postdeath camera collection required')
    _verified(bundle/collection['path'],collection['sha256'])
    traces={}
    for name,wanted in collection['trace_files'].items():
        path=(bundle/name).resolve()
        if not path.is_relative_to(bundle.resolve()):raise ValueError('Trace escaped bundle')
        _verified(path,wanted)
        trace=[json.loads(line) for line in path.read_text().splitlines()]
        traces[(path.parts[-3],int(path.parent.name.removeprefix('camera')))]=(dict((r['index'],r) for r in trace),trace[0]['before']['simulation_time'])
    for row in nr:
        trace,death_time=traces[(row['episode'],row['camera_variant'])]
        validate_terminal_row(row,trace[row['index']],death_time)
    return (np.concatenate([data,nx]),np.concatenate([y,np.zeros(len(nr),dtype=y.dtype)]),
            np.concatenate([h,nh]),d,np.concatenate([terminal,np.ones(len(nr),dtype=bool)]),
            rows+nr,len(rows),encoder)


def adapt_terminal(c, output):
    validate_recipe(c);out=Path(output);initializer=Path(c['initializer'])
    if out.exists() or out.resolve()==initializer.parent.resolve():
        raise FileExistsError('Fresh independent output required')
    _verified(initializer,c['initializer_sha256']);out.mkdir(parents=True);write_json(out/'config.json',c)
    begin=time.monotonic();updates=presentations=guard_presentations=0
    try:
        if not torch.cuda.is_available():raise RuntimeError('Cloud GPU required')
        torch.set_num_threads(4);torch.manual_seed(c['seed'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        initial=torch.load(initializer,map_location='cpu',weights_only=True)
        if initial['schema']!='visible-candidate-readout-v1':raise ValueError('Classifier-only checkpoint required')
        data,y,h,domain,t,rows,old_n,encoder=audited_inputs(c,initial)
        head=CandidateReadout().cuda();head.load_state_dict(initial['readout'],strict=True)
        buffers={k:v.clone() for k,v in head.named_buffers()};head.eval()
        x=torch.from_numpy(data).cuda();labels=torch.tensor(y,device='cuda',dtype=torch.float32)
        def probabilities():
            with torch.inference_mode():return torch.cat([head(x[i:i+512]).sigmoid() for i in range(0,len(x),512)])
        teacher=probabilities().detach().clone();before_p=teacher.cpu().numpy()
        pools,guard=cohorts(y,h,t,before_p)
        if len(guard)*c['max_updates']>c['max_guard_presentations']:
            raise ValueError('Guard presentation cap exceeded')
        write_json(out/'sampling.json',dict(pools=[p.tolist() for p in pools],guard=guard.tolist(),fit_only=True,
                  labels='auxiliary_visual_never_expert_actions',whole_origin_holdout=True))
        pools=[torch.from_numpy(p).cuda() for p in pools];guard=torch.from_numpy(guard).cuda()
        before=classification_groups(before_p[:old_n],y[:old_n],h[:old_n],domain);bt=terminal_counts(before_p,t,h)
        rng=torch.Generator(device='cuda').manual_seed(c['seed']);optimizer=torch.optim.Adam(head.parameters(),lr=c['learning_rate'])
        torch.cuda.synchronize();train_start=time.monotonic();head.train()
        while updates<c['max_updates'] and presentations+64<=c['max_presentations']:
            if time.monotonic()-train_start>=c['max_seconds']:break
            ids=sample_indices(pools,rng);target=teacher[ids].clone();target[32:]=0.
            loss=F.binary_cross_entropy_with_logits(head(x[ids]),target)
            loss=loss+c['guard_weight']*decision_retention_loss(head(x[guard]),teacher[guard],labels[guard],c['guard_top_k'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite classifier loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
            updates+=1;presentations+=64;guard_presentations+=len(guard)
            if updates%16==0:write_json(out/'status.json',dict(status='running',updates=updates,presentations=presentations,guard_presentations=guard_presentations))
        torch.cuda.synchronize();train_seconds=time.monotonic()-train_start;head.eval();after_p=probabilities().cpu().numpy()
        after=classification_groups(after_p[:old_n],y[:old_n],h[:old_n],domain);at=terminal_counts(after_p,t,h)
        for name,value in head.named_buffers():
            if not torch.equal(value,buffers[name]):raise ValueError('Frozen normalization changed')
        checkpoint=out/'readout-final.pt';torch.save(dict(schema='visible-candidate-readout-v1',encoder=encoder,parent_sha256=initial['parent_sha256'],
                    config=c,updates=updates,presentations=presentations,readout={k:v.cpu() for k,v in head.state_dict().items()}),checkpoint)
        _verified(initializer,c['initializer_sha256']);np.save(out/'probabilities-final.npy',after_p,allow_pickle=False)
        result=dict(status='completed',updates=updates,presentations=presentations,guard_presentations=guard_presentations,
                    before=before,after=after,before_terminal=bt,after_terminal=at,offline_gate=evaluate_gate(before,after,bt,at),
                    checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),initializer_sha256=c['initializer_sha256'],
                    policy_updates=0,aim_updates=0,encoder_updates=0,train_seconds=train_seconds,seconds=time.monotonic()-begin,
                    effective_presentations_per_second=presentations/max(train_seconds,1e-6),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    selection='Fixed final checkpoint only',promoted=False,realtime_certified=False)
        write_json(out/'result.json',result);write_json(out/'status.json',dict(status='completed',updates=updates,presentations=presentations));return result
    except BaseException as error:
        write_json(out/'first-error.json',dict(error=repr(error),traceback=traceback.format_exc(),updates=updates,presentations=presentations))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    adapt_terminal(json.loads(Path(a.config).read_text()),a.output)


if __name__=='__main__':main()
