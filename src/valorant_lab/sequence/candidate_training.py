"""Bounded train-only weak-label readout; never trains policy/action weights.

Static image classification can shuffle its own image labels. This is not a
replacement sequence/action learner, and cannot generate human expert labels.
"""
from pathlib import Path
import argparse, json, time, traceback
import numpy as np
import torch
from torch.nn import functional as F
from ..dataset import sha256, write_json
from ..scenario import digest
from .data import SequenceDataset
from .cache import FeatureCache, encoder_identity
from .training import load_policy
from .candidate_readout import CandidateReadout, candidate_vectors


def validate_recipe(c):
    if c['schema'] not in ('visible-candidate-fit-v1','visible-candidate-aim-fit-v1'):
        raise ValueError('Explicit recipe version')
    for name, maximum in [('max_updates',256),('max_presentations',16384),('max_seconds',300)]:
        if type(c[name]) is not int or not 1<=c[name]<=maximum:raise ValueError('Bounded '+name)
    if c['batch_size']!=64 or not 0<float(c['learning_rate'])<=.001:raise ValueError('Fixed small readout recipe')
    if len(set(c['holdout_episodes']))!=4:raise ValueError('Four whole train episodes held out')
    if c['schema']=='visible-candidate-aim-fit-v1':
        from .candidate_aim import RESIDUAL_SCALE
        if (c.get('annotation_schema')!='rendered-head-labels-v1' or c.get('proposal_mode')!='all_components'
                or not c.get('initial_readout') or len(c.get('initial_readout_sha256',''))!=64
                or c.get('residual_scale')!=RESIDUAL_SCALE
                or not 0<float(c.get('localization_weight',0))<=1):
            raise ValueError('Explicit verified head supervision and retained initializer required')


def partition_samples(samples, holdout, episodes):
    seen=set(); masks=[]
    if not set(holdout)<set(episodes):raise ValueError('Internal holdout must belong to approved train')
    for r in samples:
        # Different visible proposals in one expert observation are different
        # auxiliary examples, not duplicate action supervision.
        key=(r['episode'],r['index'],tuple(r.get('box',())))
        if key in seen or r['split']!='train' or r['episode'] not in episodes:
            raise ValueError('Unique approved train samples required')
        seen.add(key)
        if type(r['label']) is not int or r['label'] not in (0,1):raise ValueError('Binary weak label')
        masks.append(r['episode'] in holdout)
    if not any(masks) or all(masks):raise ValueError('Both fit and internal holdout required')
    return np.asarray(masks,bool)


def classification_report(probabilities, labels, samples, selected):
    p=np.asarray(probabilities);y=np.asarray(labels);m=np.asarray(selected,bool)
    def counts(t):
        positive=(y==1)&t;negative=(y==0)&t;pred=p>=.5
        return dict(n=int(t.sum()),positive=int(positive.sum()),negative=int(negative.sum()),
            true_positive=int((pred&positive).sum()),false_negative=int((~pred&positive).sum()),
            false_positive=int((pred&negative).sum()),true_negative=int((~pred&negative).sum()))
    return dict(total=counts(m),by_reason={kind:counts(m&np.array([r['reason']==kind for r in samples]))
        for kind in sorted({r['reason'] for r in samples})})


def train_readout(config, output):
    validate_recipe(config);out=Path(output)
    aim_mode=config['schema']=='visible-candidate-aim-fit-v1'
    if out.exists():raise FileExistsError('New independent output required')
    parent=Path(config['parent']);labels_path=Path(config['samples']);proof_path=Path(config['proofs'])
    for p,key in [(parent,'parent_sha256'),(labels_path,'samples_sha256'),(proof_path,'proofs_sha256')]:
        if sha256(p)!=config[key]:raise ValueError('Frozen input mismatch: '+key)
    if out.resolve()==parent.parent.resolve():raise ValueError('Preserve retained model directory')
    out.mkdir(parents=True);write_json(out/'config.json',config)
    began=time.monotonic();updates=presentations=0
    try:
        torch.set_num_threads(4);torch.manual_seed(config['seed']);np.random.seed(config['seed'])
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available():raise RuntimeError('Cloud GPU required')
        policy=load_policy(parent,'cuda')[0].eval()
        for p in policy.parameters():p.requires_grad_(False)
        encoder=encoder_identity(policy)
        initial=None
        if aim_mode:
            from .candidate_aim import CandidateAimReadout
            initial_path=Path(config['initial_readout'])
            if sha256(initial_path)!=config['initial_readout_sha256']:
                raise ValueError('Readout initializer changed')
            initial=torch.load(initial_path,map_location='cpu',weights_only=True)
            if (initial.get('schema')!='visible-candidate-readout-v1' or initial['encoder']!=encoder
                    or initial['config'].get('proposal_mode')!='all_components'):
                raise ValueError('Retained initializer contract mismatch')
        samples=json.loads(labels_path.read_text());proofs=json.loads(proof_path.read_text())
        sample_limit=40000 if config.get('proposal_mode')=='multiscale_components_v1' else 20000
        if len(samples)>sample_limit:raise ValueError('Bounded appearance sample set required')
        if config.get('proposal_mode') is not None and any(r.get('proposal_mode')!=config['proposal_mode'] for r in samples):
            raise ValueError('Labels and inference proposal contracts differ')
        data_by_path={};episode_sources={};arrays={};cache_by_path={}
        for source in config['sources']:
            path=str(Path(source['dataset']));data=SequenceDataset(path,split='train')
            if not any(p.get('dataset')==path and p['identity']==data.manifest['identity_sha256'] for p in proofs):
                raise ValueError('Dataset absent from annotation proof')
            cache=FeatureCache(source['features'],data,policy)
            data_by_path[path]=data;cache_by_path[path]=cache
            for i,e in enumerate(data.episodes):
                if e['id'] in episode_sources:raise ValueError('Duplicate episode source')
                episode_sources[e['id']]=path;arrays[e['id']]=data.arrays(i)
        holdout=partition_samples(samples,set(config['holdout_episodes']),episode_sources)
        # Recheck the raw provenance once per episode, not once per frame.
        for episode in episode_sources:
            row=next(r for r in samples if r['episode']==episode)
            proof=next(p for p in proofs if p.get('episode')==episode)
            raw=Path(row['raw'])
            if sha256(raw/'episode.json')!=proof['metadata_sha256'] or sha256(raw/'diagnostics.jsonl')!=proof['diagnostics_sha256']:
                raise ValueError('Raw annotation source changed')
            if aim_mode and (proof.get('projection')!='actual_rendered_head_LOS_v1'
                    or sha256(Path(proof['replay_trace']))!=proof['replay_sha256']):
                raise ValueError('Verified rendered train replay proof changed')
        aim_arrays=aim_supervision(samples,arrays) if aim_mode else None
        vectors=[]
        with torch.inference_mode():
            for first in range(0,len(samples),64):
                group=samples[first:first+64];pixels=[];features=[]
                for r in group:
                    e=r['episode'];i=r['index'];a=arrays[e];source=episode_sources[e]
                    if r['dataset']!=source or not (0<=i<len(a['expert'])) or not(a['expert'][i] and a['valid'][i]):
                        raise ValueError('Context/nonexpert/invalid sample cannot learn')
                    pixels.append(a['frames'][i]);features.append(cache_by_path[source].arrays[e][i])
                rgb=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to('cuda')
                spatial=torch.from_numpy(np.stack(features)).to('cuda')
                boxes=torch.tensor([r['box'] for r in group],device='cuda')
                vectors.append(candidate_vectors(spatial,rgb,boxes).cpu())
        # Clone outside inference_mode so autograd may save the constant inputs.
        x=torch.cat(vectors).clone().to('cuda');y=torch.tensor([r['label'] for r in samples],device='cuda',dtype=torch.float32)
        fit=torch.tensor(~holdout,device='cuda')
        if aim_mode:
            head=CandidateAimReadout().cuda()
            old=CandidateReadout();old.load_state_dict(initial['readout'],strict=True)
            head.initialize_from_validity(old)
            # Retain the initializer's normalization with its existing weights.
            # Re-estimating it would silently change all pre-adaptation logits.
            aims,targets,scales=aim_arrays
            aims=torch.tensor(aims,device='cuda',dtype=torch.float32)
            targets=torch.tensor(targets,device='cuda',dtype=torch.float32)
            scales=torch.tensor(scales,device='cuda',dtype=torch.float32)
        else:
            head=CandidateReadout().cuda()
            with torch.no_grad():
                head.mean.copy_(x[fit].mean(0));head.scale.copy_(x[fit].std(0).clamp_min(.001))
        if not torch.isfinite(x).all():raise ValueError('Nonfinite appearance features')
        positive=torch.where(fit&(y==1))[0];negative=torch.where(fit&(y==0))[0]
        if not len(positive) or not len(negative):raise ValueError('Both classes required')
        rng=torch.Generator(device='cuda').manual_seed(config['seed'])
        optimizer=torch.optim.Adam(head.parameters(),lr=config['learning_rate'])
        with torch.inference_mode():
            before_prob=head(x).sigmoid().cpu().numpy() if aim_mode else None
        torch.cuda.synchronize();training_began=time.monotonic();losses=[]
        while updates<config['max_updates'] and presentations+64<=config['max_presentations']:
            if time.monotonic()-training_began>=config['max_seconds']:break
            ids=torch.cat((positive[torch.randint(len(positive),(32,),device='cuda',generator=rng)],
                           negative[torch.randint(len(negative),(32,),device='cuda',generator=rng)]))
            if aim_mode:
                logits,residual=head.outputs(x[ids])
                selected=y[ids]==1
                predicted=aims[ids]+residual*scales[ids]
                localization=F.smooth_l1_loss(predicted[selected],targets[ids][selected],beta=2.)
                loss=F.binary_cross_entropy_with_logits(logits,y[ids])+config['localization_weight']*localization
            else:
                loss=F.binary_cross_entropy_with_logits(head(x[ids]),y[ids])
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step();updates+=1;presentations+=64;losses.append(float(loss.detach()))
            if updates%32==0:write_json(out/'status.json',dict(phase='learning',updates=updates,presentations=presentations,updated=time.time()))
        torch.cuda.synchronize();train_seconds=time.monotonic()-training_began
        with torch.inference_mode():
            prob=head.eval()(x).sigmoid().cpu().numpy()
            predicted_aim=(aims+head.outputs(x)[1]*scales).cpu().numpy() if aim_mode else None
        labels=y.cpu().numpy();checkpoint=out/'readout-final.pt'
        torch.save(dict(schema='visible-candidate-aim-v1' if aim_mode else 'visible-candidate-readout-v1',
                        readout={k:v.cpu() for k,v in head.state_dict().items()},
                        encoder=encoder,parent_sha256=config['parent_sha256'],config=config,
                        updates=updates,presentations=presentations),checkpoint)
        if sha256(parent)!=config['parent_sha256'] or encoder_identity(policy)!=encoder:
            raise ValueError('Retained parent/encoder changed')
        result=dict(status='completed',schema='visible-candidate-fit-result-v1',updates=updates,
            policy_updates=0,presentations=presentations,train_seconds=train_seconds,
            seconds=time.monotonic()-began,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
            config_sha256=digest(config),samples_sha256=config['samples_sha256'],
            fit=classification_report(prob,labels,samples,~holdout),
            internal_holdout=classification_report(prob,labels,samples,holdout),
            selection='Only final checkpoint; fixed0.5 decision, no validation tuning',
            weak_label_limit='Offline projection/live state labels; visually ambiguous death transition may be irreducible',
            final_loss=losses[-1] if losses else None,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),not_promoted=True)
        if aim_mode:
            if sha256(initial_path)!=config['initial_readout_sha256']:
                raise ValueError('Retained initializer was overwritten')
            result.update(schema='visible-candidate-aim-fit-result-v1',
                supervision='Verified original train RGB; rendered visible head projection; geometric proxy only',
                initializer_sha256=config['initial_readout_sha256'],
                initializer_fit=classification_report(before_prob,labels,samples,~holdout),
                initializer_holdout=classification_report(before_prob,labels,samples,holdout),
                localization_fit=aim_report(predicted_aim,targets.cpu().numpy(),labels,~holdout),
                localization_holdout=aim_report(predicted_aim,targets.cpu().numpy(),labels,holdout),
                initializer_localization_fit=aim_report(aims.cpu().numpy(),targets.cpu().numpy(),labels,~holdout),
                initializer_localization_holdout=aim_report(aims.cpu().numpy(),targets.cpu().numpy(),labels,holdout))
            write_json(out/'aim-predictions.json',[
                dict(episode=r['episode'],index=r['index'],box=r['box'],label=r['label'],
                     target_aim=r['target_aim'],predicted_aim=point.tolist(),
                     probability=float(p),internal_holdout=bool(h))
                for r,point,p,h in zip(samples,predicted_aim,prob,holdout)])
        write_json(out/'predictions.json',[dict(episode=r['episode'],index=r['index'],reason=r['reason'],label=r['label'],
            probability=float(p),internal_holdout=bool(h)) for r,p,h in zip(samples,prob,holdout)])
        write_json(out/'result.json',result);return result
    except BaseException as error:
        write_json(out/'first-error.json',dict(error=repr(error),traceback=traceback.format_exc(),updates=updates,presentations=presentations))
        raise


def aim_supervision(samples,arrays):
    """Targets are current verified RGB labels, never previous/future actions."""
    aims=[];targets=[];scales=[]
    for r in samples:
        shape=arrays[r['episode']]['frames'].shape
        h,w=shape[1:3];point=r.get('target_aim')
        base=np.asarray(r['aim'],dtype=float);box=np.asarray(r['box'],dtype=float)
        if (base.shape!=(2,) or box.shape!=(4,) or not np.isfinite(base).all()
                or not np.isfinite(box).all() or np.any(box[2:]<box[:2])):
            raise ValueError('Finite proposal geometry required')
        scale=np.maximum(box[2:]-box[:2]+3,4.)
        if r['label']==1:
            point=np.asarray(point,dtype=float)
            if (point.shape!=(2,) or not np.isfinite(point).all() or not (0<=point[0]<w and 0<=point[1]<h)
                    or np.any(np.abs((point-base)/scale)>1)):
                raise ValueError('Positive target must be visible and representable')
        else:
            if point is not None:raise ValueError('Negative must have no privileged aim target')
            point=base
        aims.append(base);targets.append(point);scales.append(scale)
    return np.stack(aims),np.stack(targets),np.stack(scales)


def aim_report(predicted,targets,labels,selected):
    mask=np.asarray(selected,bool)&(np.asarray(labels)==1)
    error=np.asarray(predicted)[mask]-np.asarray(targets)[mask]
    return dict(n=int(mask.sum()),
        median_error_pixels=np.median(error,axis=0).tolist() if len(error) else None,
        abs_p95_pixels=np.percentile(np.abs(error),95,axis=0).tolist() if len(error) else None,
        within_2px_fraction=float(np.mean(np.max(np.abs(error),axis=1)<=2)) if len(error) else None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(train_readout(json.loads(a.config.read_text()),a.output)))


if __name__=='__main__':main()
