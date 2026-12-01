"""Opt-in train-only policy retention; never supplies policy observations."""
from __future__ import annotations
import numpy as np
from .dataset import expert_sample_mask


def protected_training_indices(episodes, selected, excluded_scenarios):
    """Choose original train histories; validation/dev/test cannot enter."""
    if any(meta['split'] != 'train' for _, meta in episodes):
        raise ValueError('Retention requires training episodes only')
    selected=np.asarray(selected)
    counts=[int(expert_sample_mask(meta).sum()) for _,meta in episodes]
    total=sum(counts)
    if (selected.ndim!=1 or selected.dtype.kind not in 'iu' or not len(selected)
            or selected[0]<0 or selected[-1]>=total or np.any(selected[1:]<=selected[:-1])):
        raise ValueError('Retention requires sorted unique valid training indices')
    result=[];offset=0
    for (_,meta),count in zip(episodes,counts):
        end=offset+count
        if meta['scenario']['id'] not in excluded_scenarios:
            result.extend(selected[(selected>=offset)&(selected<end)])
        offset=end
    if not result:
        raise ValueError('No protected training samples remain')
    return np.asarray(result,dtype=np.int64)


def categorical_retention_loss(student, teacher_probabilities):
    """Mean KL(teacher || student), averaged over samples and action heads.

    Teacher distributions are detached, including when a caller supplied a live
    graph. Training drivers fit them only from an immutable teacher and train RGB.
    """
    import torch
    heads=student.distribution
    if len(heads)!=len(teacher_probabilities) or not heads:
        raise ValueError('Retention action heads differ')
    losses=[]
    for head,probabilities in zip(heads,teacher_probabilities):
        target=probabilities.detach()
        if target.shape!=head.probs.shape:
            raise ValueError('Retention probability shape differs')
        losses.append((target*(target.clamp_min(1e-20).log()-head.logits)).sum(-1))
    return torch.stack(losses,dim=1).mean()


def rehearse_with_retention(model, teacher_probabilities, protected, *, coefficient=1., batch_size=128):
    """An experimental supervised chunk with an immutable train-history anchor.

    Rehearsal's saved update counter also seeds the independent anchor sampler.
    The driver must freeze teacher identity and options in checkpoint metadata.
    No teacher or cached RGB is attached to the deployable policy.
    """
    import torch
    from .bc_objective import behavioral_loss
    if not np.isfinite(coefficient) or not 0 < coefficient <= 4 or batch_size < 1 or not len(protected):
        raise ValueError('Retention needs a bounded positive coefficient and nonempty batch')
    model.policy.set_training_mode(True)
    rows=[]
    for _ in range(model.rehearsal_identity['updates_per_rollout']):
        images,actions=model._rehearsal_batch()
        images,actions=images.to(model.device),actions.to(model.device)
        bc=behavioral_loss(model.policy.get_distribution(images),actions,model._rehearsal_weights)
        rng=np.random.default_rng(np.random.SeedSequence([model.rehearsal_identity['seed'],model.rehearsal_updates,1901]))
        indices=rng.choice(protected,min(batch_size,len(protected)),replace=False)
        original,_=model._rehearsal_dataset.batch(indices)
        tensor_indices=torch.as_tensor(indices,device=model.device)
        targets=[p.index_select(0,tensor_indices) for p in teacher_probabilities]
        anchor=categorical_retention_loss(model.policy.get_distribution(original.to(model.device)),targets)
        loss=bc+coefficient*anchor
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite retention loss before optimizer update')
        model.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),model.max_grad_norm,error_if_nonfinite=True)
        model.policy.optimizer.step()
        model.rehearsal_updates+=1
        rows.append([float(bc.detach()),float(anchor.detach()),float(loss.detach())])
    values=np.mean(rows,axis=0)
    return dict(zip(('bc_loss','retention_kl','loss'),map(float,values)))
