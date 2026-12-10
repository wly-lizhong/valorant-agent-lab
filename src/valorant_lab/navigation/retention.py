"""Training-only paired retention objective; no runtime controller changes."""
import torch
from torch.nn import functional as F

MARGIN_BARRIER_VERSION = 'reference-correct-worst-margin-v1'


def retained_margin_barrier(output, reference, actions, expert, valid, weights, old_rows):
    """Protect the weakest *correct expert* mapping in each fixed batch/head.

    Mean KL can hide a rare start/stop error among many already-correct frames.
    This bounded target preserves the reference's positive label margin, capped
    at one logit. It is zero at exact initialization. Wrong reference answers,
    automatic prefixes, padding, and new correction rows supply no constraints.
    This is a soft training penalty, never a runtime action override or proof of
    retention outside the sampled observations.
    """
    if reference is None or len(output.logits) != 4 or len(reference.logits) != 4:
        raise ValueError('Four paired expert-conditioned heads required')
    if (expert.shape != actions.shape[:2] or valid.shape != expert.shape or
            weights.shape != expert.shape or old_rows.shape != actions.shape[:1] or
            old_rows.dtype != torch.bool):
        raise ValueError('Aligned explicit old expert masks required')
    eligible = expert.bool() & valid.bool() & (weights > 0) & old_rows[:, None]
    losses = []
    for i, (student, teacher) in enumerate(zip(output.logits, reference.logits)):
        if student.shape != teacher.shape or student.shape[:2] != expert.shape:
            raise ValueError('Margin head shape mismatch')
        labels = actions[..., i, None]
        excluded = F.one_hot(labels[..., 0], student.shape[-1]).bool()
        def margin(logits):
            return (logits.gather(-1, labels)[..., 0] -
                    logits.masked_fill(excluded, -torch.inf).amax(-1))
        reference_margin = margin(teacher.detach())
        target = reference_margin.clamp(max=1.)
        active = eligible & (reference_margin > 0)
        violation = F.relu(target - margin(student))
        losses.append(torch.where(active, violation, torch.zeros_like(violation)).amax())
    return sum(losses) / 4


def retained_correction_loss(output,reference,actions,expert,valid,weights,yaw_weights,
                             old_rows,normalizers,anchor=0.,*,anchor_mask='all'):
    """Equal old/correction contribution with fixed frame-mass denominators.

    Denominators are frozen over whole approved trajectories, per expected
    number of windows in each batch. A three-frame tail is never normalized
    into the same weight as a forty-frame teaching window. Conditional KL uses
    old expert rows only, at their actual observations/history; the parent is
    not a source of new expert action labels.
    """
    if anchor not in (0.,1.):raise ValueError('Registered anchor is zero or one')
    if anchor_mask not in ('all','reference-correct-expert-heads-v1'):
        raise ValueError('Unknown retention anchor mask')
    if len(output.logits)!=4 or len(normalizers)!=2:raise ValueError('Navigation heads and two strata required')
    if old_rows.shape!=(actions.shape[0],) or old_rows.dtype!=torch.bool:raise ValueError('Explicit old/correction rows required')
    if weights.shape!=expert.shape or valid.shape!=expert.shape:raise ValueError('Aligned expert weights required')
    if not torch.isfinite(weights).all() or (weights<0).any():raise ValueError('Nonnegative finite weights required')
    mask=expert.bool()&valid.bool()
    if not mask.any():raise ValueError('No expert labels')
    if yaw_weights.shape!=(9,) or not torch.isfinite(yaw_weights).all() or (yaw_weights<=0).any():raise ValueError('Valid yaw weights required')
    mass=weights*mask;ymass=mass*yaw_weights[actions[:,:,3]]
    ce=[F.cross_entropy(v.flatten(0,1),actions[:,:,i].flatten(),reduction='none').reshape(mask.shape)
        for i,v in enumerate(output.logits)]
    groups=(old_rows[:,None],~old_rows[:,None]);losses=[]
    for group,(den,yd) in zip(groups,normalizers):
        if not 0<float(den)<float('inf') or not 0<float(yd)<float('inf'):raise ValueError('Fixed positive denominator required')
        losses.append((sum((v*mass*group).sum()/den for v in ce[:3])+(ce[3]*ymass*group).sum()/yd)/4)
    supervised=.5*(losses[0]+losses[1]);kl=supervised*0.
    if anchor:
        if reference is None or len(reference.logits)!=4:raise ValueError('Frozen parent output required')
        divergences=[]
        for i,(student,teacher) in enumerate(zip(output.logits,reference.logits)):
            if student.shape!=teacher.shape:raise ValueError('Reference head shape mismatch')
            # Same current expert-head conditions, T=1. No sampled or future
            # action enters the actor; this is an offline old-skill penalty.
            logp=F.log_softmax(teacher.detach(),-1)
            divergence=(logp.exp()*(logp-F.log_softmax(student,-1))).sum(-1)
            m=ymass if i==3 else mass;den=normalizers[0][1 if i==3 else 0]
            if anchor_mask=='reference-correct-expert-heads-v1':
                # Keep correct conditional mappings; do not distil the old
                # model's known wrong answer against an admitted expert label.
                # CE above still supervises every valid expert head. Keep the
                # original fixed denominator: masking must not upweight tails.
                m=m*(teacher.detach().argmax(-1)==actions[:,:,i])
            divergences.append((divergence*m*old_rows[:,None]).sum()/den)
        kl=sum(divergences)/4
    return supervised+anchor*kl,dict(supervised=supervised,old=losses[0],correction=losses[1],kl=kl)
