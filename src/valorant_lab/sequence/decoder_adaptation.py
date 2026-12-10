"""Optional frozen-memory BC building blocks; no inference/decode changes.

Cached contexts must come from the complete chronological observation prefix
under the exact frozen parent. Only actual valid expert actions may be targets.
The caller owns data identity, finite budgets, checkpointing and game evaluation.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from .contract import ACTION_SIZES, NOOP

NAVIGATION_HEADS = (0, 1, 3, 4)


def transition_window_mask(actions, expert, valid, *, radius=2):
    """Select real expert windows around starts, stops and direction changes.

    This is a loss-selection mask, not a cropped sequence or a replacement
    action. The original full prefix is still required for frozen memory.
    """
    a = np.asarray(actions)
    e, v = np.asarray(expert), np.asarray(valid)
    if (a.ndim != 2 or a.shape[1] != 8 or not len(a) or a.dtype.kind not in 'iu'
            or e.shape != (len(a),) or v.shape != e.shape
            or e.dtype.kind != 'b' or v.dtype.kind != 'b'
            or np.any(a < 0) or np.any(a >= np.asarray(ACTION_SIZES))
            or type(radius) is not int or not 0 <= radius <= 4):
        raise ValueError('Aligned actual actions, boolean masks and bounded radius required')
    previous = np.concatenate((np.array([NOOP]), a[:-1]))
    changed = np.any(a[:, NAVIGATION_HEADS] != previous[:, NAVIGATION_HEADS], axis=1) & e & v
    selected = np.zeros(len(a), dtype=bool)
    for index in np.flatnonzero(changed):
        selected[max(0, index-radius):min(len(a), index+radius+1)] = True
    return selected & e & v


def freeze_navigation_heads(model):
    """Only four existing final linear heads may change; no new model branch."""
    model.eval()
    model.requires_grad_(False)
    for index in NAVIGATION_HEADS:
        model.decoder.heads[index].requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def frozen_decoder_context(decoder, memory, previous):
    """The exact existing context transform, retaining the real executed prior."""
    if decoder.training:
        raise ValueError('Cache generation requires deterministic evaluation mode')
    if (previous.shape != (len(memory), 8) or previous.dtype != torch.long
            or not torch.isfinite(memory).all() or torch.any(previous < 0)
            or torch.any(previous >= torch.tensor(ACTION_SIZES, device=previous.device))):
        raise ValueError('Invalid frozen memory or executed action history')
    flat = memory.permute(0, 2, 3, 1).reshape(len(memory), -1)
    prior = torch.cat([embedding(previous[:, i]) for i, embedding in enumerate(decoder.previous)], -1)
    goal = decoder.goal(torch.zeros(len(memory), dtype=torch.long, device=memory.device))
    return decoder.context(torch.cat((flat, prior, goal), -1)).detach()


def decode_context(decoder, context, *, labels=None):
    """Same autoregressive factorization, with frozen 128-dimensional context.

    Labels are allowed only as expert supervision or a fixed teacher context;
    deployed prediction continues to use the unmodified policy forward method.
    """
    if context.ndim != 2 or context.shape[1] != 128:
        raise ValueError('Expected frozen decoder contexts [N,128]')
    if labels is not None and (labels.shape != (len(context),8) or labels.dtype != torch.long
            or torch.any(labels < 0) or torch.any(labels >= torch.tensor(ACTION_SIZES,device=labels.device))):
        raise ValueError('Invalid expert or fixed-teacher action prefix')
    values, chosen, condition = [], [], []
    for index, head in enumerate(decoder.heads):
        logits = head(torch.cat([context, *condition], -1))
        action = logits.argmax(-1) if labels is None else labels[:, index]
        values.append(logits); chosen.append(action)
        if decoder.related: condition.append(decoder.current[index](action))
    return values, torch.stack(chosen, -1)


def anchored_navigation_loss(decoder, expert_context, actions, expert, valid,
                             anchor_context, teacher_actions, teacher_logits, *, anchor_weight=1.):
    """BC plus KL to the read-only parent's conditional distributions.

    Caller mixes old rehearsal and selected correction frames. The teacher's
    actions are only conditions for KL, never expert labels. Prefix/masked
    frames do not contribute BC. No logits or frames from validation enter.
    """
    if (not isinstance(anchor_weight, (int,float)) or isinstance(anchor_weight,bool)
            or not math.isfinite(anchor_weight) or not 0 <= anchor_weight <= 4):
        raise ValueError('Bounded finite anchor coefficient required')
    if expert.shape != (len(expert_context),) or valid.shape != expert.shape:
        raise ValueError('Aligned supervision masks required')
    if expert.dtype != torch.bool or valid.dtype != torch.bool:
        raise ValueError('Explicit boolean supervision masks required')
    mask = expert & valid
    if not mask.any() or not len(anchor_context):
        raise ValueError('Both valid expert supervision and old-behavior anchors required')
    supervised, _ = decode_context(decoder, expert_context, labels=actions)
    anchored, _ = decode_context(decoder, anchor_context, labels=teacher_actions)
    if len(teacher_logits) != len(ACTION_SIZES):
        raise ValueError('Exact eight-head parent probabilities required')
    ce, kl = [], []
    for h in NAVIGATION_HEADS:
        teacher = teacher_logits[h].detach()
        if teacher.shape != anchored[h].shape or not torch.isfinite(teacher).all():
            raise ValueError('Invalid frozen parent probabilities')
        ce.append(F.cross_entropy(supervised[h][mask], actions[mask,h]))
        kl.append(F.kl_div(F.log_softmax(anchored[h],-1),F.softmax(teacher,-1),reduction='batchmean'))
    bc, retention = torch.stack(ce).mean(), torch.stack(kl).mean()
    return bc + anchor_weight * retention, {'bc':bc.detach(),'anchor_kl':retention.detach()}
