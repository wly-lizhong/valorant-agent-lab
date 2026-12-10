"""Training-only, bounded acceptance of an optimizer proposal.

No reference policy is consulted at inference. Rejected proposals restore both
parameters and Adam history; accepted scaled proposals retain one gradient step
of history and explicitly record the smaller parameter-space displacement.
"""
import copy
import torch

VERSION = 'navigation-proposal-retention-v1'
SCALES = tuple(2. ** -i for i in range(9))
PROJECTION = dict(version='active-reference-halfspaces-v1', max_constraints=16,
                  projection_passes=8, margin_fraction=.5)


def guarded_step(optimizer, parameters, violations, *, expired=lambda: False, transform=None):
    parameters = list(parameters)
    if not parameters or any(not p.requires_grad for p in parameters):
        raise ValueError('Explicit trainable parameters required')
    registered = [p for group in optimizer.param_groups for p in group['params']]
    if len({id(p) for p in parameters}) != len(parameters) or {id(p) for p in parameters} != {id(p) for p in registered}:
        raise ValueError('Guard must own every optimizer parameter exactly once')
    if violations() != 0:
        raise ValueError('Proposal starts outside the retained-action constraint')
    old = [p.detach().clone() for p in parameters]
    old_optimizer = copy.deepcopy(optimizer.state_dict())
    checks = []
    accepted = False
    reason = 'all_scales_rejected'
    transformed = None
    try:
        if expired():
            reason = 'deadline'
        else:
            optimizer.step()
            proposed = [p.detach().clone() for p in parameters]
            if transform is not None:
                proposed, transformed = transform(parameters, old, proposed)
                if len(proposed) != len(old) or any(a.shape != b.shape or a.device != b.device for a, b in zip(proposed, old)):
                    raise ValueError('Transformed proposal changed parameter structure')
            if any(not torch.isfinite(p).all() for p in proposed):
                raise FloatingPointError('Nonfinite optimizer proposal')
            for scale in SCALES:
                if expired():
                    reason = 'deadline'
                    break
                with torch.no_grad():
                    for p, before, after in zip(parameters, old, proposed):
                        p.copy_(after if scale == 1. else torch.lerp(before, after, scale))
                count = violations()
                if not isinstance(count, int) or count < 0:
                    raise ValueError('Violation count must be a nonnegative integer')
                checks.append(dict(scale=scale, violations=count))
                if count == 0:
                    accepted = any(not torch.equal(p, before) for p, before in zip(parameters, old))
                    reason = 'accepted' if accepted else 'zero_displacement'
                    break
        return dict(accepted=accepted, scale=checks[-1]['scale'] if accepted else 0.,
                    checks=checks, reason=reason, projection=transformed)
    finally:
        if not accepted:
            with torch.no_grad():
                for p, before in zip(parameters, old):
                    p.copy_(before)
            optimizer.load_state_dict(old_optimizer)


def validate_guard_receipt(guard, updates):
    if (guard.get('version') != VERSION or guard.get('scales') != list(SCALES)
            or guard.get('initial_violations') != 0 or guard.get('final_violations') != 0
            or guard.get('accepted') != updates
            or not 1 <= guard.get('proposals', 0) <= 128
            or guard.get('proposals') != guard.get('accepted', -1) + guard.get('rejected', -1)
            or not 0 <= guard.get('scaled', -1) <= updates
            or guard.get('consecutive_rejection_limit') != 8
            or guard.get('total_rejection_limit') != 32
            or guard.get('reference_role') != 'non-expert-retention-constraint'):
        raise ValueError('Unverified bounded optimizer proposal receipt')
    if guard.get('projection') is not None and guard['projection'] != PROJECTION:
        raise ValueError('Unverified reference projection recipe')


def project_halfspaces(displacement, normals, lower_bounds, passes=8):
    """Bounded cyclic projection; final nonlinear action checking stays mandatory."""
    if normals.ndim != 2 or normals.shape[1:] != displacement.shape or lower_bounds.shape != normals.shape[:1]:
        raise ValueError('Aligned finite-dimensional constraints required')
    if not 1 <= passes <= 8 or not 1 <= len(normals) <= 16:
        raise ValueError('Bounded active-constraint projection required')
    norm2 = normals.square().sum(-1)
    if not torch.isfinite(normals).all() or not torch.isfinite(lower_bounds).all() or (norm2 <= 1e-20).any():
        raise ValueError('Degenerate or nonfinite active constraint')
    result = displacement.detach().clone()
    for _ in range(passes):
        for normal, lower, scale in zip(normals, lower_bounds, norm2):
            result.add_(normal * ((lower - normal.dot(result)).clamp_min(0) / scale))
    return result


def project_reference_proposal(reference, parameters, old, proposed):
    """Use only the admitted TRAIN reference states, never game/scorer state."""
    from .reference_retention import decode
    model = reference.bound_model
    if model is None:
        raise ValueError('Validated frozen reference binding required')
    device = parameters[0].device
    fusion = torch.as_tensor(reference.data['fusion'], device=device)
    target = torch.as_tensor(reference.data['condition'], device=device).long()
    # Called while the raw optimizer proposal is installed. Select the largest
    # broken conditional margins, then differentiate them at the old parameters.
    margins, competitors = [], []
    with torch.no_grad():
        logits, _ = decode(model, fusion, target)
        for j, value in enumerate(logits):
            chosen = target[:, j]
            alt = value.clone().scatter_(1, chosen[:, None], -torch.inf)
            competitor = alt.argmax(-1)
            competitors.append(competitor)
            margins.append(value.gather(1, chosen[:, None])[:, 0] - alt.max(-1).values)
        matrix = torch.stack(margins, -1)
        broken = (matrix <= 0).nonzero()
        order = matrix[broken[:, 0], broken[:, 1]].argsort()[:PROJECTION['max_constraints']]
        selected = broken[order].tolist()
        for p, before in zip(parameters, old):
            p.copy_(before)
    delta = torch.cat([(after - before).reshape(-1) for before, after in zip(old, proposed)])
    if not selected:
        return proposed, dict(active=0, selected=0, direction_ratio=1.)
    normals, bounds = [], []
    for i, j in selected:
        value = decode(model, fusion[i:i + 1], target[i:i + 1])[0][j][0]
        margin = value[target[i, j]] - value[competitors[j][i]]
        grad = torch.autograd.grad(margin, parameters, allow_unused=True)
        normals.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(parameters, grad)]).detach())
        bounds.append(-PROJECTION['margin_fraction'] * margin.detach().clamp_min(0))
    normals, bounds = torch.stack(normals), torch.stack(bounds)
    projected = project_halfspaces(delta, normals, bounds, PROJECTION['projection_passes'])
    transformed = [];offset = 0
    for before in old:
        transformed.append(before + projected[offset:offset + before.numel()].reshape_as(before))
        offset += before.numel()
    return transformed, dict(active=len(broken), selected=len(selected),
        direction_ratio=float(projected.norm() / delta.norm().clamp_min(1e-20)),
        linear_violations=int((normals @ projected < bounds - 1e-7).sum()))
