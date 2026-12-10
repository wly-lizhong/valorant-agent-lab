"""Exact joint probabilities for inspecting autoregressive heads, not a controller.

No memory, image, label, or game state is read here. All legal category tuples
are scored under the existing head conditionals. Higher joint probability is
not evidence that an action is correct or improves gameplay.
"""
import torch


def enumerate_joint(heads, embeddings, fused, geometry=None):
    if fused.ndim != 2 or len(heads) != len(embeddings):
        raise ValueError('Flat fused features and one embedding per head required')
    sizes = tuple(head.out_features for head in heads)
    choices = torch.cartesian_prod(*[torch.arange(n, device=fused.device) for n in sizes])
    if len(sizes) == 1:
        choices = choices[:, None]
    batch, count = len(fused), len(choices)
    z = fused[:, None].expand(batch, count, fused.shape[-1])
    log_probability = fused.new_zeros(batch, count)
    conditions = []
    conditionals = []
    for j, head in enumerate(heads):
        logits = head(torch.cat([z, *conditions], -1))
        if geometry is not None:
            logits = logits + geometry[j][:, None]
        logp = logits.log_softmax(-1)
        selected = choices[:, j][None, :, None].expand(batch, count, 1)
        log_probability = log_probability + logp.gather(-1, selected).squeeze(-1)
        conditions.append(embeddings[j](choices[:, j])[None].expand(batch, count, -1))
        conditionals.append(logits)
    return choices, log_probability, conditionals
