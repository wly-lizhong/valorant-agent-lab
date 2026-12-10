"""Train-only parameter-factor diagnostics; never exports a playable checkpoint."""
import copy

import torch


def diagnostic_factors(parent, adapted):
    """A fixed 2x2 decomposition of existing fusion and head tensor changes.

    Each model retains its own actual visual-prefix recurrence. This function
    does not mix recurrent states, interpolate actions, train or select a model.
    The composed copies are deliberately not serialized as accepted policies.
    """
    before, after = parent.state_dict(), adapted.state_dict()
    if set(before) != set(after):
        raise ValueError('Factor audit requires the exact same tensor inventory')
    selected = ('fusion.', 'heads.')
    if not all(any(n.startswith(p) for n in before) for p in selected):
        raise ValueError('Expected separate fusion and action-head factors')
    for name, value in before.items():
        other = after[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError('Incompatible factor shape or dtype')
        if not torch.isfinite(value).all() or not torch.isfinite(other).all():
            raise ValueError('Nonfinite factor source')
        if not name.startswith(selected) and not torch.equal(value, other):
            raise ValueError('Uncontrolled tensor change outside the two factors')
    result = {'parent': parent, 'adapted': adapted}
    for label, prefix in (('fusion_only', 'fusion.'), ('heads_only', 'heads.')):
        model = copy.deepcopy(parent).requires_grad_(False).eval()
        model.load_state_dict({n: after[n] if n.startswith(prefix) else v
                               for n, v in before.items()}, strict=True)
        for name, value in model.state_dict().items():
            expected = after[name] if name.startswith(prefix) else before[name]
            if not torch.equal(value, expected):
                raise ValueError('Factor composition changed unselected tensors')
            if value.numel() and value.data_ptr() in (before[name].data_ptr(), after[name].data_ptr()):
                raise ValueError('Diagnostic copy aliases a retained source')
        result[label] = model
    return result
