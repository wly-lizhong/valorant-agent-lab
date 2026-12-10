"""One fixed parameter-selection diagnostic; no runtime model selection."""
import copy
import torch
from .backward_constraint import VERSION as ROW_VERSION


def combine_locomotion_and_downstream(locomotion, downstream):
    expected=copy.deepcopy(downstream.architecture)
    expected['navigation_backward_constraint']=ROW_VERSION
    if (locomotion.schema!='navigation-direct-goal-v11' or
            downstream.schema!='navigation-direct-goal-v10' or
            locomotion.architecture!=expected or
            locomotion.input_channels!=downstream.input_channels):
        raise ValueError('Matching isolated-row v11 and downstream v10 sources required')
    left,right=locomotion.state_dict(),downstream.state_dict()
    if set(left)!=set(right):raise ValueError('Different parameter inventory')
    for name,value in left.items():
        other=right[name]
        if value.shape!=other.shape or value.dtype!=other.dtype:
            raise ValueError('Parameter shape/dtype mismatch')
        if not torch.isfinite(value).all() or not torch.isfinite(other).all():
            raise ValueError('Nonfinite source')
        if not name.startswith('heads.') and not torch.equal(value,other):
            raise ValueError('Shared representation or conditions differ')
    model=copy.deepcopy(downstream)
    model.heads[0].load_state_dict(locomotion.heads[0].state_dict(),strict=True)
    model.requires_grad_(False).eval()
    for name,value in model.state_dict().items():
        source=left if name.startswith('heads.0.') else right
        if not torch.equal(value,source[name]):raise ValueError('Wrong selected tensor')
        if value.numel() and value.data_ptr() in (left[name].data_ptr(),right[name].data_ptr()):
            raise ValueError('Selection aliases read-only source')
    return model,dict(version='fixed-locomotion-downstream-selection-v1',optimizer_updates=0,
        locomotion_tensors=['heads.0.weight','heads.0.bias'],downstream_tensors='all other tensors',
        runtime_model_selection=False,runtime_action_override=False,not_a_promotion=True)
