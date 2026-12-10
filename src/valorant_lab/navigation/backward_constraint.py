"""Explicit training-only row constraint; runtime retains ordinary logits."""
import torch

VERSION='isolated-backward-row-v1'


def enable_constraint(model,transfer):
    if model.schema!='navigation-direct-goal-v10':
        raise ValueError('Constraint requires freshly audited unseen-class initialization')
    model.architecture['navigation_backward_constraint']=VERSION
    model.schema='navigation-direct-goal-v11'
    from .travel import configure_trainable,frozen_digest
    configure_trainable(model)
    return model,{**transfer,'schema':model.schema,'backward_constraint':VERSION,
        'frozen_sha256':frozen_digest(model),
        'trainable':[n for n,p in model.named_parameters() if p.requires_grad],
        'trainable_rows':['heads.0.weight[2]','heads.0.bias[2]']}


class BackwardRowConstraint:
    """Mask gradients and undo AdamW decay on retained rows after each step.

    The surrounding learner checks a digest including every non-backward
    tensor and row before/after training and in the checkpoint loader.
    """
    def __init__(self,model):
        if model.architecture.get('navigation_backward_constraint')!=VERSION:
            raise ValueError('Explicit isolated-backward model required')
        self.parameters=(model.heads[0].weight,model.heads[0].bias)
        self.fixed=tuple(p[:2].detach().clone() for p in self.parameters)
        trainable={n for n,p in model.named_parameters() if p.requires_grad}
        if trainable!={'heads.0.weight','heads.0.bias'}:
            raise ValueError('Unrelated trainable parameters in row-constrained recipe')

    def mask_gradients(self):
        for parameter in self.parameters:
            if parameter.grad is None:raise ValueError('Backward row received no gradient')
            parameter.grad[:2].zero_()

    @torch.no_grad()
    def restore_fixed_rows(self):
        for parameter,value in zip(self.parameters,self.fixed):parameter[:2].copy_(value)
