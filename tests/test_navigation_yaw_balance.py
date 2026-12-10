from types import SimpleNamespace
import numpy as np
import torch
from valorant_lab.navigation.policy import masked_bc_loss
from valorant_lab.navigation.training import yaw_class_balance


def test_yaw_weighting_changes_minor_turn_gradient_and_masks_prefix():
    y=torch.tensor([[[1,0,0,4],[1,0,0,4],[1,0,0,2],[1,0,0,2]]])
    logits=[torch.zeros((1,4,n),requires_grad=True) for n in (3,3,3,9)]
    out=SimpleNamespace(logits=logits)
    expert=torch.tensor([[True,True,True,False]]);valid=torch.ones_like(expert)
    weights=torch.ones(9);weights[2]=3
    weighted=masked_bc_loss(out,y,expert,valid,yaw_weights=weights);weighted.backward()
    assert logits[3].grad[0,3].abs().sum()==0
    assert torch.allclose(logits[3].grad[0,2,2].abs(),3*logits[3].grad[0,0,4].abs())
    for x in logits:x.grad=None
    plain=masked_bc_loss(out,y,expert,valid)
    one=masked_bc_loss(out,y,expert,valid,yaw_weights=torch.ones(9))
    assert torch.allclose(plain,one)


def test_balance_uses_only_valid_expert_counts():
    class Data:
        episodes=[{}]
        def episode(self,i):
            actions=np.zeros((7,8),int);actions[:,3]=[4,4,4,4,2,8,8]
            return dict(actions=actions,expert=np.array([1,1,1,1,1,0,1],bool),valid=np.array([1,1,1,1,1,1,0],bool))
    counts,weights=yaw_class_balance(Data())
    assert counts.sum()==5 and counts[2]==1 and counts[8]==0
    assert np.isclose(weights[2]/weights[4],2)
    assert weights.min()>0 and weights.max()<=4
