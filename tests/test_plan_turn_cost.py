"""Selective turn cost must not turn replay context or other actions into labels."""
import copy
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from valorant_lab.sequence.plan_training import PlanTrainConfig, training_loss, sequence_chunk
from valorant_lab.sequence.plan_model import PlanPolicy, plan_loss
from valorant_lab.sequence.source_plan import derive_plan
from test_plan_learning_torch import FakeSource


def target(*, role='human', yaw=.3, pitch=.02):
    return derive_plan(dict(index=0, role=role, episode='e', control_generation=1,
        ticks=[dict(keys=[False]*6+[j==0], requested_yaw=yaw, requested_pitch=pitch) for j in range(3)]))


def prediction():
    p=torch.cat((torch.full((1,13),.5),torch.full((1,23),1/23),
                 torch.full((1,15),1/15),torch.zeros(1,1)),1).requires_grad_()
    residual=torch.zeros(1,38,requires_grad=True)
    offset=torch.zeros(1,4,7,requires_grad=True)
    return dict(original=p,residual=residual,key_offsets=offset),(p,residual,offset)


def test_turn_cost_changes_only_valid_large_yaw_gradient():
    pred,parameters=prediction();label=target();saved=copy.deepcopy(label)
    base=training_loss(pred,label,fire_positive_weight=6.)
    assert torch.equal(base,training_loss(pred,label,fire_positive_weight=6.,turn_positive_weight=1.))
    before=torch.autograd.grad(base,parameters,retain_graph=True)
    after=torch.autograd.grad(training_loss(pred,label,fire_positive_weight=6.,turn_positive_weight=4.),parameters)
    assert torch.allclose(after[0][:,13:36],4*before[0][:,13:36])
    assert torch.equal(after[0][:,:13],before[0][:,:13])
    assert torch.equal(after[0][:,36:],before[0][:,36:])
    assert torch.allclose(after[1][:,:23],4*before[1][:,:23])
    assert torch.equal(after[1][:,23:],before[1][:,23:])
    assert torch.equal(after[2],before[2]) and not after[2][:,3].any()
    assert label==saved


def test_turn_cost_respects_context_masks_small_adjustments_and_both_axes():
    pred,parameters=prediction()
    loss=training_loss(pred,target(role='replay_context'),turn_positive_weight=4.)
    assert all(not g.any() for g in torch.autograd.grad(loss,parameters,retain_graph=True))
    small=target(yaw=.05,pitch=-.02)
    assert torch.equal(training_loss(pred,small,turn_positive_weight=4.),plan_loss(pred,small))
    label=target(yaw=0.,pitch=-.3)
    a=torch.autograd.grad(plan_loss(pred,label),parameters,retain_graph=True)
    z=torch.autograd.grad(training_loss(pred,label,turn_positive_weight=4.),parameters)
    assert torch.equal(z[0][:,:36],a[0][:,:36])
    assert torch.allclose(z[0][:,36:51],4*a[0][:,36:51])
    assert torch.equal(z[2],a[2])


def test_sequence_turn_cost_keeps_real_context_state_and_expert_count():
    torch.manual_seed(3);model=PlanPolicy(FakeSource()).eval()
    item=dict(frames=np.stack([np.full((8,8,3),v,np.uint8) for v in (5,13)]),
        labels=[None,target()],roles=['replay_context','human_correction'],reset=True)
    a,state,n=sequence_chunk(model,item,turn_positive_weight=1.)
    z,other,m=sequence_chunk(model,item,turn_positive_weight=4.)
    assert m==n==1 and z>a
    assert all(torch.equal(x,y) for x,y in zip(state,other))


def test_turn_cost_configuration_has_bounded_opt_in_and_old_defaults():
    PlanTrainConfig(turn_positive_weight=4.).validate()
    assert PlanTrainConfig().turn_positive_weight==1.
    for value in (0.,8.01,float('nan'),float('inf'),True):
        with pytest.raises(ValueError):PlanTrainConfig(turn_positive_weight=value).validate()
