import pytest
import torch
from valorant_lab.navigation.state_action_residual import StateActionResidual
from valorant_lab.navigation.nonbackward_probe import NonBackwardResidual


def test_only_backward_mode_and_yaw_contribution_are_removed():
    original=StateActionResidual()
    with torch.no_grad():
        for head in original.heads:head[-1].bias.fill_(2.)
    probe=NonBackwardResidual(original)
    choices=torch.tensor([0,1,2])
    for index in range(4):
        x=torch.zeros(3,256+8*index)
        baseline=original(index,x)
        y=probe(index,x,forward_choice=choices)
        torch.testing.assert_close(y[:2],baseline[:2],rtol=0,atol=0)
        torch.testing.assert_close(y[2],torch.zeros_like(y[2]) if index in (2,3) else baseline[2],rtol=0,atol=0)
    assert list(probe.parameters())==list(original.parameters())


def test_missing_current_choice_is_rejected():
    with pytest.raises(ValueError):
        NonBackwardResidual(StateActionResidual())(3,torch.zeros(1,280))
