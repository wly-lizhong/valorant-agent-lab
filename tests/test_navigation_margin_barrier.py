from types import SimpleNamespace

import pytest
import torch

from valorant_lab.navigation.retention import retained_margin_barrier


def inputs():
    actions = torch.zeros((3, 4, 8), dtype=torch.long)
    teacher = [torch.tensor([2., 0., -1.]).expand(3, 4, 3).clone().requires_grad_()
               for _ in range(4)]
    student = [x.detach().clone().requires_grad_() for x in teacher]
    expert = torch.ones((3, 4), dtype=torch.bool)
    valid = expert.clone()
    expert[:, 0] = False
    valid[:, 3] = False
    return [SimpleNamespace(logits=student), SimpleNamespace(logits=teacher), actions,
            expert, valid, torch.ones((3, 4)), torch.tensor([True, True, False])]


def test_exact_initialization_is_zero_and_reference_is_detached():
    x = inputs()
    loss = retained_margin_barrier(*x)
    assert loss.item() == 0
    loss.backward()
    assert all(v.grad is None for v in x[1].logits)
    assert all(torch.count_nonzero(v.grad) == 0 for v in x[0].logits)


def test_only_old_valid_expert_correct_reference_constrains():
    x = inputs()
    for v in x[0].logits:
        with torch.no_grad():
            v[..., 0] = -2
    # One old frame is a known wrong reference, not an expert constraint.
    for v in x[1].logits:
        with torch.no_grad():
            v[0, 1, 0] = -2
    loss = retained_margin_barrier(*x)
    assert loss.item() == 3
    loss.backward()
    for v in x[0].logits:
        assert torch.count_nonzero(v.grad[2]) == 0
        assert torch.count_nonzero(v.grad[:, 0]) == 0
        assert torch.count_nonzero(v.grad[:, 3]) == 0
        assert torch.count_nonzero(v.grad[0, 1]) == 0
        assert torch.count_nonzero(v.grad[1, 1:3]) > 0
    assert all(v.grad is None for v in x[1].logits)


def test_rare_error_is_not_diluted_and_margin_is_capped():
    x = inputs()
    with torch.no_grad():
        x[0].logits[0][0, 1, 0] = -.5
    loss = retained_margin_barrier(*x)
    assert loss.item() == .375
    # Many correct copies neither amplify nor hide the same rare mistake.
    y = list(x)
    for j in (0, 1):
        y[j] = SimpleNamespace(logits=[v.repeat(10, 1, 1) for v in x[j].logits])
    for j in (2, 3, 4, 5):
        y[j] = x[j].repeat(10, *([1] * (x[j].ndim - 1)))
    y[6] = x[6].repeat(10)
    torch.testing.assert_close(retained_margin_barrier(*y), loss)


def test_empty_old_supervision_zero_and_bad_shape_rejected():
    x = inputs()
    x[3].fill_(False)
    loss = retained_margin_barrier(*x)
    assert torch.isfinite(loss) and loss.item() == 0
    x[6] = torch.tensor([True])
    with pytest.raises(ValueError):
        retained_margin_barrier(*x)
