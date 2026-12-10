import copy
import pytest
import torch
from valorant_lab.navigation.proposal_guard import guarded_step, SCALES, VERSION, validate_guard_receipt


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def test_scaled_adam_update_keeps_one_moment_step_and_records_actual_displacement():
    p = torch.nn.Parameter(torch.tensor([0.]))
    opt = torch.optim.AdamW([p], lr=1., weight_decay=0.)
    p.grad = torch.tensor([-1.])
    result = guarded_step(opt, [p], lambda: int(p.detach().item() > .30))
    assert result['accepted'] and result['scale'] == .25
    assert p.item() == pytest.approx(.25)
    assert opt.state[p]['step'].item() == 1
    assert [r['violations'] for r in result['checks']] == [1, 1, 0]


@pytest.mark.parametrize('initialized', [False, True])
def test_all_rejections_restore_parameters_and_full_optimizer_history(initialized):
    p = torch.nn.Parameter(torch.tensor([0.]))
    opt = torch.optim.AdamW([p], lr=1.)
    if initialized:
        p.grad = torch.tensor([-1.]); opt.step()
    before = p.detach().clone(); state = copy.deepcopy(opt.state_dict())
    p.grad = torch.tensor([-1.])
    result = guarded_step(opt, [p], lambda: int(not torch.equal(p, before)))
    assert not result['accepted'] and len(result['checks']) == len(SCALES)
    assert torch.equal(p, before) and equal_tree(opt.state_dict(), state)


def test_fault_after_proposal_is_rolled_back():
    p = torch.nn.Parameter(torch.tensor([0.]))
    opt = torch.optim.AdamW([p], lr=1.)
    p.grad = torch.tensor([-1.])
    def check():
        if p.item() != 0.:
            raise RuntimeError('first real fault')
        return 0
    with pytest.raises(RuntimeError, match='first real fault'):
        guarded_step(opt, [p], check)
    assert p.item() == 0. and not opt.state


def test_deadline_does_not_mutate_or_count_as_an_update():
    p = torch.nn.Parameter(torch.tensor([0.]))
    opt = torch.optim.AdamW([p], lr=1.)
    p.grad = torch.tensor([-1.])
    result = guarded_step(opt, [p], lambda: 0, expired=lambda: True)
    assert result['reason'] == 'deadline' and not result['accepted']
    assert p.item() == 0. and not opt.state


def test_wrong_parameter_scope_and_infeasible_initial_state_are_rejected():
    p, q = [torch.nn.Parameter(torch.tensor([0.])) for _ in range(2)]
    opt = torch.optim.AdamW([p, q], lr=1.)
    with pytest.raises(ValueError, match='every optimizer'):
        guarded_step(opt, [p], lambda: 0)
    with pytest.raises(ValueError, match='outside'):
        guarded_step(opt, [p, q], lambda: 1)


def test_receipt_counts_rejections_separately_from_updates():
    d = dict(version=VERSION, scales=list(SCALES), initial_violations=0, final_violations=0,
             proposals=10, accepted=7, rejected=3, scaled=5, consecutive_rejection_limit=8,
             total_rejection_limit=32, reference_role='non-expert-retention-constraint')
    validate_guard_receipt(d, 7)
    with pytest.raises(ValueError): validate_guard_receipt(d, 10)
    with pytest.raises(ValueError): validate_guard_receipt({**d, 'final_violations': 1}, 7)


def test_projection_preserves_unconstrained_direction_and_checks_real_result():
    from valorant_lab.navigation.proposal_guard import project_halfspaces
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([p], lr=1., weight_decay=0.)
    p.grad = -torch.ones(2)
    def transform(params, before, after):
        delta = project_halfspaces(after[0] - before[0], torch.tensor([[-1., 0.]]), torch.tensor([-.05]))
        return [before[0] + delta], {'tested': True}
    result = guarded_step(opt, [p], lambda: int(p[0].detach().item() > .1), transform=transform)
    assert result['accepted'] and result['scale'] == 1.
    assert p[0].item() == pytest.approx(.05) and p[1].item() == pytest.approx(1.)


def test_projection_does_not_bypass_nonlinear_guard():
    p = torch.nn.Parameter(torch.zeros(1));opt = torch.optim.AdamW([p], lr=1.)
    p.grad = -torch.ones(1)
    result = guarded_step(opt, [p], lambda: int(p.item() != 0.), transform=lambda params, old, proposed: (proposed, {}))
    assert not result['accepted'] and p.item() == 0. and not opt.state


def test_degenerate_or_unbounded_constraints_fail_closed():
    from valorant_lab.navigation.proposal_guard import project_halfspaces
    with pytest.raises(ValueError, match='Degenerate'):
        project_halfspaces(torch.zeros(2), torch.zeros(1, 2), torch.zeros(1))
    with pytest.raises(ValueError, match='Bounded'):
        project_halfspaces(torch.zeros(2), torch.ones(17, 2), torch.zeros(17))
