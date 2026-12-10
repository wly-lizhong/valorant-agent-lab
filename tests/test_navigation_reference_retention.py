import numpy as np
import pytest
import hashlib
import json
from valorant_lab.navigation.reference_retention import owned_mask, ReferenceStates


def test_only_actually_owned_commands_are_reference_labels():
    got = owned_mask(np.array([2, 0, 1, 2, 2, 2, 2]),
        np.array([True, True, True, False, True, True, True]),
        np.array([True, True, True, True, False, True, True]),
        np.array([True, True, True, True, True, False, True]),
        np.array([False, False, False, False, False, False, True]))
    assert got.tolist() == [True, False, False, False, False, False, False]


def test_manifest_identity_required(tmp_path):
    p = tmp_path / 'reference.json'
    p.write_text('{}')
    with pytest.raises(ValueError, match='identity'):
        ReferenceStates(p, '0' * 64)


@pytest.mark.parametrize('bad', ['expert', 'validation', 'handoff', 'unadmitted', None])
def test_reference_never_becomes_expert_or_evaluation_training(tmp_path, bad):
    d = dict(fusion=np.zeros((2, 256), np.float32), condition=np.array([[0, 0, 0, 4]] * 2),
        phase=np.array([2, 1]), eligible=np.array([True, False]), expert=np.array([bad == 'expert', False]),
        owner_navigation=np.ones(2, bool), actual_matches=np.ones(2, bool), valid=np.ones(2, bool), parked=np.zeros(2, bool))
    for j, size in enumerate((3, 3, 3, 9)):
        d['logits_' + str(j)] = np.zeros((2, size), np.float32)
    if bad == 'handoff':
        d['eligible'][1] = True
    file = tmp_path / 'ref.npz'
    np.savez_compressed(file, **d)
    m = dict(schema='navigation-reference-states-v1', role='reference-consistency-only', train_eligible=False,
        admitted=bad != 'unadmitted', base_sha256='fixed', episodes=[dict(split='validation' if bad == 'validation' else 'train',
        strict_success=True, false_arrival=False, max_stall=0., file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())])
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(m))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if bad is None:
        assert ReferenceStates(path, sha).count == 1
    else:
        with pytest.raises(ValueError):
            ReferenceStates(path, sha)


def test_backward_reference_ignores_new_and_unsupervised_rows():
    import torch
    from types import SimpleNamespace
    from valorant_lab.navigation.reference_retention import backward_reference_loss
    teacher=[torch.zeros(2,2,n,requires_grad=True) for n in (3,3,3,9)]
    student=[torch.ones(2,2,n,requires_grad=True) for n in (3,3,3,9)]
    actions=torch.zeros(2,2,8,dtype=torch.long);actions[...,0]=2
    expert=torch.tensor([[False,False],[True,True]])
    value,count=backward_reference_loss(SimpleNamespace(logits=student),SimpleNamespace(logits=teacher),
        actions,expert,torch.ones(2,2,dtype=torch.bool),torch.tensor([True,False]))
    assert value.item()==0 and count==0
    value.backward()
    assert all(x.grad is None for x in teacher)
    assert all(torch.count_nonzero(x.grad)==0 for x in student)


def test_backward_reference_has_gradient_only_on_old_correct_context():
    import torch
    from types import SimpleNamespace
    from valorant_lab.navigation.reference_retention import backward_reference_loss
    teacher=[torch.zeros(2,1,n) for n in (3,3,3,9)]
    teacher[0][...,2]=4
    student=[torch.zeros(2,1,n,requires_grad=True) for n in (3,3,3,9)]
    actions=torch.zeros(2,1,8,dtype=torch.long);actions[...,0]=2
    value,count=backward_reference_loss(SimpleNamespace(logits=student),SimpleNamespace(logits=teacher),
        actions,torch.ones(2,1,dtype=torch.bool),torch.ones(2,1,dtype=torch.bool),torch.tensor([True,False]))
    assert value>0 and count==1
    value.backward()
    assert student[0].grad[0,0,2]<0
    assert torch.count_nonzero(student[0].grad[1])==0
