import copy
import pytest
import torch
from test_navigation_unseen_backward import parent_fixture
from valorant_lab.navigation.travel import initialize_unseen_backward_candidate
from valorant_lab.navigation.backward_constraint import enable_constraint
from valorant_lab.navigation.head_selection import combine_locomotion_and_downstream


def test_fixed_selection_preserves_recurrent_state_and_exact_sources(monkeypatch):
    parent,args=parent_fixture(monkeypatch)
    right,_=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    left,transfer=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    left,_=enable_constraint(left,transfer)
    with torch.no_grad():
        left.heads[0].bias[2].add_(20)
        right.heads[0].bias[:2].add_(1)
        right.heads[3].bias[0].add_(5)
    a={k:v.clone() for k,v in left.state_dict().items()};b={k:v.clone() for k,v in right.state_dict().items()}
    result,receipt=combine_locomotion_and_downstream(left,right)
    assert result.schema=='navigation-direct-goal-v10'
    assert not receipt['runtime_action_override'] and receipt['optimizer_updates']==0
    assert all(torch.equal(v,(a if k.startswith('heads.0.') else b)[k]) for k,v in result.state_dict().items())
    left.eval();right.eval();r=result(*args,encoded=True)
    assert torch.equal(r.logits[0],left(*args,encoded=True).logits[0])
    assert all(torch.equal(v,w) for v,w in zip(r.state,right(*args,encoded=True).state))
    assert all(torch.equal(v,a[k]) for k,v in left.state_dict().items())
    assert all(torch.equal(v,b[k]) for k,v in right.state_dict().items())
    clone=type(result)(result.architecture,seed=1).eval();clone.load_state_dict(result.state_dict(),strict=True)
    assert torch.equal(r.actions,clone(*args,encoded=True).actions)
    with torch.no_grad():right.condition[0].weight.add_(.1)
    with pytest.raises(ValueError,match='Shared representation'):combine_locomotion_and_downstream(left,right)


def test_wrong_protocol_or_nonfinite_source_rejected(monkeypatch):
    parent,_=parent_fixture(monkeypatch)
    right,_=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    with pytest.raises(ValueError):combine_locomotion_and_downstream(right,right)
    left,transfer=initialize_unseen_backward_candidate(parent,old_backward_frames=0,new_backward_frames=9)
    left,_=enable_constraint(left,transfer)
    with torch.no_grad():left.heads[0].bias[2]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):combine_locomotion_and_downstream(left,right)
