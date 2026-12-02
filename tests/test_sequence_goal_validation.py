import copy
import pytest
torch=pytest.importorskip('torch')
from test_sequence_policy import model
from valorant_lab.sequence.contract import NOOP


@pytest.fixture(autouse=True)
def deterministic_like_frozen_training():
    # The real recipe is deterministic. CPU nondeterministic kernels can differ
    # in their last bits even when only the timing of a scalar check changes.
    previous=torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:yield
    finally:torch.use_deterministic_algorithms(previous)


def test_sequence_validates_late_invalid_goal_before_decoding(model):
    x=torch.zeros(2,4,112,10,18); previous=torch.tensor(NOOP).repeat(2,4,1)
    goals=torch.zeros(2,4,dtype=torch.long);goals[1,-1]=1
    with pytest.raises(ValueError,match='public goal'):model(x,previous,encoded=True,goals=goals)
    with pytest.raises(ValueError,match='public goal'):
        model.decoder(torch.zeros(2,256,8,16),previous[:,0],torch.ones(2,dtype=torch.long))


def test_once_per_sequence_validation_preserves_outputs_state_and_gradients(model,monkeypatch):
    torch.manual_seed(42)
    optimized=copy.deepcopy(model);reference=copy.deepcopy(model)
    original=reference.decoder._decode_validated
    def old_each_frame(memory,previous,goal,labels=None):
        if torch.any(goal!=0):raise ValueError('unknown goal')
        return original(memory,previous,goal,labels)
    monkeypatch.setattr(reference.decoder,'_decode_validated',old_each_frame)
    x=torch.randn(2,5,112,10,18);previous=torch.tensor(NOOP).repeat(2,5,1)
    goals=torch.zeros(2,5,dtype=torch.long)
    a=reference(x,previous,encoded=True,goals=goals);b=optimized(x,previous,encoded=True,goals=goals)
    for u,v in zip(a.logits,b.logits): assert torch.equal(u,v)
    for u,v in zip(a.state,b.state):assert torch.equal(u,v)
    assert torch.equal(a.actions,b.actions)
    sum(v.sum() for v in a.logits).backward();sum(v.sum() for v in b.logits).backward()
    for u,v in zip(reference.parameters(),optimized.parameters()):
        if u.grad is not None:assert torch.equal(u.grad,v.grad)
