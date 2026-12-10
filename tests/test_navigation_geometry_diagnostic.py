"""Small information probe; never claims full visual navigation."""
import pytest
torch=pytest.importorskip('torch')
from valorant_lab.navigation.geometry_diagnostic import GeometryDiagnostic
from valorant_lab.navigation.observation import NOOP


def test_public_condition_changes_logits_with_valid_navigation_only_actions():
    model=GeometryDiagnostic().eval()
    goals=torch.zeros(1,2,16);goals[0,1,3]=1
    previous=torch.tensor(NOOP).expand(1,2,8)
    out=model(None,None,goals,previous,None)
    assert model.diagnostic_only and out.state is None
    assert any(not torch.equal(x[:,0],x[:,1]) for x in out.logits)
    assert torch.equal(out.actions[:,:,4:],previous[:,:,4:])


def test_wrong_public_feature_shape_rejected_and_all_heads_trainable():
    model=GeometryDiagnostic()
    previous=torch.tensor(NOOP).expand(1,2,8)
    with pytest.raises(ValueError):model(None,None,torch.zeros(1,2,15),previous,None)
    out=model(None,None,torch.ones(1,2,16),previous,None)
    sum(x.square().mean() for x in out.logits).backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert model.net[-1].weight.grad.abs().sum()>0
