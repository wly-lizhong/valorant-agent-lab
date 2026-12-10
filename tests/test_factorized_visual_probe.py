from types import SimpleNamespace
import numpy as np
import pytest
import torch
from valorant_lab.sequence.candidate_readout import CandidateReadout,READOUT_INPUTS
from valorant_lab.sequence.candidate_aim import CandidateAimReadout
from valorant_lab.sequence.factorized_visual_probe import FactorizedVisualProbe
from valorant_lab.sequence.visual_combat_probe import VisibleTarget


def heads():
    a,b=CandidateReadout(),CandidateAimReadout()
    with torch.no_grad():
        for h in (a,b):
            for p in h.parameters():p.zero_()
        a.net[2].bias.fill_(3);b.net[2].bias.fill_(-3)
        b.aim.bias.copy_(torch.tensor([.2,-.2]))
    policy=SimpleNamespace(visual_trainable=False,eval=lambda:policy)
    return policy,a,b


def test_factor_swap_uses_selected_classifier_and_independent_aim():
    policy,a,b=heads();x=torch.zeros(2,READOUT_INPUTS);target=VisibleTarget((10,20,20,40),(15.,22.),40)
    with torch.inference_mode():
        first=FactorizedVisualProbe(policy,a,b,parts='validity013-aim003',device='cpu')
        second=FactorizedVisualProbe(policy,a,b,parts='validity003-legacy',device='cpu')
        p,r=first._score_vectors(x);q,s=second._score_vectors(x)
    assert p[0]>.9 and q[0]<.1 and np.array_equal(r,s)
    assert first._decode_target(target,r,0).aim!=target.aim
    assert second._decode_target(target,s,0)==target
    with pytest.raises(ValueError):FactorizedVisualProbe(policy,a,b,parts='automatic',device='cpu')


@pytest.mark.parametrize('backend', ['python', 'scipy'])
def test_rgb_only_and_shared_encoder_not_reexecuted(backend):
    if backend == 'scipy':
        pytest.importorskip('scipy')
    policy,a,b=heads();det=FactorizedVisualProbe(policy,a,b,parts='validity013-aim003',device='cpu',component_backend=backend)
    frame=np.zeros((144,256,3),np.uint8);frame[65:95,125:133]=[230,20,20]
    rgb=torch.from_numpy(frame).permute(2,0,1)[None];spatial=torch.zeros(1,112,10,18)
    result=det.predict_batch([frame],encoded_rgb=rgb,encoded_spatial=spatial)
    assert result[0] is not None and det.last[0]['accepted']
    assert not hasattr(policy,'encode')
