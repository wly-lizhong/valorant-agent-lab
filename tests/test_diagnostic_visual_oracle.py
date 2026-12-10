from types import SimpleNamespace
import numpy as np
import pytest
import torch
from valorant_lab.sequence.diagnostic_visual_oracle import CurrentFrameLabels, attach_diagnostic_oracle
from valorant_lab.sequence.candidate_readout import CandidateReadout
from valorant_lab.sequence.candidate_aim import CandidateAimReadout
from valorant_lab.sequence.factorized_visual_probe import FactorizedVisualProbe


def fixture():
    policy=SimpleNamespace(visual_trainable=False,eval=lambda:policy)
    a,b=CandidateReadout(),CandidateAimReadout()
    with torch.no_grad():
        for m in (a,b):
            for p in m.parameters():p.zero_()
        a.net[2].bias.fill_(3)
    d=FactorizedVisualProbe(policy,a,b,parts='validity013-aim003',device='cpu')
    f=np.zeros((144,256,3),np.uint8);f[65:95,125:133]=[230,20,20]
    view=dict(viewport=[256,144],targets=[dict(exists=True,dead=False,head_pixel=[128,68],
        behind_camera=False,head_in_viewport=True,head_line_of_sight=True)])
    labels=CurrentFrameLabels();labels.remember('env',f,view)
    kw=dict(encoded_rgb=torch.from_numpy(f).permute(2,0,1)[None],encoded_spatial=torch.zeros(1,112,10,18))
    return d,f,view,labels,kw


def test_oracle_requires_explicit_nonlearning_contract_and_current_ownership():
    d,f,v,l,kw=fixture()
    with pytest.raises(ValueError):attach_diagnostic_oracle(d,l,mode='visible_aim_only',diagnostic_only=True,train_eligible=True)
    with pytest.raises(ValueError):l.points(f.copy())
    l.remember('env',f.copy(),v)
    with pytest.raises(ValueError):l.points(f)


def test_aim_replacement_preserves_validity_and_original_implementation():
    d,f,v,l,kw=fixture();original=d.predict_batch([f],**kw)[0]
    attach_diagnostic_oracle(d,l,mode='visible_aim_only',diagnostic_only=True,train_eligible=False)
    result=d.predict_batch([f],**kw)[0]
    assert result.box==original.box and result.aim==(128,68)
    assert d.last[0]['probability']>.9 and d.last[0]['oracle_diagnostic']['promotable'] is False


def test_no_hidden_or_nonpixel_head_substitution():
    d,f,v,l,kw=fixture();v['targets'][0]['head_line_of_sight']=False
    assert l.points(f)==[]
    v['targets'][0]['head_line_of_sight']=True;v['targets'][0]['head_pixel']=[10,10]
    assert l.points(f)==[]
    attach_diagnostic_oracle(d,l,mode='visible_validity_only',diagnostic_only=True,train_eligible=False)
    assert d.predict_batch([f],**kw)==[None]


def test_validity_replacement_keeps_learned_aim():
    d,f,v,l,kw=fixture();original=d.predict_batch([f],**kw)[0]
    attach_diagnostic_oracle(d,l,mode='visible_validity_only',diagnostic_only=True,train_eligible=False)
    result=d.predict_batch([f],**kw)[0]
    assert result==original
