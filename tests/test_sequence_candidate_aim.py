import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from valorant_lab.sequence.candidate_geometry import label_visible_candidate
from valorant_lab.sequence.candidate_aim import CandidateAimReadout, LearnedAimDetector, decode_aim
from valorant_lab.sequence.candidate_readout import CandidateReadout, LearnedCandidateDetector, READOUT_INPUTS
from valorant_lab.sequence.visual_combat_probe import VisibleTarget

def view():
    return {"viewport":[960,540],"targets":[{"exists":True,"dead":False,"head_pixel":[480,270],
        "behind_camera":False,"head_in_viewport":True,"head_line_of_sight":True}]}

def test_geometry_requires_visible_head_and_keeps_exact_scaled_target():
    target=VisibleTarget((125,68,132,92),(128.,70.),20)
    result=label_visible_candidate(view(),target,144,256,split="train",expert=True,verified=True)
    assert result==dict(label=1,reason="visible_head",target_aim=[128.,72.])
    for key,value in [("head_line_of_sight",False),("behind_camera",True),("dead",True)]:
        v=view();v["targets"][0][key]=value
        assert label_visible_candidate(v,target,144,256,split="train",expert=True,verified=True)["label"]==0
    background=VisibleTarget((20,30,40,50),(30.,32.),20)
    assert label_visible_candidate(view(),background,144,256,split="train",expert=True,verified=True)["label"]==0

@pytest.mark.parametrize("split,expert,verified",[("dev",True,True),("validation",True,True),("test",True,True),("train",False,True),("train",True,False)])
def test_annotation_cannot_learn_other_partitions_or_context(split,expert,verified):
    with pytest.raises(ValueError):
        label_visible_candidate(view(),VisibleTarget((1,1,2,2),(1.,1.),3),144,256,
                                split=split,expert=expert,verified=verified)

def test_zero_residual_preserves_old_head_and_gradient_can_learn_xy():
    torch.manual_seed(3);old=CandidateReadout();new=CandidateAimReadout()
    new.initialize_from_validity(old);x=torch.randn(8,READOUT_INPUTS)
    logits,offsets=new.outputs(x)
    assert torch.equal(logits,old(x)) and torch.count_nonzero(offsets)==0
    target=VisibleTarget((125,68,132,92),(128.,70.),20)
    assert decode_aim(target,[0,0])==target
    assert np.allclose(decode_aim(target,[.25,.2]).aim,(130.5,75.4))
    (offsets-torch.tensor([.1,-.1])).square().mean().backward()
    assert new.aim.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):decode_aim(target,[float("nan"),0])

def test_rgb_only_runtime_matches_legacy_before_adaptation():
    torch.manual_seed(5);old=CandidateReadout();new=CandidateAimReadout();new.initialize_from_validity(old)
    policy=SimpleNamespace(visual_trainable=False,eval=lambda:policy)
    a=LearnedCandidateDetector(policy,old,device="cpu",proposal_mode="all_components")
    b=LearnedAimDetector(policy,new,device="cpu",proposal_mode="all_components")
    frame=np.zeros((144,256,3),np.uint8);frame[65:95,125:133]=[230,20,20]
    rgb=torch.from_numpy(frame).permute(2,0,1)[None];spatial=torch.randn(1,112,10,18)
    assert a.predict_batch([frame],encoded_rgb=rgb,encoded_spatial=spatial)==b.predict_batch([frame],encoded_rgb=rgb,encoded_spatial=spatial)
    assert a.last==b.last

def test_localization_supervision_rejects_hidden_or_unrepresentable_targets():
    from valorant_lab.sequence.candidate_training import aim_supervision
    arrays={"a":{"frames":np.zeros((1,144,256,3),np.uint8)}}
    row=dict(episode="a",label=1,aim=[128.,70.],box=[125,68,132,92],target_aim=[128.,72.])
    base,target,scale=aim_supervision([row],arrays)
    assert np.array_equal(target,[[128.,72.]]) and np.array_equal(scale,[[10.,27.]])
    for changes in [{"target_aim":None},{"target_aim":[999.,0.]},{"label":0},{"target_aim":[200.,72.]}]:
        with pytest.raises(ValueError):aim_supervision([{**row,**changes}],arrays)
    assert np.array_equal(aim_supervision([{**row,"label":0,"target_aim":None}],arrays)[1],base)

def test_two_pixel_label_margin_is_representable_for_tiny_fragments():
    from valorant_lab.sequence.candidate_training import aim_supervision
    row=dict(episode="a",label=1,aim=[130.,60.48],box=[129,60,132,64],target_aim=[127.6453946667,65.768392])
    arrays={"a":{"frames":np.zeros((1,144,256,3),np.uint8)}}
    base,target,scale=aim_supervision([row],arrays)
    residual=(target-base)/scale
    decoded=decode_aim(VisibleTarget(tuple(row["box"]),tuple(row["aim"]),5),residual[0])
    assert np.allclose(decoded.aim,target[0]) and (np.abs(residual)<1).all()
