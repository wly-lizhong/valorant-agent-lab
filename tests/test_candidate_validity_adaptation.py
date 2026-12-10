import numpy as np
import pytest
import torch
from valorant_lab.sequence.candidate_validity_adaptation import coverage_pools,mixed_indices,validate_recipe,offline_gate,adapt_validity
from valorant_lab.sequence.candidate_validity_adaptation import rejection_pool,rejection_loss


def test_holdout_errors_and_rollout_animation_negatives_are_never_mined():
    labels=np.array([1,0,1,0,0,0,0,1]);hold=np.array([False]*5+[True,True,True]);domain=np.array([0,0,1,1,2,2,0,1]);p=np.array([.9,.8,.1,.99,.7,.99,.99,.01])
    pools=coverage_pools(labels,hold,domain,p)
    assert [v.tolist() for v in pools]==[[0],[1],[2],[4],[4]]
    selected=mixed_indices([torch.from_numpy(x) for x in pools],torch.Generator().manual_seed(37))
    assert selected.tolist()==[0]*16+[1]*16+[2]*16+[4]*16


def test_holdout_cannot_substitute_for_missing_fit_hard_negatives():
    with pytest.raises(ValueError,match='evidence'):
        coverage_pools([1,0,1,0,0],np.array([False,False,False,False,True]),[0,0,1,2,2],[.9,.1,.8,.1,.99])


def recipe():
    return dict(schema='classifier-coverage-adaptation-v1',proposal_mode='all_components',batch_size=64,
        sampling='teacher32-positive16-background16-v1',max_updates=64,max_presentations=4096,max_seconds=120,learning_rate=.00005,seed=37)


@pytest.mark.parametrize('key,value',[('max_updates',65),('max_seconds',121),('max_presentations',4097),('batch_size',128),('learning_rate',.001)])
def test_limits_reject_silent_training_expansion(key,value):
    c=recipe();c[key]=value
    with pytest.raises(ValueError):validate_recipe(c)


def test_existing_output_is_never_overwritten(tmp_path):
    out=tmp_path/'retained';out.mkdir();keep=out/'checkpoint.pt';keep.write_bytes(b'original')
    c=recipe();c.update(parent=str(keep),initializer=str(tmp_path/'initializer.pt'))
    with pytest.raises(FileExistsError):adapt_validity(c,out)
    assert keep.read_bytes()==b'original'


def test_retention_gate_fails_even_when_training_targets_improve():
    m=dict(rollout_fit={'fn':100},background_fit={'fp':0},old_holdout={'tp':160,'fp':26},
        rollout_holdout={'tp':287,'fp':74},background_holdout={'fp':1})
    limits=dict(rollout_fit_fn_max=156,background_fit_fp_max=55,old_holdout_tp_min=158,rollout_holdout_tp_min=285,
        old_holdout_fp_max=25,rollout_holdout_fp_max=74,background_holdout_fp_max=1)
    result=offline_gate(m,limits)
    assert not result['passed'] and set(result['failed'])=={'old_holdout_fp_max'}


def test_rejection_cohort_excludes_holdout_existing_teacher_errors_and_new_background():
    y=np.array([1,0,1,0,0,0,0]);h=np.array([False]*6+[True]);d=np.array([0,0,1,2,2,1,1]);p=np.array([.8,.2,.1,.8,.1,.8,.2])
    assert rejection_pool(y,h,d,p).tolist()==[1]


def test_rejection_guard_opposes_false_positive_drift_without_grad_to_teacher():
    logits=torch.tensor([0.,-4.],requires_grad=True);teacher=torch.tensor([.2,.2],requires_grad=True)
    loss=rejection_loss(logits,teacher,128);loss.backward()
    assert logits.grad[0]>0 and logits.grad[1]==0 and teacher.grad is None
    assert rejection_loss(torch.tensor([-4.,-4.]),teacher,128)==0
