import numpy as np
import pytest
import torch
from valorant_lab.sequence.terminal_negative_adaptation import cohorts,sample_indices,decision_retention_loss,evaluate_gate,validate_recipe,adapt_terminal,validate_terminal_row


def recipe():
    return dict(schema='terminal-negative-adaptation-v1',proposal_mode='all_components',sampling='teacher16-positive16-negative16-terminal16-hard-v1',batch_size=64,
                guard_weight=4.,guard_top_k=128,max_updates=64,max_presentations=4096,max_seconds=180,max_guard_presentations=2000000,learning_rate=1e-5,seed=123)


def test_whole_origin_holdout_never_sampled_or_retained():
    y=np.array([1,0,0,0,1,0]);h=np.array([False,False,False,True,True,True]);t=np.array([False,False,True,True,False,False]);p=np.array([.9,.1,.8,.99,.99,.1])
    pools,guard=cohorts(y,h,t,p)
    assert [a.tolist() for a in pools]==[[0],[1],[2],[2]] and guard.tolist()==[0,1]
    chosen=sample_indices([torch.from_numpy(a) for a in pools],torch.Generator().manual_seed(4))
    assert chosen.tolist()==[0]*16+[1]*16+[2]*32


def test_terminal_positive_and_no_fit_hard_negatives_rejected():
    for y,p in [([1,0,1],[.9,.1,.8]),([1,0,0],[.9,.1,.1])]:
        with pytest.raises(ValueError):cohorts(y,np.zeros(3,bool),np.array([False,False,True]),p)


def test_retention_protects_both_live_accepts_and_background_rejections():
    logits=torch.tensor([0.,0.,-4.,4.],requires_grad=True);prior=torch.tensor([.9,.1,.1,.9],requires_grad=True);labels=torch.tensor([1.,0.,0.,1.])
    decision_retention_loss(logits,prior,labels).backward()
    assert logits.grad[0]<0 and logits.grad[1]>0 and torch.all(logits.grad[2:]==0) and prior.grad is None


@pytest.mark.parametrize('key,value',[('max_updates',65),('max_seconds',181),('max_presentations',4097),('learning_rate',float('nan')),('batch_size',128)])
def test_budget_and_recipe_are_explicit(key,value):
    c=recipe();c[key]=value
    with pytest.raises(ValueError):validate_recipe(c)


def test_lower_false_positives_cannot_hide_lost_live_target_recall():
    before={'old_holdout':dict(n=10,positive=3,tp=3,fp=2)};after={'old_holdout':dict(n=10,positive=3,tp=2,fp=0)}
    bt={'fit':dict(n=5,fp=2),'holdout':dict(n=3,fp=1)};at={'fit':dict(n=5,fp=0),'holdout':dict(n=3,fp=0)}
    assert not evaluate_gate(before,after,bt,at)['passed']
    assert evaluate_gate(before,before,bt,at)['passed']


def test_existing_model_directory_never_overwritten(tmp_path):
    model=tmp_path/'readout-final.pt';model.write_bytes(b'retained')
    c=recipe();c['initializer']=str(model)
    with pytest.raises(FileExistsError):adapt_terminal(c,tmp_path)
    assert model.read_bytes()==b'retained'


def test_negative_label_age_and_frame_are_verified_against_actual_trace():
    row=dict(terminal_negative=True,label=0,index=20,death_age=.75,rgb_sha256='observed')
    trace=dict(index=20,rgb_sha256='observed',expert=False,policy_action_supervision=False,
               before=dict(step=20,simulation_time=1.,enemies_spawned=1,enemy_states=[{'dead':True}]))
    validate_terminal_row(row,trace,.25)
    for change in [{'death_age':.5},{'index':21},{'rgb_sha256':'another-frame'},{'label':1}]:
        with pytest.raises(ValueError):validate_terminal_row({**row,**change},trace,.25)
    with pytest.raises(ValueError):validate_terminal_row(row,{**trace,'expert':True},.25)
