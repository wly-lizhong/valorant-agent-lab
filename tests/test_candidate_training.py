import numpy as np
import pytest
pytest.importorskip('torch')
from valorant_lab.sequence.candidate_training import partition_samples, validate_recipe, classification_report


def test_internal_holdout_is_by_whole_approved_train_episode():
    rows=[dict(episode=e,index=i,split='train',label=1) for e in ('a','b') for i in range(2)]
    assert partition_samples(rows,{'a'},{'a','b'}).tolist()==[True,True,False,False]
    rows[3]['split']='validation'
    with pytest.raises(ValueError):partition_samples(rows,{'a'},{'a','b'})


def test_duplicated_frames_or_unapproved_holdout_fail_closed():
    rows=[dict(episode='a',index=0,split='train',label=1)]*2
    with pytest.raises(ValueError):partition_samples(rows,{'a'},{'a','b'})
    with pytest.raises(ValueError):partition_samples(rows,{'test'},{'a','b'})


def test_distinct_boxes_in_one_frame_are_auxiliary_examples_not_actions():
    rows=[dict(episode=e,index=0,split='train',label=0,box=box) for e,box in
          [('a',[1,2,3,4]),('a',[5,6,7,8]),('b',[1,2,3,4])]]
    assert partition_samples(rows,{'a'},{'a','b'}).tolist()==[True,True,False]
    with pytest.raises(ValueError):partition_samples(rows+[rows[0]],{'a'},{'a','b'})


def test_training_cannot_silently_expand_budget():
    config=dict(schema='visible-candidate-fit-v1',max_updates=256,max_presentations=16384,max_seconds=300,
                batch_size=64,learning_rate=.001,holdout_episodes=['a','b','c','d'])
    validate_recipe(config)
    for k in ('max_updates','max_presentations','max_seconds'):
        changed=dict(config);changed[k]+=1
        with pytest.raises(ValueError):validate_recipe(changed)


def test_classification_counts_false_proposals_separately():
    rows=[dict(reason='positive'),dict(reason='empty'),dict(reason='dead')]
    result=classification_report([.9,.9,.1],[1,0,0],rows,np.array([True,True,True]))
    assert result['total']==dict(n=3,positive=1,negative=2,true_positive=1,false_negative=0,false_positive=1,true_negative=1)
    assert result['by_reason']['empty']['false_positive']==1
