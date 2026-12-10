import copy
import pytest
from valorant_lab.scenario import digest
from valorant_lab.sequence.admission_identity import approved_training_identity


def inputs():
    old={'episodes':[{'id':'old','split':'train'}]}
    new={'episodes':[{'id':'new','split':'train'},{'id':'validation','split':'validation'}]}
    for m in (old,new):m['identity_sha256']=digest(m)
    a={'parent_sha256':'a'*64,'old_dataset':old['identity_sha256'],
       'new_dataset':new['identity_sha256'],'train_ids':['new'],'train_count':2}
    return a,old,new


def test_derives_exact_identity_from_approved_receipt_without_validation():
    a,o,n=inputs();before=copy.deepcopy((a,o,n))
    got=approved_training_identity(a,o,n,parent_sha256='a'*64)
    assert got['train_ids']==['old','new'] and got['dataset_identities']==[o['identity_sha256'],n['identity_sha256']]
    assert (a,o,n)==before


@pytest.mark.parametrize('change',['typo','receipt','episode','split','parent'])
def test_rejects_mistyped_unapproved_or_relabeled_inputs_before_gpu(change):
    a,o,n=inputs();parent='a'*64
    if change=='typo':a['new_dataset']+='6'
    elif change=='receipt':a['new_dataset']='b'*64
    elif change=='episode':a['train_ids']=['wrong']
    elif change=='split':n['episodes'][1]['split']='train'
    else:parent='b'*64
    with pytest.raises(ValueError):approved_training_identity(a,o,n,parent_sha256=parent)
