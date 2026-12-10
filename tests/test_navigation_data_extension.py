import copy,json
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.data import verify_extension,file_sha,cap_expert_mask


def test_append_only_data_requires_exact_ancestry_and_unchanged_old_labels(tmp_path):
    e=dict(id='old',file='one.npz',sha256='frame-and-label-sha',group_id='spatial-train',split='train',expert_frames=10)
    old=SimpleNamespace(path=tmp_path/'old.json',manifest=dict(schema='navigation-direct-trajectories-v1',episodes=[e]))
    old.path.write_text(json.dumps(old.manifest))
    new=copy.deepcopy(old.manifest);new['episodes'][0]['file']='storage/one.npz'
    new['parent_manifest_sha256']=file_sha(old.path)
    new['episodes'].append(dict(id='suffix',split='train',raw_sha256='raw',source_context_sha256='prefix'))
    data=SimpleNamespace(manifest=new)
    assert verify_extension(data,old)['new_episodes']==1
    new['episodes'][0]['expert_frames']=11
    with pytest.raises(ValueError,match='replaced or relabelled'):verify_extension(data,old)
    new['episodes'][0]['expert_frames']=10;new['episodes'][1]['split']='dev'
    with pytest.raises(ValueError,match='Only audited train'):verify_extension(data,old)


def test_paired_budget_masks_only_valid_expert_and_never_labels_context():
    b=dict(expert=np.array([[False,True,True],[True,False,True]]),valid=np.array([[True,False,True],[True,True,True]]))
    original=b['expert'].copy()
    assert cap_expert_mask(b,2)==2
    assert (b['expert']&b['valid']).sum()==2
    assert not (b['expert']&~original).any()
    assert not b['expert'][1,2]
    assert cap_expert_mask(b,0)==0
    assert not (b['expert']&b['valid']).any()


def test_full_teacher_rollout_has_distinct_provenance_not_fake_policy_prefix(tmp_path):
    old=SimpleNamespace(path=tmp_path/'old.json',manifest={'episodes':[]})
    old.path.write_text(json.dumps(old.manifest))
    e=dict(id='actual-teacher',split='train',source='verified_rule_A',admission_kind='qualified_teacher_rollout',
        teacher_result_sha256='receipt',source_task_sha256='task',source_partition_sha256='partition')
    new=SimpleNamespace(manifest={'episodes':[e],'parent_manifest_sha256':file_sha(old.path)})
    assert verify_extension(new,old)['new_episodes']==1
    del e['teacher_result_sha256']
    with pytest.raises(ValueError,match='Only audited train'):verify_extension(new,old)
