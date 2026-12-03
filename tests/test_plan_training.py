import copy
import numpy as np
import pytest

from valorant_lab.sequence.plan_training import PlanTrainConfig, has_supervision, targets_for_rows
from valorant_lab.sequence.source_runtime import boundary


def row(i, *, role='human', generation=1):
    return dict(index=i, episode='e', control_generation=generation, role=role,
                ticks=[dict(keys=[False]*7, requested_yaw=float(i)/100, requested_pitch=0.)
                       for _ in range(boundary(i+1)-boundary(i))])


def test_forecast_target_not_current_or_future_image_and_handoff_mask():
    rows = [row(i, role='replay_context' if i<4 else 'human_correction', generation=1 if i<4 else 2)
            for i in range(7)]
    targets = targets_for_rows(rows)
    assert targets[:4] == [None]*4
    assert targets[4]['target_window'] == 5 and targets[5]['target_window'] == 6
    assert targets[6] is None
    assert has_supervision(targets[4])
    # No smoothing into a zero-input tail or backward label shift.
    rows[5] = row(5, role='human_correction', generation=2)
    for tick in rows[5]['ticks']:tick['requested_yaw'] = 0.
    assert targets_for_rows(rows)[4]['requested_angles'] == [0., 0.]


@pytest.mark.parametrize('field,value', [('max_updates',129), ('max_seconds',1201), ('chunk_length',0),
                                        ('max_epochs',0), ('head_lr',float('nan')), ('memory_lr',0),
                                        ('checkpoint_interval',0), ('seed',True)])
def test_configuration_has_hard_limits(field,value):
    from dataclasses import replace
    with pytest.raises(ValueError):replace(PlanTrainConfig(), **{field:value}).validate()


def test_defaults_are_single_finite_candidate():
    config=PlanTrainConfig(); config.validate()
    assert config.max_updates<=128 and config.max_seconds<=1200


def test_masked_prefix_is_not_an_expert_target():
    target=targets_for_rows([row(0),row(1)])[0]
    target=copy.deepcopy(target);target['angle_mask']=[False,False];target['key_mask']=np.zeros((4,7),bool).tolist()
    assert not has_supervision(target)


def test_key_edges_weight_exact_press_release_ticks_without_relabeling():
    from valorant_lab.sequence.plan_training import key_edge_weights
    from valorant_lab.sequence.source_plan import derive_plan
    rows=[row(i) for i in range(1,5)]
    rows[0]['ticks'][-1]['keys'][0]=True
    for tick in rows[1]['ticks']:tick['keys'][0]=True
    rows[2]['ticks'][0]['keys'][0]=True
    labels=[derive_plan(r) for r in rows];before=copy.deepcopy(labels)
    weights=np.asarray(key_edge_weights(labels,8.))
    assert weights[0,-1,0]==8. and weights[2,1,0]==8.
    assert np.count_nonzero(weights!=1)==2
    assert labels==before
    assert np.all(np.asarray(key_edge_weights(labels,1.))==1)


def test_key_edges_reset_unknown_context_gap_and_ignore_padding():
    from valorant_lab.sequence.plan_training import key_edge_weights
    from valorant_lab.sequence.source_plan import derive_plan
    a=derive_plan(row(1));b=derive_plan(row(2));c=derive_plan(row(4))
    for k in range(4):b['keys'][k][0]=True;c['keys'][k][0]=True
    a['key_mask'][-1][0]=False
    labels=[a,b,None,c]
    assert np.all(np.asarray(key_edge_weights(labels,8.))==1)
    b['target_window']=7
    assert np.all(np.asarray(key_edge_weights([a,b],8.))==1)
    c['keys'][3][0]=False  # Three-tick padding is not a release.
    assert np.all(np.asarray(key_edge_weights([c],8.))==1)
    for value in (0,8.01,float('nan')):
        with pytest.raises(ValueError):PlanTrainConfig(key_edge_weight=value).validate()


def test_formal_dataset_keeps_actual_image_and_future_action_separate(tmp_path):
    from test_plan_capture import formal_clip
    from valorant_lab.dataset import write_json
    from valorant_lab.sequence.plan_training import PlanDataset, DATASET_SCHEMA
    clip=formal_clip(tmp_path)
    spec=tmp_path/'dataset.json'
    write_json(spec, {'schema':DATASET_SCHEMA,'train':[clip.name],'validation':[]})
    data=PlanDataset(spec);item=data.chunk('train',0,0,2)
    assert item['frames'][:,0,0,0].tolist()==[0,1]
    assert item['labels'][0]['requested_angles'][0]==pytest.approx(1.2)
    assert item['labels'][1]['requested_angles'][0]==0
    assert set(item)=={'frames','labels','roles','reset'}
    assert data.identity['clips']['train'][0]['request_sha256']
    # Changed local pixels cannot silently substitute a different observation.
    (clip/'frame-000000.rgb.gz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Frozen local observation changed'):data.chunk('train',0,0,1)


def test_training_manifest_rejects_validation_and_duplicate_clips(tmp_path):
    from test_plan_capture import formal_clip
    from valorant_lab.dataset import write_json
    from valorant_lab.sequence.plan_training import PlanDataset, DATASET_SCHEMA
    parent=tmp_path/'validation';parent.mkdir();clip=formal_clip(parent,trial='V01')
    spec=tmp_path/'bad.json'
    write_json(spec, {'schema':DATASET_SCHEMA,'train':[str(clip)],'validation':[]})
    with pytest.raises(ValueError,match='Only approved train'):PlanDataset(spec)
    parent=tmp_path/'train';parent.mkdir();clip=formal_clip(parent)
    write_json(spec, {'schema':DATASET_SCHEMA,'train':[str(clip),str(clip)],'validation':[]})
    with pytest.raises(ValueError,match='Duplicate'):PlanDataset(spec)
    write_json(spec, {'schema':DATASET_SCHEMA,'train':[str(clip)],'validation':[],'test':[]})
    with pytest.raises(ValueError,match='dev/test'):PlanDataset(spec)
