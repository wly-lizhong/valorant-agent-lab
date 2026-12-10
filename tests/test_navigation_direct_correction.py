from types import SimpleNamespace
import copy
import numpy as np
import pytest
from valorant_lab.navigation.direct_correction import correction_cuts,correction_id,replay_difference
from valorant_lab.navigation.observation import NOOP


def test_train_only_cut_before_long_stall_and_context_ownership():
    rows=[dict(action=list(NOOP),phase=2,pose=dict(valid=True,x=0,z=0),goal=dict(x=2,z=0)) for _ in range(24)]
    teacher=copy.deepcopy(rows)
    for r in teacher:r['action'][0]=1
    assert correction_cuts({'split':'train'},rows,teacher)==[('early-divergence',4),('premature-stop',10)]
    for r in rows:r['phase']=1
    assert ('premature-stop',10) not in correction_cuts({'split':'train'},rows,teacher)
    with pytest.raises(ValueError):correction_cuts({'split':'dev'},rows,teacher)


def test_replay_mismatch_stops_data_admission_even_with_same_goal():
    rgb=np.zeros((150,280,3),np.uint8);mini=np.zeros((224,224,3),np.uint8)
    obs=SimpleNamespace(rgb=rgb,minimap=mini);pose=SimpleNamespace(x=0,z=0,yaw=0,valid=True)
    source=dict(public_pose=np.array([[0,0,0,1,1]]),rgb=rgb[None],minimap=mini[None])
    assert replay_difference(obs,pose,source,0)['passed']
    pose.x=.11
    assert not replay_difference(obs,pose,source,0)['passed']
    pose.x=0;source['rgb']=np.full((1,150,280,3),3,np.uint8)
    assert not replay_difference(obs,pose,source,0)['passed']


def test_correction_round_identity_preserves_history_and_prevents_path_escape():
    assert correction_id('train-000','early-divergence')=='correction-train-000-early-divergence'
    assert correction_id('train-000','early-divergence','r06')=='correction-r06-train-000-early-divergence'
    assert correction_id('train-000','early-divergence','r06')!=correction_id('train-000','early-divergence')
    for value in ('../old','', 'bad/name','a b'):
        with pytest.raises(ValueError):correction_id('train-000','early-divergence',value)
