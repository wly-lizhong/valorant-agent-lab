import numpy as np
import pytest
from valorant_lab.navigation.supervision import expert_action_events,event_multipliers
from valorant_lab.navigation.observation import NOOP


def trajectory():
    actions=np.tile(NOOP,(9,1));actions[2:6,0]=1
    previous=np.concatenate((np.array(NOOP)[None],actions[:-1]))
    expert=np.array([False,False,True,True,True,True,True,True,False])
    return actions,previous,expert,np.ones(9,bool)


def test_actual_onset_change_brake_and_unsupervised_boundary():
    a,p,e,v=trajectory();events=expert_action_events(a,p,e,v)
    assert np.flatnonzero(events).tolist()==[2,6]
    assert event_multipliers(a,p,e,v,1).tolist()==[1.]*9
    assert event_multipliers(a,p,e,v,8).tolist()==[1,1,8,1,1,1,8,1,1]
    e[4]=False
    assert np.flatnonzero(expert_action_events(a,p,e,v)).tolist()==[2,5,6]
    v[6]=False
    assert not expert_action_events(a,p,e,v)[6]


def test_window_cut_is_not_an_artificial_action_event():
    from valorant_lab.navigation.training import batch_arrays
    a,p,e,v=trajectory()
    d=dict(actions=a,previous_actions=p,expert=e,valid=v,
           minimap=np.zeros((9,224,224,3),np.uint8),goals=np.zeros((9,16),np.float32),dt=np.full(9,.05,np.float32))
    class Data:
        goal_size=16
        episodes=[{'family':'x'}]
        def episode(self,i):return d
    data=Data();features=[np.zeros((9,2,2,2),np.float32)];weights={'x':2.}
    _,whole=batch_arrays(data,features,[(0,0,9)],weights,memory_only_warmup=True,event_weight=8)
    _,cut=batch_arrays(data,features,[(0,4,9)],weights,memory_only_warmup=True,event_weight=8)
    np.testing.assert_array_equal(cut['weights'][0],whole['weights'][0,4:])
    assert cut['weights'][0,0]==2. # Ongoing forward, not a new onset.
    np.testing.assert_array_equal(cut['expert'][0],e[4:])
    _,default=batch_arrays(data,features,[(0,4,9)],weights,memory_only_warmup=True)
    _,one=batch_arrays(data,features,[(0,4,9)],weights,memory_only_warmup=True,event_weight=1)
    for key in default:np.testing.assert_array_equal(default[key],one[key])


@pytest.mark.parametrize('factor',[0,9,float('nan')])
def test_unregistered_event_weight_rejected(factor):
    with pytest.raises(ValueError):event_multipliers(*trajectory(),factor)
