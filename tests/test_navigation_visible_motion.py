import numpy as np
import pytest
from valorant_lab.navigation.visible_motion import visible_motion_features


def fixture():
    pose=np.zeros((24,5));pose[:,3:]=1;previous=np.tile([1,0,0,4,4,0,0,0],(24,1));rev=np.zeros(24,int);time=np.arange(24)*.05
    return pose,previous,rev,time


def test_stationary_command_is_observable_but_not_an_action_rule():
    p,a,r,t=fixture();x=visible_motion_features(p,a,r,t)
    assert x[20,2]==0 and x[20,4]==1 and x[20,6]==1
    p[:,1]=-np.arange(24)*.27;y=visible_motion_features(p,a,r,t)
    assert y[20,0]==pytest.approx(1) and y[20,6]==0


def test_future_data_cannot_change_history_and_goal_change_clears_window():
    p,a,r,t=fixture();x=visible_motion_features(p,a,r,t)
    p[15:,0]=3;a[15:,0]=2;y=visible_motion_features(p,a,r,t)
    np.testing.assert_array_equal(x[:15],y[:15])
    r[15:]=1;z=visible_motion_features(p,a,r,t)
    assert not z[15].any() and z[16,5]==pytest.approx(.05)


def test_stale_or_invalid_observation_is_not_silently_used():
    p,a,r,t=fixture();t[3]=t[2]
    with pytest.raises(ValueError):visible_motion_features(p,a,r,t)
    t[3]=.15;p[4,0]=np.nan
    with pytest.raises(ValueError):visible_motion_features(p,a,r,t)
