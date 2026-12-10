import pytest
from valorant_lab.navigation.direct_correction import oscillation_recovery_cuts


def trace():
    return [dict(action=[0,0,0,0 if i%2 else 8,4,0,0,0],phase=2,owner='navigation',
        pose=dict(valid=True,x=0.,z=0.,yaw=12. if i%2 else 0.),goal=dict(x=1.,z=0.,revision=0)) for i in range(25)]


def test_actual_stationary_turn_loop_selects_first_recoverable_window():
    assert oscillation_recovery_cuts({'split':'train'},trace())==[('stationary-turn-loop',20)]
    with pytest.raises(ValueError):oscillation_recovery_cuts({'split':'dev'},trace())


@pytest.mark.parametrize('kind',['normal_turn','progress','tiny_adjustment','goal_change','manual','pause','invalid','parking'])
def test_legitimate_turns_and_control_boundaries_are_not_loop_examples(kind):
    rows=trace()
    for i,row in enumerate(rows):
        if kind=='normal_turn':row['action'][3]=8
        if kind=='tiny_adjustment':row['action'][3]=3 if i%2 else 5
        if kind=='progress':row['pose']['x']=i*.1
        if kind=='goal_change':row['goal']['revision']=i
        if kind=='manual':row['owner']='manual-test'
        if kind=='pause':row['phase']=1
        if kind=='invalid':row['pose']['valid']=False
        if kind=='parking':row['goal']['x']=.4
    assert oscillation_recovery_cuts({'split':'train'},rows)==[]
