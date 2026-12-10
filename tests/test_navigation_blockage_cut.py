import pytest
from valorant_lab.navigation.direct_correction import recoverable_stall_cuts


def trace():
    return [dict(action=[1,0,0,4,4,0,0,0],phase=2,
        pose=dict(valid=True,x=.001*i,z=0.,yaw=0.),
        goal=dict(x=3.,z=0.,revision=0)) for i in range(24)]


def test_blockage_cut_keeps_actual_prefix_and_earliest_noop_semantics():
    rows=trace()
    assert recoverable_stall_cuts({'split':'train'},rows)==[('blocked-motion',20)]
    for row in rows:row['action'][0]=0
    assert recoverable_stall_cuts({'split':'train'},rows)==[('premature-stop',10)]
    with pytest.raises(ValueError):recoverable_stall_cuts({'split':'dev'},rows)


@pytest.mark.parametrize('kind',['turning','progress','goal','handoff','invalid','parking'])
def test_normal_turning_progress_handoff_and_parking_are_not_blockage(kind):
    rows=trace()
    for i,row in enumerate(rows):
        if kind=='turning':row['action']=[0,0,0,8,4,0,0,0]
        if kind=='progress':row['pose']['x']=i*.1
        if kind=='goal':row['goal']['revision']=i
        if kind=='handoff':row['phase']=1
        if kind=='invalid':row['pose']['valid']=False
        if kind=='parking':row['goal']['x']=.3
    assert recoverable_stall_cuts({'split':'train'},rows)==[]


@pytest.mark.parametrize('noop',[False,True])
@pytest.mark.parametrize('boundary',['goal','handoff'])
def test_cut_frame_cannot_cross_control_or_goal_boundary(noop,boundary):
    rows=trace()[:11 if noop else 21]
    if noop:
        for row in rows:row['action'][0]=0
    if boundary=='goal':rows[-1]['goal']['revision']=1
    else:rows[-1]['phase']=1
    assert recoverable_stall_cuts({'split':'train'},rows)==[]
