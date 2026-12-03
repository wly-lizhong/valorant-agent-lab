"""Never supervise initial takeover reaction delay as a stalled expert action."""
import copy
import pytest
from valorant_lab.sequence.source_runtime import boundary
from valorant_lab.sequence.plan_training import targets_for_rows,PlanTrainConfig


def rows():
    result=[]
    for i in range(10):
        ticks=[dict(keys=[False]*7,requested_yaw=0.,requested_pitch=0.)
               for _ in range(boundary(i+1)-boundary(i))]
        if i in (7,8):ticks[0]['requested_yaw']=.14
        result.append(dict(index=i,episode='e',control_generation=1 if i<3 else 2,
                           role='replay_context' if i<3 else 'human_correction',ticks=ticks))
    return result


def test_only_takeover_initial_idle_is_context_and_raw_labels_are_preserved():
    from valorant_lab.sequence.plan_training import handoff_idle_labels
    r=rows();labels=targets_for_rows(r);original=copy.deepcopy(labels)
    kept,count=handoff_idle_labels(r,labels,enabled=True)
    assert count==3 and kept[:6]==[None]*6
    assert kept[6]==labels[6] and kept[6]['requested_angles'][0]==.14
    assert kept[8]==labels[8] and kept[8]['requested_angles']==[0.,0.]
    assert labels==original and r==rows()
    unchanged,n=handoff_idle_labels(r,labels,enabled=False)
    assert unchanged==original and n==0
    assert PlanTrainConfig().handoff_idle_context is False
    PlanTrainConfig(handoff_idle_context=True).validate()
    with pytest.raises(ValueError):PlanTrainConfig(handoff_idle_context=1).validate()


def test_first_actual_action_including_cancelled_mouse_motion_stops_idle_mask():
    from valorant_lab.sequence.plan_training import handoff_idle_labels
    r=rows();r[3]['ticks'][0]['keys'][0]=True
    labels=targets_for_rows(r)
    assert handoff_idle_labels(r,labels,enabled=True)==(labels,0)
    r=rows();r[5]['ticks'][0]['requested_yaw']=.3;r[5]['ticks'][1]['requested_yaw']=-.3
    labels=targets_for_rows(r);kept,n=handoff_idle_labels(r,labels,enabled=True)
    assert n==1 and kept[4]==labels[4] and kept[4]['requested_angles']==[0.,0.]


def test_no_action_unknown_targets_and_noncorrections_fail_closed():
    from valorant_lab.sequence.plan_training import handoff_idle_labels
    cases=[]
    r=rows()
    for row in r:
        for tick in row['ticks']:tick['requested_yaw']=0.
    cases.append(r)
    r=rows()
    for row in r:row['role']='human';row['control_generation']=1
    cases.append(r)
    r=rows();r[5]['control_generation']=3;cases.append(r)
    for r in cases:
        labels=targets_for_rows(r);assert handoff_idle_labels(r,labels,enabled=True)==(labels,0)
    r=rows();labels=targets_for_rows(r);labels[3]['angle_mask'][0]=False
    assert handoff_idle_labels(r,labels,enabled=True)==(labels,0)


def test_masked_reaction_keeps_real_recurrent_history_and_first_action_gradient():
    import numpy as np
    torch=pytest.importorskip('torch')
    from test_plan_learning_torch import FakeSource
    from valorant_lab.sequence.plan_model import PlanPolicy
    from valorant_lab.sequence.plan_training import handoff_idle_labels,sequence_chunk,has_supervision
    r=rows();labels,_=handoff_idle_labels(r,targets_for_rows(r),enabled=True)
    images=np.stack([np.full((8,8,3),i+1,np.uint8) for i in range(len(r))])
    model=PlanPolicy(FakeSource())
    loss,state,count=sequence_chunk(model,dict(frames=images,labels=labels,roles=[x['role'] for x in r],reset=True))
    assert count==3==sum(has_supervision(x) for x in labels) and loss.requires_grad
    loss.backward();assert model.residual.weight.grad.abs().sum()>0
    expected=None
    with torch.no_grad():
        for image in images:_,expected=model(torch.from_numpy(image.copy()).permute(2,0,1)[None],expected)
    # CPU grad/no-grad kernels differed by <=2.4e-7 in the recorded probe.
    # A reset instead of carried history differed by >0.2 on the same fixtures.
    for a,b in zip(state,expected):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=3e-7)
    with torch.no_grad():
        _,reset=model(torch.from_numpy(images[-1].copy()).permute(2,0,1)[None],None)
    assert not torch.allclose(state[0],reset[0],rtol=1e-6,atol=3e-7)
