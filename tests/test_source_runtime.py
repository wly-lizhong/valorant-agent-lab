import math
import numpy as np
import pytest
from valorant_lab.sequence.source_runtime import SourceDecoder,OrderedMemory,SourceAction,X,Y,DEGREES_PER_UNIT,boundary,projection

def probabilities():
    p=np.zeros(52);p[13+11]=1;p[36+7]=1;return p

def test_schedule_and_small_angles():
    assert [boundary(i+1)-boundary(i) for i in range(4)]==[3,4,4,4]
    assert boundary(16)==60
    p=probabilities();p[24]=0;p[25]=1;p[43]=0;p[44]=1
    action=SourceDecoder().decode(p);c=action.command(epoch=1,decision=0,observation=0,episode="test")
    assert math.isclose(c['yaw'],math.degrees(.00192));assert c['pitch']==-c['yaw']

def test_source_classes_preserved_but_runtime_x_clamped():
    angles=[]
    for i in (20,21,22):
        p=probabilities();p[24]=0;p[13+i]=1;a=SourceDecoder().decode(p)
        assert a.x_index==i;angles.append(a.command(epoch=1,decision=0,observation=0,episode="test")['yaw'])
    assert len(set(angles))==1

def test_mask_and_no_hidden_script_in_network_only():
    p=probabilities();p[:13]=1;p[:4]=0;p[4]=p[10]=p[11]=0
    decoder=SourceDecoder('network_only')
    for _ in range(200):
        a=decoder.decode(p)
        assert not any(a.buttons);assert not a.resets;assert not a.overrides
        assert a.key_predictions[5:10]==(True,)*5

def test_epoch_cannot_commit_stale_state_or_overlap():
    m=OrderedMemory();ticket,_=m.begin(0)
    with pytest.raises(ValueError):m.begin(1)
    m.reset();assert not m.commit(ticket,'bad');assert m.state is None
    ticket,_=m.begin(0);assert m.commit(ticket,'good')
    with pytest.raises(ValueError):m.begin(0)

def test_projection_known_angle_and_no_low_resolution_upsample():
    raw=np.zeros((360,640,3),np.uint8);raw[:,320]=255
    out,meta=projection(raw);assert out.shape==(150,280,3)
    assert abs(np.argmax(out[75,:,0])-140)<=1
    left,top,right,bottom=meta['crop_box']
    focal=640/(2*math.tan(math.radians(103)/2))
    assert math.isclose((right-left)/2/focal,824/1024)
    assert math.isclose((bottom-top)/2/focal,498/1024)
    with pytest.raises(ValueError):projection(np.zeros((144,256,3),np.uint8))

def test_separate_random_streams():
    p=probabilities();p[:13]=.35
    first,second=SourceDecoder(seed=1),SourceDecoder(seed=2)
    reference=SourceDecoder(seed=1)
    for _ in range(100):
        second.decode(p)
        assert first.decode(p)==reference.decode(p)


def test_control_gate_counts_rpc_success_without_actual_execution():
    from valorant_lab.sequence.source_runtime import control_execution_audit
    rows=[dict(decision=i,phase='healthy',receipt={'disposition':'accepted' if i!=4 else 'late'}) for i in [0,1,3,4]]
    events=[dict(decision=0,requested_yaw=.11,keys=[True],wall=1.),
            dict(decision=3,requested_yaw=.05,keys=[True],wall=2.)]
    audit=control_execution_audit(rows,events,.11)
    assert audit['accepted_not_executed']==[1]
    assert audit['partial_angle_decisions']==[3]
    assert audit['healthy_skipped_windows']==1
    assert audit['healthy_late']==1
    assert audit['miss_rate']==4/5
