import numpy as np
import pytest
from valorant_lab.sequence.source_plan import (AXES,LIMITS,derive_plan,encode_angle,decode_angle,
    soft_angle,decode_adjacent_soft,PlanDecoder,supervised_pair,command_from_label)
from valorant_lab.sequence.source_runtime import SourceDecoder,boundary


def row(index=1,role='human'):
    return dict(index=index,role=role,episode='episode',control_generation=1,
        ticks=[dict(keys=[False]*7,requested_yaw=.037,requested_pitch=-.051)
               for _ in range(boundary(index+1)-boundary(index))])


def test_residual_represents_signed_micro_angles_and_normal_pitch_without_tail():
    for axis in (0,1):
        for value in [-LIMITS[axis],-.15,-.001,0,.001,.15,LIMITS[axis]]:
            index,r,valid=encode_angle(value,axis)
            assert valid and decode_angle(index,r,axis)==pytest.approx(value,abs=1e-12)
        assert not encode_angle(LIMITS[axis]+1,axis)[2]
    # No temporal error accumulator exists: zero remains exactly zero after a turn.
    encode_angle(.15,0);i,r,_=encode_angle(0,0);assert decode_angle(i,r,0)==0


def test_adjacent_soft_reference_rejects_averaging_opposite_modes():
    for axis in (0,1):
        assert decode_adjacent_soft(soft_angle(.15,axis),axis)==pytest.approx(.15)
    p=np.zeros(23);p[2]=p[20]=.5
    with pytest.raises(ValueError,match='Multimodal'):decode_adjacent_soft(p,0)


def test_plan_preserves_release_and_masks_padding_prefix_and_subtick():
    r=row(1)
    for tick in r['ticks'][:-1]:tick['keys'][6]=True
    label=derive_plan(r)
    assert [k[6] for k in label['keys']]==[True,True,True,False]
    r=row(0);label=derive_plan(r)
    assert label['valid']==[True,True,True,False] and not any(label['key_mask'][3])
    r['ticks'][0]['input_events']=[dict(kind='key',key=6,pressed=p) for p in (True,False)]
    assert not derive_plan(r)['key_mask'][0][6]
    r['role']='replay_context';label=derive_plan(r)
    assert not np.any(label['key_mask']) and not any(label['angle_mask'])


def test_forecast_alignment_and_handoff_generation():
    a,b=row(0),row(1);assert supervised_pair(a,b)
    b['control_generation']=2;assert not supervised_pair(a,b)
    b['control_generation']=1;b['role']='replay_context';assert not supervised_pair(a,b)
    f=dict(observation=0,epoch=1,episode='e')
    c=command_from_label(derive_plan(row(1)),f);assert (c['start'],c['end'])==(3,7)
    with pytest.raises(ValueError):command_from_label(derive_plan(row(2)),f)


def test_zero_initialized_motor_outputs_keep_original_decoded_actions():
    legacy=SourceDecoder('network_only',32);new=PlanDecoder(32);rng=np.random.default_rng(17)
    for i in range(64):
        p=rng.random(52);p[13:36]/=p[13:36].sum();p[36:51]/=p[36:51].sum()
        f=dict(observation=i,epoch=1,episode='e');a=legacy.decode(p);old=a.command(decision=i,observation=i,epoch=1,episode='e')
        c=new.decode(p,np.zeros(38),np.zeros((4,7)),f)
        assert c['yaw']==old['yaw'] and c['pitch']==old['pitch']
        assert all(tuple(k)==a.buttons for k,v in zip(c['keys'],c['valid']) if v)
        assert c['start']==boundary(i+1)
