import copy
import numpy as np
import pytest
from valorant_lab.navigation.fit_audit import action_metrics,audit_execution,tiny_fit_gate
from valorant_lab.sequence.contract import NOOP


def test_zero_turn_does_not_hide_behind_forward_accuracy_or_prefix():
    y=np.tile(NOOP,(20,1));y[:18,0]=1;y[10:16,3]=8
    p=y.copy();p[:,3]=4;p[0,0]=2
    mask=np.ones(20,bool);mask[0]=False
    m=action_metrics(y,p,np.tile(NOOP,(20,1)),mask,np.ones(20,bool))
    assert m['all']['head_accuracy'][0]==1
    assert m['turn']['head_accuracy'][3]==0 and m['turn']['missed_zero']==6
    assert m['yaw_confusion'][8][4]==6 and not tiny_fit_gate(m)
    assert tiny_fit_gate(action_metrics(y,y,np.tile(NOOP,(20,1)),mask,np.ones(20,bool)))


def test_execution_audit_catches_wrong_actual_window_and_shifted_frame():
    actions=np.tile(NOOP,(2,1));actions[0,3]=8
    previous=np.stack([NOOP,actions[0]])
    data={'actions':actions,'previous_actions':previous,'frame_id':np.arange(2),'goal_revision':np.ones(2,int),
        'capture_time':np.array([1.,1.05]),'public_pose':np.array([[0,0,0,1,1],[0,0,12,1,1]])}
    actors=[]
    for i in range(2):
        actors.append({'frame':i,'goal_revision':1,'action':actions[i].tolist(),'actual_previous_action':previous[i].tolist(),
            'pose':dict(x=0,z=0,yaw=i*12,confidence=1,yaw_confidence=1,capture_time=1+i*.05,frame_id=i),
            'execution':{'schema':'navigation-lockstep-execution-v1','physics_hz':60,'episode_id':'e','from_tick':i*3,'to_tick':i*3+3,
                'ticks':[{'tick':i*3+j,'action':actions[i].tolist()} for j in range(3)]}})
    truth=[{'yaw':12,'action':actions[0].tolist()},{'yaw':12,'action':actions[1].tolist()}]
    assert audit_execution(data,actors,truth)['truth_yaw_error_degrees']['max']==0
    bad=copy.deepcopy(actors);bad[0]['execution']['ticks'][1]['action'][0]=1
    with pytest.raises(ValueError,match='Executed category'):audit_execution(data,bad,truth)
    bad=copy.deepcopy(actors);bad[1]['frame']=0
    with pytest.raises(ValueError,match='frame alignment'):audit_execution(data,bad,truth)
