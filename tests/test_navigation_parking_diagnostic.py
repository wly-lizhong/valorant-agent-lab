import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest


def test_probe_changes_only_public_inside_goal_action_not_recurrent_state():
    spec=importlib.util.spec_from_file_location('parking_probe',Path(__file__).parents[1]/'scripts/navigation_parking_diagnostic.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    from valorant_lab.navigation.observation import NOOP
    class Fake:
        def __call__(self,*args,**kwargs):
            assert kwargs.get('state')==('actual','history')
            return SimpleNamespace(logits=['untouched'],state=('updated','actual'),actions=torch.tensor([[[1,0,0,8,4,0,0,0],[1,0,0,8,4,0,0,0]]]))
    with pytest.raises(ValueError,match='scoring radius'):m.ParkingComponentProbe(Fake(),.8)
    p=m.ParkingComponentProbe(Fake(),.5);g=torch.zeros(1,2,16);g[...,13]=.8;g[0,:,2]=torch.tensor([.3,.6])/25
    out=p(None,None,g,None,None,state=('actual','history'))
    assert out.actions[0,0].tolist()==list(NOOP) and out.actions[0,1].tolist()==[1,0,0,8,4,0,0,0]
    assert out.state==('updated','actual') and out.logits==['untouched']
    assert p.diagnostic_only
    with pytest.raises(ValueError,match='not a training'):p(None,None,g,None,None,labels=torch.zeros(1))
