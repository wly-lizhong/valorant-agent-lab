import numpy as np
import pytest
from valorant_lab.sequence.window_delay import WindowDelay
from valorant_lab.sequence.contract import NOOP


def test_delay_is_per_environment_causal_and_reset_discards_old_actions():
    delay=WindowDelay(1)
    for s in (5,2):delay.reset(s)
    move=np.array(NOOP);move[0]=1
    fire=np.array(NOOP);fire[6]=1
    a,source=delay.submit(5,0,move)
    assert a.tolist()==list(NOOP) and source is None
    delay.submit(2,0,fire)
    move[0]=2  # No alias to queued prediction.
    a,source=delay.submit(5,1,NOOP)
    assert a[0]==1 and source==0
    a,source=delay.submit(2,1,NOOP)
    assert a[6]==1 and source==0
    delay.reset(2)
    a,source=delay.submit(2,0,NOOP)
    assert a.tolist()==list(NOOP) and source is None
    a,source=delay.submit(5,2,NOOP)
    assert a.tolist()==list(NOOP) and source==1


def test_default_has_no_delay_and_invalid_submissions_do_not_advance():
    delay=WindowDelay();delay.reset(0)
    for bad in ([-1]*8,[1.]*8,[0]*7):
        with pytest.raises(ValueError):delay.submit(0,0,bad)
    a,source=delay.submit(0,0,NOOP)
    assert a.tolist()==list(NOOP) and source==0
    with pytest.raises(ValueError):delay.submit(0,0,NOOP)
    with pytest.raises(ValueError):delay.submit(1,0,NOOP)
    with pytest.raises(ValueError):WindowDelay(True)
    with pytest.raises(ValueError):WindowDelay(2)


def test_inference_acknowledges_executed_window_not_pending_prediction():
    from valorant_lab.sequence.serial_inference import SerialInferenceActor
    class Policy:
        def __init__(self):self.previous={};self.last={}
        def reset(self,s):self.previous[s]=list(NOOP)
        def act(self,slots,frames):
            assert len(slots)==1
            a=list(NOOP);a[0]=1 if self.previous[slots[0]][0]==0 else 2
            return np.array([a]),[[]]
        def acknowledge(self,s,a):self.previous[s]=list(a)
    policy=Policy();actor=SerialInferenceActor(policy);delay=WindowDelay(1)
    for s in (0,1):actor.reset(s);delay.reset(s)
    proposals,_=actor.act([0,1],[None,None])
    for s,p in zip((0,1),proposals):
        actual,_=delay.submit(s,0,p);actor.acknowledge(s,actual)
    assert policy.previous[0]==policy.previous[1]==list(NOOP)
    proposals,_=actor.act([1,0],[None,None])
    assert proposals[:,0].tolist()==[1,1]


@pytest.mark.parametrize('options', [
    {'action_delay_windows':True}, {'action_delay_windows':2},
    {'action_delay_windows':1}, {'combat_readout_kind':'aim'},
    {'combat_readout_kind':'unknown'}, {'share_visual':True},
    {'combat_readout':'head','combat_readout_sha256':'a','corrections':True,'action_delay_windows':1},
    {'combat_readout':'head','combat_readout_sha256':'a','share_visual':True,'workers':2},
])
def test_invalid_modes_rejected_before_loading_models_or_creating_output(tmp_path,options):
    from valorant_lab.sequence.coverage_evaluation import run_panel
    output=tmp_path/'unused'
    with pytest.raises(ValueError):run_panel({'cases':[]},root=tmp_path,output=output,**options)
    assert not output.exists()
