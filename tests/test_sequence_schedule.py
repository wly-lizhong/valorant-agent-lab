"""A late LR schedule must preserve the early prefix and exact bounded resume."""
import copy, dataclasses
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
from test_sequence_policy import model
from test_takeover_dataset import record
from valorant_lab.scenario import load_scenario
from valorant_lab.sequence.data import build_shards
from valorant_lab.sequence.training import TrainConfig,learning_rate_multiplier

def test_schedule_boundaries_and_limits():
    c=TrainConfig(max_updates=1408,lr_decay_start=704,lr_final_multiplier=.1);c.validate()
    assert learning_rate_multiplier(c,0)==learning_rate_multiplier(c,703)==1
    assert .1<learning_rate_multiplier(c,704)<1
    assert learning_rate_multiplier(c,1407)==pytest.approx(.1)
    assert learning_rate_multiplier(c,1408)==pytest.approx(.1)
    values=[learning_rate_multiplier(c,i) for i in range(1408)]
    assert all(a>=b for a,b in zip(values,values[1:]))
    assert learning_rate_multiplier(TrainConfig(),100)==1
    for kw in ({'lr_decay_start':-1},{'lr_decay_start':True},{'lr_decay_start':64},
               {'lr_final_multiplier':.5},{'lr_final_multiplier':0},
               {'lr_final_multiplier':float('nan')},{'lr_final_multiplier':2}):
        with pytest.raises(ValueError):TrainConfig(**kw).validate()

@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA resume'))])
def test_decay_common_prefix_resume_and_old_model_preservation(tmp_path,model,monkeypatch,device):
    from valorant_lab.sequence import training
    config=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');config.update(width=64,height=64)
    record(tmp_path/'raw',config,seed=42,human_steps=12);record(tmp_path/'raw',config,seed=43,human_steps=9)
    build_shards([tmp_path/'raw'],tmp_path/'data')
    monkeypatch.setattr(training,'initialized_policy',lambda *a,**kw:(copy.deepcopy(model),{'fixture':True}))
    base=TrainConfig(batch_size=2,chunk_length=4,max_updates=6,max_epochs=4,max_expert_frames=100,checkpoint_interval=1)
    cfg=dataclasses.replace(base,lr_decay_start=2,lr_final_multiplier=.1)
    plain=training.train(tmp_path/'data',tmp_path,tmp_path/'plain',base,device=device,stop_after_updates=2)
    paused=training.train(tmp_path/'data',tmp_path,tmp_path/'resumed',cfg,device=device,stop_after_updates=2)
    prior=tmp_path/'resumed'/paused['checkpoint']['file'];old_bytes=prior.read_bytes()
    a=torch.load(tmp_path/'plain'/plain['checkpoint']['file'],weights_only=True)
    b=torch.load(prior,weights_only=True)
    for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
    whole=training.train(tmp_path/'data',tmp_path,tmp_path/'whole',cfg,device=device)
    resumed=training.train(tmp_path/'data',tmp_path,tmp_path/'resumed',cfg,device=device,resume=prior)
    assert resumed['deadline']==paused['deadline'] and resumed['updates']==6 and resumed['lr_multiplier']==pytest.approx(.1)
    assert prior.read_bytes()==old_bytes
    a=torch.load(tmp_path/'whole'/whole['checkpoint']['file'],weights_only=True)
    b=torch.load(tmp_path/'resumed'/resumed['checkpoint']['file'],weights_only=True)
    for name in a['model']:torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
    with pytest.raises(ValueError):training.train(tmp_path/'data',tmp_path,tmp_path/'resumed',dataclasses.replace(cfg,lr_final_multiplier=.2),device=device,resume=prior)
