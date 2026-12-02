"""Activation checkpointing preserves visual gradients, RNG and resumed updates."""
import copy
import dataclasses
from pathlib import Path
import pytest
torch = pytest.importorskip('torch')
from test_sequence_policy import model
from test_takeover_dataset import record
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.training import TrainConfig, sequence_chunk
from valorant_lab.sequence.data import build_shards
from valorant_lab.scenario import load_scenario


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required'))])
def test_visual_checkpoint_preserves_dropout_loss_gradients_and_rng(model,device):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    normal=copy.deepcopy(model).to(device)
    normal.set_visual_trainable(True)
    normal.vision=torch.nn.Sequential(normal.vision,torch.nn.Dropout2d(.2))
    normal.train(); checked=copy.deepcopy(normal);checked.checkpoint_visual=True
    torch.manual_seed(710)
    data={'frames':torch.randint(0,255,(2,5,3,64,64),dtype=torch.uint8,device=device),
          'actions':torch.tensor(NOOP,device=device).repeat(2,5,1),
          'previous_actions':torch.tensor(NOOP,device=device).repeat(2,5,1),
          'valid':torch.tensor([[1,1,1,1,1],[1,1,1,1,0]],dtype=torch.bool,device=device),
          'expert':torch.tensor([[0,0,1,1,1],[0,1,1,1,0]],dtype=torch.bool,device=device),
          'reset':torch.tensor([[1,0,0,0,0]]*2,dtype=torch.bool,device=device)}
    results=[]
    for current in (normal,checked):
        torch.manual_seed(711)
        loss,state,count=sequence_chunk(current,data)
        loss.backward()
        results.append((loss.detach(),[s.detach() for s in state],
            {k:p.grad.clone() for k,p in current.named_parameters() if p.grad is not None},torch.rand(8,device=device),count))
    a,b=results
    assert a[4]==b[4]==6
    torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
    for s,t in zip(a[1],b[1]):torch.testing.assert_close(s,t,rtol=0,atol=0)
    assert a[2].keys()==b[2].keys()
    # CUDA recomputation may change FP32 accumulation order by a few ulps.
    # Keep forward states/RNG exact and resume parameters bitwise identical;
    # only this cross-execution gradient comparison permits rounding noise.
    for k in a[2]:torch.testing.assert_close(a[2][k],b[2][k],
        rtol=2e-5 if device=='cuda' else 0,atol=1e-7 if device=='cuda' else 0)
    torch.testing.assert_close(a[3],b[3],rtol=0,atol=0)
    assert any(v.abs().max()>0 for k,v in b[2].items() if k.startswith('vision.'))


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required'))])
def test_visual_checkpoint_resume_and_original_model_preserved(tmp_path,model,monkeypatch,device):
    from valorant_lab.sequence import training
    c=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');c.update(width=64,height=64)
    for seed,n in ((42,3),(43,7),(44,4)):record(tmp_path/'raw',c,seed=seed,human_steps=n)
    build_shards([tmp_path/'raw'],tmp_path/'data')
    def initialized(*args,**kwargs):
        m=copy.deepcopy(model);m.set_visual_trainable(True);return m,{'fixture':True}
    monkeypatch.setattr(training,'initialized_policy',initialized)
    cfg=TrainConfig(batch_size=2,chunk_length=4,freeze_visual=False,checkpoint_visual=True,
        max_updates=4,max_epochs=3,max_expert_frames=24,checkpoint_interval=1)
    whole=training.train(tmp_path/'data',tmp_path,tmp_path/'whole',cfg,device=device)
    pause=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,stop_after_updates=2)
    old=tmp_path/'split'/pause['checkpoint']['file'];before=old.read_bytes()
    resumed=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,resume=old)
    assert old.read_bytes()==before and resumed['deadline']==pause['deadline'] and resumed['updates']<=4
    a=torch.load(tmp_path/'whole'/whole['checkpoint']['file'],weights_only=True)
    b=torch.load(tmp_path/'split'/resumed['checkpoint']['file'],weights_only=True)
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    loaded,_=training.load_policy(tmp_path/'whole'/whole['checkpoint']['file']);assert loaded.checkpoint_visual
    with pytest.raises(ValueError):training.train(tmp_path/'data',tmp_path,tmp_path/'split',dataclasses.replace(cfg,checkpoint_visual=False),device=device,resume=old)


def test_visual_checkpoint_configuration_is_explicit():
    assert not TrainConfig().checkpoint_visual
    for kwargs in ({'checkpoint_visual':True},{'checkpoint_visual':1,'freeze_visual':False}):
        with pytest.raises(ValueError):TrainConfig(**kwargs).validate()
    TrainConfig(freeze_visual=False,checkpoint_visual=True).validate()
