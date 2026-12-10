"""Short expert suffixes must not dominate updates or invalidate resume."""
import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from valorant_lab.sequence.accumulation import ExpertGradientAccumulator
from valorant_lab.sequence import training
from test_sequence_retention import TinyPolicy


def test_unequal_fragments_equal_the_combined_expert_mean():
    torch.manual_seed(32)
    model=torch.nn.Linear(2,2,dtype=torch.float64);expected=copy.deepcopy(model)
    x=torch.randn(72,2,dtype=torch.float64);y=torch.randint(0,2,(72,))
    acc=ExpertGradientAccumulator(64)
    acc.backward(torch.nn.functional.cross_entropy(model(x[:4]),y[:4]),4)
    assert not acc.ready and acc.frames==4
    acc.backward(torch.nn.functional.cross_entropy(model(x[4:]),y[4:]),68)
    assert acc.ready
    value,count,chunks=acc.normalize(model.parameters())
    loss=torch.nn.functional.cross_entropy(expected(x),y);loss.backward()
    assert count==72 and chunks==2
    assert value==pytest.approx(float(loss.detach()),abs=1e-12)
    for a,b in zip(model.parameters(),expected.parameters()):
        torch.testing.assert_close(a.grad,b.grad,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('bad',[True,-1,2049,1.5])
def test_accumulation_configuration_is_bounded(bad):
    with pytest.raises(ValueError):training.TrainConfig(min_expert_frames_per_update=bad).validate()


@pytest.fixture
def small_run(tmp_path,monkeypatch):
    from test_takeover_dataset import record
    from valorant_lab.scenario import load_scenario
    from valorant_lab.dataset import sha256
    from valorant_lab.sequence.data import build_shards
    torch.manual_seed(14);torch.set_num_threads(1);initial=TinyPolicy()
    cfg=training.TrainConfig(chunk_length=4,batch_size=1,max_updates=4,max_epochs=3,
        max_expert_frames=17,max_seconds=60,checkpoint_interval=1,
        min_expert_frames_per_update=6)
    parent=tmp_path/'parent.pt';parent.write_bytes(b'parent must remain immutable');identity=sha256(parent)
    monkeypatch.setattr(training,'load_policy',lambda *a:(copy.deepcopy(initial),dict(
        config=dataclasses.asdict(cfg),frozen_identity='fixture',progress={'updates':713})))
    class Cache:
        def __init__(self,directory,data,model):self.manifest={'identity_sha256':data.manifest['identity_sha256']}
        def chunk(self,item):return item['frames'].astype(np.float32).mean(axis=(1,2,3))[:,None]/255
    monkeypatch.setattr(training,'FeatureCache',Cache)
    c=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');c.update(width=64,height=64)
    record(tmp_path/'raw',c,seed=42,human_steps=9)
    build_shards([tmp_path/'raw'],tmp_path/'data')
    common=dict(features='fixture',parent_checkpoint=parent,parent_sha256=identity)
    return cfg,common,parent,identity


def test_partial_expert_chunks_resume_exactly_and_respect_budgets(tmp_path,small_run):
    from valorant_lab.dataset import sha256
    cfg,common,parent,identity=small_run
    full=training.train(tmp_path/'data','unused',tmp_path/'full',cfg,**common)
    pause=training.train(tmp_path/'data','unused',tmp_path/'split',cfg,stop_after_updates=1,**common)
    checkpoint=tmp_path/'split'/pause['checkpoint']['file'];before=sha256(checkpoint)
    resumed=training.train(tmp_path/'data','unused',tmp_path/'split',cfg,resume=checkpoint,**common)
    assert pause['updates']==1 and pause['expert_frames']==7 and pause['context_frames']==5
    assert pause['pending_expert_frames']==0
    assert full['updates']==resumed['updates']==4
    assert full['expert_frames']==resumed['expert_frames']==17
    assert resumed['deadline']==pause['deadline']
    assert sha256(checkpoint)==before and sha256(parent)==identity
    a=torch.load(tmp_path/'full'/full['checkpoint']['file'],weights_only=True)
    b=torch.load(tmp_path/'split'/resumed['checkpoint']['file'],weights_only=True)
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    for key in ('epoch','offset','episode','expert_frames','context_frames'):
        assert full[key]==resumed[key]
    for key,state in a['optimizer']['state'].items():
        for name,v in state.items():torch.testing.assert_close(v,b['optimizer']['state'][key][name],rtol=0,atol=0)
    with pytest.raises(ValueError,match='Resume inputs'):
        training.train(tmp_path/'data','unused',tmp_path/'split',dataclasses.replace(cfg,min_expert_frames_per_update=7),resume=checkpoint,**common)


def test_epoch_end_flushes_a_short_tail_without_losing_labels(tmp_path,small_run):
    cfg,common,_,_=small_run
    cfg=dataclasses.replace(cfg,max_epochs=1,max_expert_frames=100,max_updates=10)
    result=training.train(tmp_path/'data','unused',tmp_path/'whole',cfg,**common)
    assert result['updates']==2 and result['expert_frames']==9 and result['context_frames']==5
    assert result['last_update_expert_frames']==2 and result['pending_expert_frames']==0
    assert result['accumulation_flush_reason']=='epoch_boundary'


def test_deadline_flushes_consumed_gradients_without_reading_more(tmp_path,small_run,monkeypatch):
    cfg,common,_,_=small_run;clock=[100.]
    monkeypatch.setattr(training,'time',SimpleNamespace(time=lambda:clock[0],perf_counter=time.perf_counter))
    writer=training.write_json
    def write(path,value):
        writer(path,value)
        if Path(path).name=='status.json' and value.get('pending_expert_frames')==3:
            clock[0]=200.
    monkeypatch.setattr(training,'write_json',write)
    result=training.train(tmp_path/'data','unused',tmp_path/'limited',cfg,**common)
    assert result['status']=='time_limit' and result['updates']==1
    assert result['expert_frames']==3 and result['pending_expert_frames']==0
    assert result['accumulation_flush_reason']=='graceful_stop'


def test_nonfinite_loss_and_prefix_count_cannot_enter_accumulator():
    a=ExpertGradientAccumulator(4);p=torch.nn.Parameter(torch.tensor(1.))
    with pytest.raises(ValueError):a.backward(p*float('nan'),1)
    with pytest.raises(ValueError):a.backward(p,0)
    assert a.frames==0 and p.grad is None
