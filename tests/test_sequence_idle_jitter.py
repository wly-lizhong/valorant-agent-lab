"""Actual pre-action frames/labels survive bounded initial idle cropping."""
import json,copy,dataclasses
from pathlib import Path
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from test_sequence_policy import model
from test_takeover_dataset import record
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.batching import initial_idle_limits,stream_items,advance_streams
from valorant_lab.sequence.data import SequenceDataset,build_shards
from valorant_lab.sequence.training import TrainConfig
from valorant_lab.scenario import load_scenario
from valorant_lab.dataset import EpisodeWriter


def test_only_leading_full_expert_noops_are_eligible():
    class Data:
        episodes=[{'split':'train'}]*4
        def arrays(self,i):
            actions=np.tile(NOOP,(6,1));actions[3:,0]=1
            expert=np.ones(6,bool);valid=expert.copy()
            if i==1:expert[:2]=False
            if i==2:actions[:]=NOOP
            if i==3:valid[1]=False
            return dict(actions=actions,expert=expert,valid=valid)
    d=Data();assert initial_idle_limits(d,10)==[3,0,0,0];assert initial_idle_limits(d,2)==[2,0,0,0]
    d.episodes=[{'split':'dev'}]
    with pytest.raises(ValueError):initial_idle_limits(d,10)


def test_idle_cursors_keep_chronology_reset_and_resume():
    class Data:
        episodes=[{'steps':11},{'steps':6},{'steps':9}]
        def chunk(self,index,start,length):
            end=min(start+length,self.episodes[index]['steps'])
            return {'index':index,'start':start,'end':end,'episode_end':end==self.episodes[index]['steps'],
                'reset':np.zeros(length,bool),'source_frame_ids':list(range(start,end))}
    def run(progress):
        seen=[]
        while progress['epoch']<2:
            items=stream_items(Data(),progress,batch_size=2,length=4,idle_limits=[3,0,2],seed=901)
            for item in items:
                if item is not None:seen.append((progress['epoch'],item['index'],item['start'],item['source_frame_ids'],bool(item['reset'][0])))
            advance_streams(Data(),progress,items);progress=json.loads(json.dumps(progress))
        return seen,progress
    assert run({'epoch':0})==run({'epoch':0})
    seen,_=run({'epoch':0})
    for epoch in (0,1):
        for index,limit in enumerate((3,0,2)):
            chunks=[r for r in seen if r[:2]==(epoch,index)]
            assert 0<=chunks[0][2]<=limit and chunks[0][4]
            assert all(not r[4] for r in chunks[1:])
            ids=sum([r[3] for r in chunks],[]);assert ids==list(range(ids[0],Data.episodes[index]['steps']))


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required'))])
def test_jitter_real_frame_alignment_and_resume(tmp_path,model,monkeypatch,device):
    from valorant_lab.sequence import training
    c=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');c.update(width=64,height=64)
    for seed,n in ((42,7),(43,11),(44,9)):
        writer=EpisodeWriter(tmp_path/'raw',c,seed,chunk_size=4)
        for step in range(n):
            action=np.asarray(NOOP).copy()
            if step>=3:action[0]=1
            writer.append(np.full((64,64,3),50+step,np.uint8),action,before={},after={},timing={})
        writer.finish({'is_success':True,'termination_reason':'success'},accepted=True)
    record(tmp_path/'raw',c,seed=45,human_steps=8)
    build_shards([tmp_path/'raw'],tmp_path/'data');d=SequenceDataset(tmp_path/'data')
    limits=initial_idle_limits(d,10);assert sorted(limits)==[0,3,3,3]
    # Actual augmentation preserves each source frame/action/previous-action tuple.
    progress={'epoch':0};items=stream_items(d,progress,batch_size=4,length=4,idle_limits=limits,seed=901)
    assert any(cursor['offset']>0 for cursor in progress['streams'])
    for row,item in enumerate(items):
        cursor=progress['streams'][row];expected=d.chunk(cursor['episode'],cursor['offset'],4)
        for k in ('frames','actions','previous_actions','valid','expert'):np.testing.assert_array_equal(item[k],expected[k])
        assert item['reset'][0]
    monkeypatch.setattr(training,'initialized_policy',lambda *a,**kw:(copy.deepcopy(model),{'fixture':True}))
    cfg=TrainConfig(batch_size=2,chunk_length=4,initial_idle_jitter=10,max_updates=4,max_epochs=3,max_expert_frames=24,checkpoint_interval=1)
    whole=training.train(tmp_path/'data',tmp_path,tmp_path/'whole',cfg,device=device)
    pause=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,stop_after_updates=2)
    old=tmp_path/'split'/pause['checkpoint']['file'];before=old.read_bytes()
    resumed=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,resume=old)
    assert old.read_bytes()==before and resumed['deadline']==pause['deadline'] and resumed['expert_frames']<=24
    assert whole['initial_idle_frames_skipped']==resumed['initial_idle_frames_skipped']
    assert whole['initial_idle_episodes_cropped']==resumed['initial_idle_episodes_cropped']
    a=torch.load(tmp_path/'whole'/whole['checkpoint']['file'],weights_only=True);b=torch.load(tmp_path/'split'/resumed['checkpoint']['file'],weights_only=True)
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    with pytest.raises(ValueError):training.train(tmp_path/'data',tmp_path,tmp_path/'split',dataclasses.replace(cfg,initial_idle_jitter=0),device=device,resume=old)


def test_jitter_config_bounds():
    for n in (-1,21,1.5,True):
        with pytest.raises(ValueError):TrainConfig(initial_idle_jitter=n).validate()
    TrainConfig(initial_idle_jitter=10).validate()
