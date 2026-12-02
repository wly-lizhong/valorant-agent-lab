"""Chronology, prefix gradients, row isolation and bounded resume for B>1."""
import copy
import dataclasses
import json
from pathlib import Path
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from test_sequence_policy import model
from test_takeover_dataset import record
from valorant_lab.scenario import load_scenario
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.data import build_shards, SequenceDataset
from valorant_lab.sequence.training import sequence_chunk, TrainConfig
from valorant_lab.sequence.batching import stream_items, advance_streams, tensor_batch


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA parity'))])
@pytest.mark.parametrize('encoded',[False,True])
def test_eight_stream_transfer_keeps_context_padding_and_sources(device,encoded):
    from valorant_lab.sequence.training import tensor_chunk
    rng=np.random.default_rng(91)
    items=[]
    for i in range(8):
        items.append(None if i==3 else {'frames':rng.integers(0,255,(5,12,16,3),dtype=np.uint8),
            'actions':np.tile(NOOP,(5,1)), 'previous_actions':np.tile(NOOP,(5,1)),
            'valid':np.array([1,1,1,1,i%2],dtype=bool),'expert':np.array([0,0,1,1,1],dtype=bool),
            'reset':np.array([1,0,0,0,0],dtype=bool),'index':i})
    class Cache:
        def chunk(self,item): return np.full((5,112,10,18),item['index'],np.float32)
    cache=Cache() if encoded else None
    old=[];first=tensor_chunk(items[0],cache,device)
    for item in items:
        if item is None:
            row={k:torch.zeros_like(v) for k,v in first.items()}
            for key in ('actions','previous_actions'): row[key][:]=torch.tensor(NOOP,device=device)
        else:row=tensor_chunk(item,cache,device)
        old.append(row)
    before=copy.deepcopy(items);new=tensor_batch(items,cache,device)
    for key in first:
        assert torch.equal(new[key],torch.cat([row[key] for row in old]))
        assert new[key].is_contiguous()
    for x,y in zip(items,before):
        if x is not None:
            for k in ('frames','actions','expert','valid','reset'):assert np.array_equal(x[k],y[k])


def test_mixed_prefix_batch_matches_individual_losses_states_and_gradients(model):
    torch.manual_seed(91)
    data={'frames':torch.randn(4,5,112,10,18,requires_grad=True),
          'actions':torch.tensor(NOOP).repeat(4,5,1),
          'previous_actions':torch.tensor(NOOP).repeat(4,5,1),
          'valid':torch.tensor([[1,1,1,1,1],[1,1,1,1,0],[1,1,1,1,1],[0,0,0,0,0]],dtype=torch.bool),
          'expert':torch.tensor([[0,0,1,1,1],[0,0,1,1,0],[0,1,1,1,1],[0,0,0,0,0]],dtype=torch.bool),
          'reset':torch.tensor([[1,0,0,0,0]]*4,dtype=torch.bool)}
    data['actions'][0,:,0]=1; data['actions'][1,:,6]=1
    batched=copy.deepcopy(model); loss,state,count=sequence_chunk(batched,data,encoded=True)
    assert count==9
    loss.backward(); grads={k:p.grad.clone() for k,p in batched.named_parameters() if p.grad is not None}
    assert data['frames'].grad[0,:2].abs().sum()==0
    assert data['frames'].grad[1,:2].abs().sum()==0
    assert data['frames'].grad[2,:1].abs().sum()==0
    assert data['frames'].grad[3].abs().sum()==0
    assert data['frames'].grad[0,2:].abs().sum()>0
    independent=copy.deepcopy(model); weighted=[]
    for row in range(4):
        one={k:v[row:row+1].detach().clone() for k,v in data.items()}
        part,after,n=sequence_chunk(independent,one,encoded=True)
        for h in range(2):torch.testing.assert_close(state[h][row:row+1],after[h],rtol=2e-5,atol=1e-6)
        if part is not None:weighted.append(part*n/count)
    expected=sum(weighted); torch.testing.assert_close(loss,expected,rtol=2e-5,atol=1e-6)
    expected.backward()
    for k,p in independent.named_parameters():
        if p.grad is not None:torch.testing.assert_close(grads[k],p.grad,rtol=2e-4,atol=2e-6)


def test_stream_cursor_visits_each_frame_once_per_epoch_and_survives_json():
    class Data:
        episodes=[{'steps':3},{'steps':9},{'steps':2},{'steps':6},{'steps':1}]
        def chunk(self,index,start,length):
            end=min(start+length,self.episodes[index]['steps'])
            return {'index':index,'start':start,'end':end,'episode_end':end==self.episodes[index]['steps']}
    d=Data();progress={'epoch':0};visits=[];saw_inactive=False
    while progress['epoch']<1:
        items=stream_items(d,progress,batch_size=3,length=2)
        for item in items:
            if item is None:saw_inactive=True;continue
            visits.extend((item['index'],n) for n in range(item['start'],item['end']))
        advance_streams(d,progress,items)
        progress=json.loads(json.dumps(progress))
    assert sorted(visits)==[(i,n) for i,e in enumerate(d.episodes) for n in range(e['steps'])]
    assert saw_inactive and all(x is None for x in progress['streams'])
    first=stream_items(d,progress,batch_size=3,length=2)
    assert [(x['index'],x['start']) for x in first]==[(0,0),(1,0),(2,0)]


def test_replacing_one_stream_resets_only_that_rows_memory(model):
    torch.manual_seed(4)
    frames=torch.randn(2,3,112,10,18);previous=torch.tensor(NOOP).repeat(2,3,1)
    with torch.no_grad():
        warm=model(frames,previous,encoded=True)
        reset=torch.tensor([[True],[False]])
        mixed=model(frames[:,:1],previous[:,:1],state=warm.state,reset=reset,encoded=True)
        fresh=model(frames[:1,:1],previous[:1,:1],encoded=True)
        continued=model(frames[1:,:1],previous[1:,:1],state=tuple(s[1:] for s in warm.state),encoded=True)
    for h in range(2):
        torch.testing.assert_close(mixed.state[h][:1],fresh.state[h],rtol=2e-5,atol=1e-6)
        torch.testing.assert_close(mixed.state[h][1:],continued.state[h],rtol=2e-5,atol=1e-6)


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA resume requires GPU'))])
def test_batch_resume_preserves_all_streams_budget_and_old_model(tmp_path,model,monkeypatch,device):
    from valorant_lab.sequence import training
    c=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');c.update(width=64,height=64)
    for seed,n in ((42,3),(43,9),(44,6),(45,2)):
        record(tmp_path/'raw',c,seed=seed,human_steps=n)
    build_shards([tmp_path/'raw'],tmp_path/'data')
    monkeypatch.setattr(training,'initialized_policy',lambda *a,**kw:(copy.deepcopy(model),{'fixture':True}))
    cfg=TrainConfig(batch_size=3,chunk_length=4,max_updates=5,max_epochs=3,max_expert_frames=27,checkpoint_interval=1,objective='balanced_events')
    whole=training.train(tmp_path/'data',tmp_path,tmp_path/'whole',cfg,device=device)
    pause=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,stop_after_updates=2)
    old=tmp_path/'split'/pause['checkpoint']['file'];before=old.read_bytes()
    resumed=training.train(tmp_path/'data',tmp_path,tmp_path/'split',cfg,device=device,resume=old)
    assert resumed['deadline']==pause['deadline'] and resumed['expert_frames']<=27 and resumed['updates']<=5
    assert old.read_bytes()==before
    for key in ('expert_frames','context_frames','updates','streams','next_episode','epoch'):
        assert whole[key]==resumed[key]
    a=torch.load(tmp_path/'whole'/whole['checkpoint']['file'],weights_only=True)
    b=torch.load(tmp_path/'split'/resumed['checkpoint']['file'],weights_only=True)
    for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    # Old configs remain loadable for inference; changed resume configs are refused.
    a['config'].pop('batch_size');torch.save(a,tmp_path/'old.pt')
    loaded,_=training.load_policy(tmp_path/'old.pt');assert loaded is not None
    with pytest.raises(ValueError):training.train(tmp_path/'data',tmp_path,tmp_path/'split',dataclasses.replace(cfg,batch_size=2),device=device,resume=old)
    with pytest.raises(FileExistsError):training.train(tmp_path/'data',tmp_path,tmp_path/'whole',cfg,device=device)


def test_inactive_tensor_row_and_replacement_reset(tmp_path):
    c=load_scenario(Path(__file__).parents[1]/'configs/lotus_movement_combat.json');c.update(width=64,height=64)
    record(tmp_path/'raw',c,human_steps=3);build_shards([tmp_path/'raw'],tmp_path/'data');data=SequenceDataset(tmp_path/'data')
    item=data.chunk(0,0,4);b=tensor_batch([item,None],None,'cpu')
    assert b['reset'][0,0] and not b['reset'][1].any()
    assert not b['expert'][1].any() and not b['valid'][1].any()
    assert torch.equal(b['previous_actions'][1],torch.tensor(NOOP).repeat(4,1))
    for bad in (0,17,2.5,True):
        with pytest.raises(ValueError):TrainConfig(batch_size=bad).validate()
