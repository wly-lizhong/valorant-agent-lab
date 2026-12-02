"""Small synthetic networks only. Run on server; no source model copies created."""
import copy
import json
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from torch import nn
from valorant_lab.sequence.plan_model import PlanPolicy, PlanBatch, plan_loss, CHECKPOINT_SCHEMA
from valorant_lab.sequence.plan_training import PlanTrainConfig, sequence_chunk, train
from valorant_lab.sequence.source_plan import SCHEMA, derive_plan
from valorant_lab.sequence.source_runtime import boundary


class FakeSource(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Conv2d(3,4,1);self.memory=nn.Linear(4,256)
        self.heads=nn.ModuleList(nn.Linear(256,n) for n in (13,23,15,1))

    def forward(self,rgb,state=None):
        features=self.vision(rgb.float()/255.)
        h=self.memory(features.mean((-2,-1))).reshape(-1,256,1,1)
        if state is not None:h=h+.25*state[0]
        state=(h,h*2)
        flat=h.flatten(1)
        out=torch.cat((self.heads[0](flat).sigmoid(), self.heads[1](flat).softmax(-1),
                       self.heads[2](flat).softmax(-1),self.heads[3](flat)),1)
        return out,state,features


def label(index=1,role='human'):
    row=dict(index=index,role=role,episode='e',control_generation=1,
             ticks=[dict(keys=[False]*6+[j<2],requested_yaw=.02,requested_pitch=-.04)
                    for j in range(boundary(index+1)-boundary(index))])
    return derive_plan(row)


def frame(i,epoch=1,episode='e'):
    return dict(protocol=SCHEMA,episode=episode,epoch=epoch,observation=i,tick=boundary(i),
                width=640,height=360,rgb_transport='raw-bytes-v1',_rgb_bytes=bytes([i+1])*(640*360*3),
                view={'horizontal_fov':103.})


def test_zero_auxiliary_heads_preserve_full_source_and_freeze_visual():
    source=FakeSource();saved={k:v.clone() for k,v in source.state_dict().items()}
    model=PlanPolicy(source).train()
    x=torch.ones(1,3,8,8,dtype=torch.uint8)
    base,state,_=source(x);result,other=model(x)
    assert torch.equal(base,result['original'])
    assert not result['residual'].any() and not result['key_offsets'].any()
    assert all(torch.equal(a,b) for a,b in zip(state,other))
    assert not source.vision.training and all(not p.requires_grad for p in source.vision.parameters())
    assert all(torch.equal(saved[k],v) for k,v in source.state_dict().items())


def test_expert_mask_blocks_gradients_and_keeps_release_padding():
    p=torch.cat((torch.full((1,13),.5),torch.full((1,23),1/23),torch.full((1,15),1/15),torch.zeros(1,1)),1).requires_grad_()
    residual=torch.zeros(1,38,requires_grad=True);offset=torch.zeros(1,4,7,requires_grad=True)
    pred=dict(original=p,residual=residual,key_offsets=offset)
    context=label(role='replay_context');plan_loss(pred,context).backward()
    assert not p.grad.any() and not residual.grad.any() and not offset.grad.any()
    p.grad=None;residual.grad=None;offset.grad=None
    target=label(0);plan_loss(pred,target).backward()
    assert offset.grad[0,0,6]<0 and offset.grad[0,2,6]>0
    assert not offset.grad[0,3].any()  # The 3-tick window has no fourth target.
    assert residual.grad.abs().sum()>0


def test_context_warms_actual_memory_without_expert_loss_or_boundary_reset():
    model=PlanPolicy(FakeSource())
    images=np.stack([np.full((8,8,3),v,np.uint8) for v in (3,7,11)])
    first=dict(frames=images[:2],labels=[None,None],roles=['replay_context']*2,reset=True)
    loss,state,count=sequence_chunk(model,first)
    assert loss is None and count==0 and all(v.grad_fn is None for v in state)
    carried=tuple(v.clone() for v in state)
    item=dict(frames=images[2:],labels=[label()],roles=['human_correction'],reset=False)
    loss,state,count=sequence_chunk(model,item,state)
    assert count==1 and loss.requires_grad
    _,expected=model(torch.from_numpy(images[2:]).permute(0,3,1,2),carried)
    assert all(torch.equal(a,b) for a,b in zip(state,expected))


def test_handoff_preserves_committed_context_invalidates_pending_and_reports_gap():
    actor=PlanBatch(PlanPolicy(FakeSource()).eval(),device='cpu')
    actor.reset(0,frame(0),19);actor.act([0],[frame(0)])
    committed=actor.memory[0].state
    old_ticket,_=actor.memory[0].begin(1)
    receipt=actor.handoff(0,frame(2,epoch=2))
    assert actor.memory[0].state is committed and receipt['missing_observations']==1
    assert not actor.memory[0].commit(old_ticket,tuple(torch.zeros_like(v) for v in committed))
    actor.act([0],[frame(2,epoch=2)])
    with pytest.raises(ValueError):actor.handoff(0,frame(3,epoch=3,episode='other'))
    with pytest.raises(ValueError):actor.handoff(0,frame(2,epoch=3))


def test_warm_context_matches_full_history_and_rejects_future_or_other_episode():
    model=PlanPolicy(FakeSource()).eval();actor=PlanBatch(model,device='cpu')
    hist=[frame(0),frame(1),frame(2,epoch=2)]
    result=actor.warm_context(0,hist,frame(3,epoch=2),seed=4)
    assert result=={'frames':3,'last_observation':2,'actions_emitted':0}
    state=tuple(x.clone() for x in actor.memory[0].state)
    actor.warm_context(1,hist,frame(3,epoch=2),seed=4)
    assert all(torch.equal(a,b) for a,b in zip(state,actor.memory[1].state))
    for bad in ([frame(0),frame(2)], [frame(0),frame(1,episode='other')], [frame(0),frame(1,epoch=3)]):
        with pytest.raises(ValueError):actor.warm_context(2,bad,frame(2,epoch=2),seed=4)


def test_tiny_bounded_training_keeps_reference_and_separate_checkpoints(tmp_path,monkeypatch):
    import valorant_lab.sequence.plan_model as pm
    import valorant_lab.sequence.plan_training as pt
    from valorant_lab.dataset import sha256
    ref=tmp_path/'reference';ref.mkdir();(ref/'receipt.json').write_text('{"fixture":true}')
    before=sha256(ref/'receipt.json');model=PlanPolicy(FakeSource())
    class TinyData:
        identity={'sha256':'tiny-fixture-not-real-data'}
        clips={'train':[dict(rows=[{}]*4,meta={'clip_id':'synthetic'})],'validation':[]}
        def __init__(self,*a):pass
        def chunk(self,split,index,start,length):
            return dict(frames=np.ones((1,8,8,3),np.uint8),labels=[label()],roles=['human'],reset=start==0)
    monkeypatch.setattr(pt,'PlanDataset',TinyData)
    monkeypatch.setattr(pm,'load_plan',lambda *a,**kw:(model,{'artifacts':{'fake':'immutable'}}))
    config=PlanTrainConfig(chunk_length=1,max_updates=2,max_seconds=30,checkpoint_interval=1,validation_interval=1)
    out=tmp_path/'candidate';result=train('synthetic',ref,out,config,device='cpu')
    assert result['updates']==2 and result['stop_reason']=='updates_limit'
    assert result['selection']['selected'] is None and not result['learned_gameplay']
    assert not (out/'RUNNING.lock').exists() and sha256(ref/'receipt.json')==before
    files=sorted(out.glob('checkpoint-*.pt'));assert len(files)==3
    loaded=torch.load(files[-1],weights_only=True)
    assert loaded['schema']==CHECKPOINT_SCHEMA and loaded['updates']==2
    with pytest.raises(FileExistsError):train('synthetic',ref,out,config,device='cpu')
