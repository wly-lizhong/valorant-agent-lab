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


def test_inference_preparation_warms_stateful_path_without_changing_actor_or_weights():
    from valorant_lab.sequence.plan_model import prepare_inference
    model=PlanPolicy(FakeSource()).eval()
    actor=PlanBatch(model,device='cpu');actor.reset(0,frame(0),19)
    saved={k:v.clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone()
    receipt=prepare_inference(model,frame(0),device='cpu',passes=3)
    assert receipt['stateful_passes']==2 and receipt['actions_emitted']==0
    assert actor.memory[0].last==-1 and actor.memory[0].state is None
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(saved[k],v) for k,v in model.state_dict().items())
    reference=PlanBatch(model,device='cpu');reference.reset(0,frame(0),19)
    assert actor.act([0],[frame(0)]) == reference.act([0],[frame(0)])
    with pytest.raises(ValueError):prepare_inference(model,frame(0),device='cpu',passes=1)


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


def test_fire_positive_weight_changes_only_valid_expert_positive_gradient():
    from valorant_lab.sequence.plan_training import training_loss
    p=torch.cat((torch.full((1,13),.5),torch.full((1,23),1/23),torch.full((1,15),1/15),torch.zeros(1,1)),1)
    residual=torch.zeros(1,38,requires_grad=True);offset=torch.zeros(1,4,7,requires_grad=True)
    pred=dict(original=p,residual=residual,key_offsets=offset);target=label(0)
    base=training_loss(pred,target,fire_positive_weight=1.)
    assert torch.equal(base,plan_loss(pred,target))
    g1=torch.autograd.grad(base,(residual,offset),retain_graph=True)
    weighted=training_loss(pred,target,fire_positive_weight=6.)
    g6=torch.autograd.grad(weighted,(residual,offset),retain_graph=True)
    assert torch.equal(g1[0],g6[0])
    assert torch.equal(g1[1][:,:,:6],g6[1][:,:,:6])
    assert torch.allclose(g6[1][0,:2,6],6*g1[1][0,:2,6])
    assert torch.equal(g1[1][0,2:,6],g6[1][0,2:,6])
    assert not g6[1][0,3].any()
    context=label(role='replay_context')
    masked=training_loss(pred,context,fire_positive_weight=6.)
    assert not torch.autograd.grad(masked,offset)[0].any()


def test_fire_weight_bounds_and_old_config_default():
    assert PlanTrainConfig().fire_positive_weight==1.
    PlanTrainConfig(fire_positive_weight=6.).validate()
    for value in (0.,8.01,float('nan'),float('inf')):
        with pytest.raises(ValueError):PlanTrainConfig(fire_positive_weight=value).validate()


def test_key_edge_cost_affects_only_selected_valid_ticks_and_preserves_defaults():
    from valorant_lab.sequence.plan_training import training_loss
    p=torch.cat((torch.full((1,13),.5),torch.full((1,23),1/23),torch.full((1,15),1/15),torch.zeros(1,1)),1)
    residual=torch.zeros(1,38,requires_grad=True);offset=torch.zeros(1,4,7,requires_grad=True)
    pred=dict(original=p,residual=residual,key_offsets=offset);target=label(0)
    base=training_loss(pred,target,fire_positive_weight=6.)
    neutral=training_loss(pred,target,fire_positive_weight=6.,key_weights=np.ones((4,7)).tolist())
    assert torch.equal(base,neutral)
    weights=np.ones((4,7));weights[0,6]=8;weights[2,6]=8;weights[1,0]=8;weights[3]=8
    modified=training_loss(pred,target,fire_positive_weight=6.,key_weights=weights.tolist())
    ga=torch.autograd.grad(base,(residual,offset),retain_graph=True)
    gb=torch.autograd.grad(modified,(residual,offset),retain_graph=True)
    assert torch.equal(ga[0],gb[0])
    assert torch.allclose(gb[1],ga[1]*torch.as_tensor(weights,dtype=ga[1].dtype)[None])
    assert not gb[1][0,3].any()
    masked=training_loss(pred,label(role='replay_context'),fire_positive_weight=6.,key_weights=weights.tolist())
    assert not torch.autograd.grad(masked,offset)[0].any()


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


def test_window_weights_preserve_state_count_and_normalize_only_expert_loss():
    model=PlanPolicy(FakeSource()).eval()
    images=np.stack([np.full((8,8,3),v,np.uint8) for v in (3,31,79)])
    labels=[None,label(1),label(2)]
    item=dict(frames=images,labels=labels,roles=['replay_context','human','human'],reset=True,
              loss_weights=[8.,6.,1.])
    loss,state,count=sequence_chunk(model,item)
    other=None;expected=[]
    for i in range(3):
        pred,other=model(torch.from_numpy(images[i:i+1]).permute(0,3,1,2),other)
        if i:expected.append(plan_loss(pred,labels[i]))
        else:other=tuple(x.detach() for x in other)
    assert count==2 and torch.allclose(loss,(6*expected[0]+expected[1])/7)
    assert all(torch.equal(a,b) for a,b in zip(state,other))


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


@pytest.mark.parametrize('idle_context', [False, True])
@pytest.mark.parametrize('observation_projection', ['source_projection_v1','full_viewport_letterbox_v1'])
def test_tiny_bounded_training_keeps_reference_and_separate_checkpoints(tmp_path,monkeypatch,idle_context,observation_projection):
    import valorant_lab.sequence.plan_model as pm
    import valorant_lab.sequence.plan_training as pt
    from valorant_lab.dataset import sha256
    ref=tmp_path/'reference';ref.mkdir();(ref/'receipt.json').write_text('{"fixture":true}')
    before=sha256(ref/'receipt.json');model=PlanPolicy(FakeSource())
    data_labels=[label(i+1) for i in range(4)]
    if idle_context:
        for i in range(2):
            data_labels[i]=derive_plan(dict(index=i+1,role='human',ticks=[
                dict(keys=[False]*7,requested_yaw=0.,requested_pitch=0.)
                for _ in range(boundary(i+2)-boundary(i+1))]))
    original_labels=copy.deepcopy(data_labels)
    class TinyData:
        identity={'sha256':'tiny-fixture-not-real-data'}
        clips={'train':[dict(rows=[{}]*4,labels=data_labels,meta={'clip_id':'synthetic'})],'validation':[]}
        def __init__(self,*a,**kw):assert kw['observation_projection']==observation_projection
        def chunk(self,split,index,start,length):
            return dict(frames=np.ones((1,8,8,3),np.uint8),labels=[label()],roles=['human'],reset=start==0)
    monkeypatch.setattr(pt,'PlanDataset',TinyData)
    monkeypatch.setattr(pm,'load_plan',lambda *a,**kw:(model,{'artifacts':{'fake':'immutable'}}))
    config=PlanTrainConfig(chunk_length=1,max_updates=2,max_epochs=1,max_seconds=30,checkpoint_interval=1,
                           validation_interval=1,initial_idle_context=idle_context,observation_projection=observation_projection)
    out=tmp_path/'candidate';result=train('synthetic',ref,out,config,device='cpu')
    assert result['updates']==2 and result['expert_windows']==2
    assert result['stop_reason']==('epochs_limit' if idle_context else 'updates_limit')
    frozen=json.loads((out/'frozen.json').read_text())
    assert frozen['supervision_context']['clips'][0]['initial_context_windows']==(2 if idle_context else 0)
    assert data_labels==original_labels
    assert result['selection']['selected'] is None and not result['learned_gameplay']
    assert not (out/'RUNNING.lock').exists() and sha256(ref/'receipt.json')==before
    files=sorted(out.glob('checkpoint-*.pt'));assert len(files)==3
    loaded=torch.load(files[-1],weights_only=True)
    assert loaded['schema']==CHECKPOINT_SCHEMA and loaded['updates']==2
    assert loaded['observation_projection']==frozen['observation_projection']==observation_projection
    with pytest.raises(FileExistsError):train('synthetic',ref,out,config,device='cpu')
