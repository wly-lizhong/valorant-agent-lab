"""Observation-contract coverage; synthetic networks and tiny server fixtures only."""
import copy
import json
import numpy as np
import pytest

LEGACY = 'source_projection_v1'
FULL = 'full_viewport_letterbox_v1'


def test_full_view_keeps_both_edges_and_legacy_pixels_exact():
    from valorant_lab.sequence.plan_observation import project_observation
    from valorant_lab.sequence.source_runtime import projection
    raw=np.zeros((360,640,3),np.uint8)
    raw[:,:24,0]=255;raw[:,-24:,1]=255;raw[168:192,308:332,2]=255
    old,oldmeta=projection(raw)
    actual,meta=project_observation(raw,version=LEGACY)
    assert np.array_equal(old,actual) and oldmeta==meta
    full,meta=project_observation(raw,version=FULL)
    assert full.shape==(150,280,3) and full.dtype==np.uint8
    assert full[:,6:16,0].max()==255 and full[:,263:273,1].max()==255
    assert not full[:,:6].any() and not full[:,273:].any()
    assert meta['crop_box']==[0,0,640,360] and meta['content_size']==[267,150]
    assert meta['padding']==[6,0,7,0] and meta['version']==FULL
    for invalid in ('typo',None):
        with pytest.raises(ValueError):project_observation(raw,version=invalid)
    with pytest.raises(ValueError):project_observation(raw,version=FULL,horizontal_fov=float('nan'))
    with pytest.raises(ValueError):project_observation(raw[:144,:256],version=FULL)


def test_dataset_uses_same_observation_without_relabeling_or_identity_change(tmp_path):
    from test_plan_capture import formal_clip
    from valorant_lab.dataset import write_json
    from valorant_lab.source_capture import frame_at
    from valorant_lab.sequence.plan_training import PlanDataset,DATASET_SCHEMA,PlanTrainConfig
    from valorant_lab.sequence.plan_observation import project_observation
    clip=formal_clip(tmp_path);manifest=tmp_path/'dataset.json'
    write_json(manifest,dict(schema=DATASET_SCHEMA,train=[clip.name],validation=[]))
    old=PlanDataset(manifest);full=PlanDataset(manifest,observation_projection=FULL)
    a=old.chunk('train',0,0,2);b=full.chunk('train',0,0,2)
    assert a['labels']==b['labels'] and a['roles']==b['roles'] and a['reset']==b['reset']
    assert old.identity==full.identity  # Raw corpus identity is not a rendering recipe.
    raw=frame_at(clip,1,(360,640,3))
    expected,_=project_observation(raw,version=FULL,horizontal_fov=full.clips['train'][0]['meta']['horizontal_fov'])
    assert np.array_equal(b['frames'][1],expected)
    assert PlanTrainConfig().observation_projection==LEGACY
    PlanTrainConfig(observation_projection=FULL).validate()
    with pytest.raises(ValueError):PlanTrainConfig(observation_projection='unknown').validate()


def test_actor_preparation_handoff_warmup_and_actions_share_contract():
    torch=pytest.importorskip('torch')
    from test_plan_learning_torch import FakeSource,frame
    from valorant_lab.sequence.plan_model import PlanPolicy,PlanBatch,prepare_inference
    from valorant_lab.sequence.plan_observation import project_observation
    model=PlanPolicy(FakeSource(),observation_projection=FULL).eval();seen=[]
    hook=model.register_forward_pre_hook(lambda m,args:seen.append(args[0].detach().cpu().clone()))
    f=frame(0);prepare_inference(model,f,device='cpu',passes=2)
    actor=PlanBatch(model,device='cpu');history=[frame(0),frame(1)]
    receipt=actor.warm_context(0,history,frame(2,epoch=2),seed=17)
    actor.act([0],[frame(2,epoch=2)])
    assert receipt['actions_emitted']==0 and actor.memory[0].last==2
    for item,i in zip(seen,[0,0,0,1,2]):
        raw=np.full((360,640,3),i+1,np.uint8);expected,_=project_observation(raw,version=FULL)
        assert torch.equal(item,torch.from_numpy(expected.copy()).permute(2,0,1)[None])
    assert len(seen)==5
    hook.remove()


def test_checkpoint_projection_is_explicit_and_cannot_be_overridden(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    import valorant_lab.sequence.plan_model as pm
    from test_plan_learning_torch import FakeSource
    from valorant_lab.sequence.source_plan import SCHEMA,LABEL_VERSION
    monkeypatch.setattr(pm,'load_source',lambda *a,**kw:(FakeSource(),{'artifacts':{'fake':'source'}}))
    model=pm.PlanPolicy(FakeSource())
    payload=dict(schema=pm.CHECKPOINT_SCHEMA,protocol=SCHEMA,label_version=LABEL_VERSION,
                 source_artifacts={'fake':'source'},model=model.state_dict())
    path=tmp_path/'fixture.pt';torch.save(payload,path)
    old,_=pm.load_plan(tmp_path,path,device='cpu');assert old.observation_projection==LEGACY
    payload.update(observation_projection=FULL,config={'observation_projection':FULL});torch.save(payload,path)
    full,_=pm.load_plan(tmp_path,path,device='cpu');assert full.observation_projection==FULL
    with pytest.raises(ValueError,match='projection'):pm.load_plan(tmp_path,path,device='cpu',observation_projection=LEGACY)
    payload.pop('observation_projection');torch.save(payload,path)
    with pytest.raises(ValueError,match='projection'):pm.load_plan(tmp_path,path,device='cpu')
    payload['observation_projection']='unknown';torch.save(payload,path)
    with pytest.raises(ValueError,match='projection'):pm.load_plan(tmp_path,path,device='cpu')


def test_engineering_receipt_cannot_silently_change_observation_contract():
    from valorant_lab.sequence.plan_evaluation import require_engineering_gate
    identity={'frozen':'fixture'};artifacts={'source':'fixture'}
    gate=dict(schema='source-plan-engineering-v2',status='passed_engineering',source_model=artifacts,
              verification_identity=identity)
    require_engineering_gate(gate,artifacts,identity)
    with pytest.raises(ValueError,match='projection'):
        require_engineering_gate(gate,artifacts,identity,observation_projection=FULL)
    gate['observation_projection']=FULL
    require_engineering_gate(gate,artifacts,identity,observation_projection=FULL)
