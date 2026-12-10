import copy,json
from pathlib import Path
import numpy as np
import pytest
import torch
from valorant_lab.dataset import sha256
from valorant_lab.scenario import digest
from valorant_lab.sequence.auxiliary_visual import (SCHEMA,visual_label,validate_rows,verify_origin,save_bundle,load_bundle)
from valorant_lab.sequence.candidate_readout import READOUT_INPUTS
from valorant_lab.sequence.candidate_adaptation import validate_adaptation,sampling_pools,mixed_indices,adapt_aim
from valorant_lab.sequence.visual_combat_probe import VisibleTarget

def origin(tmp_path):
    meta=dict(split="train",source="human",accepted=True,episode_id="episode-a",engine_seed=2616,scenario={"map":"lotus"},chunks=[])
    path=tmp_path/"episode.json";path.write_text(json.dumps(meta))
    fingerprint=digest({"meta_sha256":sha256(path),"chunks":[]})
    manifest=tmp_path/"source.json";manifest.write_text(json.dumps({"episodes":[dict(id="episode-a",split="train",source_fingerprint=fingerprint)]}))
    return dict(episode="episode-a",split="train",source_kind=SCHEMA,policy_action_supervision=False,role="fit",
        metadata=str(path),metadata_sha256=sha256(path),dataset_manifest=str(manifest),dataset_manifest_sha256=sha256(manifest),
        source_fingerprint=fingerprint,scenario=meta["scenario"],engine_seed=2616)

def row():
    return dict(episode="episode-a",split="train",expert=False,role="fit",source_kind=SCHEMA,
        label=1,box=[1,2,3,4],rgb_sha256="a"*64)

@pytest.mark.parametrize("split",["validation","dev","test"])
def test_auxiliary_geometry_rejects_eval_sources(split):
    with pytest.raises(ValueError):
        visual_label({},VisibleTarget((1,1,2,2),(1.,1.),3),144,256,split=split,source_kind=SCHEMA)

def test_source_must_remain_actual_approved_train(tmp_path):
    a=origin(tmp_path);verify_origin(a)
    for patch in [dict(split="validation"),dict(policy_action_supervision=True),dict(engine_seed=999),dict(role="expert")]:
        with pytest.raises(ValueError):verify_origin({**a,**patch})
    Path(a["metadata"]).write_text("{}")
    with pytest.raises(ValueError):verify_origin(a)

def test_train_augmentation_cannot_relabel_dev_or_change_game_rules(tmp_path):
    a=origin(tmp_path)
    a['augmentation']=dict(schema='train-camera-jitter-v1',position_radius=.9,yaw_degrees=12.,engine_seeds=[52000,52001,52002,52003])
    a['collection_scenario']={**a['scenario'],'start_jitter':.9,'yaw_jitter':12.}
    verify_origin(a)
    b=copy.deepcopy(a);b['collection_scenario']['physics_hz']=120
    with pytest.raises(ValueError):verify_origin(b)
    b=copy.deepcopy(a);b['augmentation']['engine_seeds'][0]=200000
    with pytest.raises(ValueError):verify_origin(b)
    x=np.zeros((1,READOUT_INPUTS),np.float32)
    validate_rows([{**row(),'variant':0,'engine_seed':52000}],{'episode-a':a},x)
    with pytest.raises(ValueError):validate_rows([{**row(),'variant':0,'engine_seed':52001}],{'episode-a':a},x)

def test_rollout_supervision_cannot_become_expert_or_cross_holdout():
    a={"episode-a":{"role":"fit"}};x=np.zeros((1,READOUT_INPUTS),np.float32)
    assert validate_rows([row()],a,x).tolist()==[False]
    for change in [dict(expert=True),dict(action=[1]*8),dict(role="holdout"),dict(split="validation")]:
        with pytest.raises(ValueError):validate_rows([{**row(),**change}],a,x)
    with pytest.raises(ValueError):validate_rows([row(),row()],a,np.zeros((2,READOUT_INPUTS),np.float32))

def test_bundle_preserves_rgb_evidence_and_refuses_overwrite(tmp_path):
    a=origin(tmp_path);directory=tmp_path/"bundle";directory.mkdir()
    image=directory/"frame.bin";image.write_bytes(b"actual RGB evidence")
    r={**row(),"image":"frame.bin","image_sha256":sha256(image)}
    manifest_sha=save_bundle(directory,{"episode-a":a},[r],np.zeros((1,READOUT_INPUTS),np.float32),
                             encoder={"x":"y"},parent_sha256="b"*64,actor_sha256="c"*64)
    load_bundle(directory,manifest_sha,encoder={"x":"y"},parent_sha256="b"*64)
    with pytest.raises(FileExistsError):
        save_bundle(directory,{},[],np.empty((0,READOUT_INPUTS),np.float32),encoder={},parent_sha256="",actor_sha256="")
    image.write_bytes(b"changed")
    with pytest.raises(ValueError):load_bundle(directory,manifest_sha,encoder={"x":"y"},parent_sha256="b"*64)

def recipe():
    from valorant_lab.sequence.candidate_aim import RESIDUAL_SCALE
    return dict(schema="auxiliary-aim-adaptation-v1",proposal_mode="all_components",residual_scale=RESIDUAL_SCALE,
        old_fraction=.5,batch_size=64,max_updates=128,max_presentations=8192,max_seconds=180,
        learning_rate=.0001,localization_weight=.25)

def test_updates_are_bounded_and_models_not_overwritten(tmp_path):
    c=recipe();validate_adaptation(c)
    for key,value in [("max_updates",129),("max_seconds",181),("max_presentations",8193),("old_fraction",0.)]:
        with pytest.raises(ValueError):validate_adaptation({**c,key:value})
    with pytest.raises(FileExistsError):
        adapt_aim({**c,"parent":str(tmp_path/"parent.pt"),"initializer":str(tmp_path/"head.pt")},tmp_path)

def test_mixed_sampler_excludes_holdout_and_retains_all_four_groups():
    y=torch.tensor([1,0,1,0,1,0,1,0],dtype=torch.float32)
    hold=torch.tensor([False,False,True,True,False,False,True,True])
    pools=sampling_pools(y,hold,4);rng=torch.Generator().manual_seed(17)
    ids=mixed_indices(pools,rng)
    assert ids.tolist()==[0]*16+[1]*16+[4]*16+[5]*16
    with pytest.raises(ValueError):sampling_pools(y,torch.ones(8,dtype=torch.bool),4)

def test_hard_negatives_are_initial_fit_errors_without_displacing_uniform_coverage():
    y=torch.tensor([1,0,0,1,0,0]*2,dtype=torch.float32)
    hold=torch.tensor([False,False,False,True,True,True]*2)
    scores=torch.tensor([1.,.1,.9,1.,1.,1.,1.,.2,.8,1.,1.,1.])
    pools=sampling_pools(y,hold,6,scores)
    assert [x.tolist() for x in pools]==[[0],[1,2],[6],[7,8],[2],[8]]
    ids=mixed_indices(pools,torch.Generator().manual_seed(17))
    assert len(ids)==64 and not hold[ids].any()
    assert ids[:16].tolist()==[0]*16 and ids[24:32].tolist()==[2]*8
    assert ids[32:48].tolist()==[6]*16 and ids[56:].tolist()==[8]*8
    assert set(ids[16:24].tolist())=={1,2} and set(ids[48:56].tolist())=={7,8}
    assert int(y[ids].sum())==32 and int((ids<6).sum())==32

def test_hard_negative_empty_pool_falls_back_and_bad_scores_are_rejected():
    y=torch.tensor([1,0,1,0],dtype=torch.float32);hold=torch.zeros(4,dtype=torch.bool)
    pools=sampling_pools(y,hold,2,torch.tensor([1.,0.,1.,0.]))
    assert pools[4].tolist()==[1] and pools[5].tolist()==[3]
    with pytest.raises(ValueError):sampling_pools(y,hold,2,torch.zeros(3))
    with pytest.raises(ValueError):sampling_pools(y,hold,2,torch.tensor([1.,float('nan'),1.,0.]))
    with pytest.raises(ValueError):validate_adaptation({**recipe(),'negative_sampling':'unbounded-online-mining'})

