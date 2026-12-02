"""Sequence/transfer invariants; simulator outcomes are a separate acceptance gate."""
import copy
import dataclasses
import json
from pathlib import Path
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from valorant_lab.sequence.policy import SequencePolicy, StatefulPolicy, NOOP, resize_rgb, expert_loss
from valorant_lab.sequence.training import sequence_chunk, TrainConfig
from valorant_lab.sequence.action_bridge import map_source_outputs, SourceClock, MOUSE_X, MOUSE_Y
from valorant_lab.sequence.data import build_shards, SequenceDataset
from valorant_lab.sequence.keras_compat import activate
from valorant_lab.scenario import load_scenario
from test_takeover_dataset import record, legacy


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    # Real spatial cell/decoder; inexpensive fixture encoder, not transfer evidence.
    layers = [
        {"class_name": "InputLayer", "config": {"name": "input"}, "inbound_nodes": []},
        {"class_name": "Rescaling", "config": {"name": "scale", "scale": 1/255}, "inbound_nodes": [[["input",0,0,{}]]]},
        {"class_name": "Conv2D", "config": {"name": "spatial", "filters": 112, "kernel_size": [1,1], "strides": [15,16],
           "use_bias": True, "padding": "valid", "activation": "linear"}, "inbound_nodes": [[["scale",0,0,{}]]]}]
    return SequencePolicy({"vision": {"config": {"layers": layers, "output_layers": [["spatial",0,0]]}}}).eval()


def test_whole_step_warmup_and_reset_agree(model):
    torch.manual_seed(15)
    pixels = torch.randint(0, 255, (1,6,3,150,280), dtype=torch.uint8)
    previous = torch.tensor(NOOP).repeat(1,6,1)
    with torch.no_grad():
        whole = model(pixels, previous)
        state = None; values = []
        for i in range(6):
            one = model(pixels[:,i:i+1], previous[:,i:i+1], state=state)
            state = one.state; values.append(one.actions)
        assert torch.equal(whole.actions, torch.cat(values,1))
        torch.testing.assert_close(whole.state[0], state[0])
        warm = model(pixels[:,:4], previous[:,:4])
        after = model(pixels[:,4:], previous[:,4:], state=warm.state)
        torch.testing.assert_close(after.state[0], whole.state[0])
        reset = model(pixels[:,:1], previous[:,:1], state=state, reset=torch.ones(1,1,dtype=torch.bool))
        fresh = model(pixels[:,:1], previous[:,:1])
        torch.testing.assert_close(reset.state[0], fresh.state[0])
        assert not torch.allclose(state[0], fresh.state[0])


def test_padding_holds_memory_and_is_not_a_noop_target(model):
    pixels = torch.zeros((1,3,3,150,280), dtype=torch.uint8)
    previous = torch.tensor(NOOP).repeat(1,3,1)
    with torch.no_grad():
        padded = model(pixels, previous, valid=torch.tensor([[True,False,False]]))
        single = model(pixels[:,:1],previous[:,:1])
        torch.testing.assert_close(padded.state[0], single.state[0])
        labels = previous.clone(); expert = torch.tensor([[True,False,False]])
        loss = expert_loss(padded,labels,expert,expert)
        labels[:,1:,0] = 2
        assert loss == expert_loss(padded,labels,expert,expert)


def test_prefix_is_gradient_free_and_expert_suffix_is_supervised(model):
    # Inputs cached features require gradients to expose any prefix graph leakage.
    features = torch.randn(1,6,112,10,18,requires_grad=True)
    data = {"frames": features, "actions": torch.tensor(NOOP).repeat(1,6,1),
            "previous_actions": torch.tensor(NOOP).repeat(1,6,1), "valid": torch.ones(1,6,dtype=torch.bool),
            "reset": torch.zeros(1,6,dtype=torch.bool), "expert": torch.tensor([[0,0,0,1,1,1]],dtype=torch.bool)}
    loss, state, count = sequence_chunk(model,data,encoded=True)
    assert count == 3
    loss.backward()
    assert features.grad[:,:3].abs().sum() == 0
    assert features.grad[:,3:].abs().sum() > 0
    model.zero_grad(set_to_none=True)


def test_actual_action_ack_and_goal_isolation(model):
    policy = StatefulPolicy(model)
    policy.act(np.zeros((144,256,3),np.uint8))
    with pytest.raises(RuntimeError): policy.act(np.zeros((144,256,3),np.uint8))
    applied = np.array(NOOP); applied[0] = 2
    policy.observe_executed(applied)
    assert np.array_equal(policy.previous,applied)
    policy.reset(); assert policy.state is None and not policy.pending
    with pytest.raises(ValueError): policy.reset("right_enemy_course")


def test_source_action_units_signs_keys_and_clock():
    p = np.zeros(52); p[24] = p[43] = 1 # central mouse bins
    p[0]=p[3]=p[11]=p[10]=1
    action,_ = map_source_outputs(p)
    assert action.tolist() == [1,2,0,4,4,0,1,1]
    p[0]=p[3]=0; p[1]=p[2]=1; p[24]=p[43]=0; p[28]=p[47]=1
    action,info = map_source_outputs(p)
    assert action[:2].tolist() == [2,1]
    assert action[3] > 4 and action[4] < 4
    assert info["assistance_count"] == 0
    clock=SourceClock(); assert sum(clock.tick() for _ in range(100)) == 80
    with pytest.raises(ValueError): map_source_outputs(np.zeros(51))
    assert activate(torch.tensor(2.),"hard_sigmoid").item() == pytest.approx(.9)


@pytest.mark.parametrize("source_index,target_index,value",[(0,0,1),(2,0,2),(1,1,1),(3,1,2),
    (4,5,1),(5,2,2),(6,2,1),(10,7,1),(11,6,1)])
def test_each_source_key_matches_existing_engine_semantics(source_index,target_index,value):
    from valorant_lab.experiments import HEADS
    from valorant_lab.sequence.contract import ACTION_NAMES
    assert ACTION_NAMES == HEADS
    p=np.zeros(52); p[24]=p[43]=1; p[source_index]=1
    action,_=map_source_outputs(p)
    expected=list(NOOP); expected[target_index]=value
    assert action.tolist()==expected


def test_source_decision_is_not_mode_of_merged_probabilities():
    p=np.zeros(52);p[24]=p[43]=1;p[0]=.55;p[2]=.2
    action,_=map_source_outputs(p)
    assert action[0]==1 # source W passes threshold, despite neutral marginal being larger
    p[:11]=0;p[24]=.3;p[23]=.25;p[22]=.1;p[28]=.35
    action,_=map_source_outputs(p)
    assert action[3]>4 # original mouse mode is positive, even if neutral target aggregates more mass


def test_diagnostic_names_and_limits():
    from valorant_lab.sequence.diagnostics import diagnose
    with pytest.raises(ValueError): diagnose(None,None,None,None,max_frames=0)


def test_offline_reports_missed_fire_even_with_high_total_accuracy(tmp_path,model):
    from valorant_lab.sequence.training import offline_evaluate
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64);record(tmp_path/"raw",config)
    build_shards([tmp_path/"raw"],tmp_path/"shards")
    current=copy.deepcopy(model)
    with torch.no_grad():
        for head in current.decoder.heads: head.weight.zero_();head.bias.zero_()
    result=offline_evaluate(current,SequenceDataset(tmp_path/"shards"),length=4)
    assert result["fire"]["false_negative"]==4 and result["fire"]["recall"]==0
    assert result["fire"]["expert_onsets"]==1 and result["fire"]["correct_onsets"]==0


def test_full_fov_preserves_edges():
    x=torch.zeros(1,3,300,560,dtype=torch.uint8); x[:,:,:,0:4]=255; x[:,:,:,-4:]=128
    result=resize_rgb(x)
    assert result.shape == (1,3,150,280)
    assert result[0,0,75,0] == 255 and result[0,0,75,-1] == 128


def test_legacy_takeover_shards_and_boundary_history(tmp_path):
    config = load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64)
    old=legacy(tmp_path/"raw",config); takeover=record(tmp_path/"raw",config)
    before={p: p.read_bytes() for p in (tmp_path/"raw").rglob("episode.json")}
    build_shards([tmp_path/"raw"],tmp_path/"shards")
    data=SequenceDataset(tmp_path/"shards")
    index=next(i for i,v in enumerate(data.episodes) if v["context_steps"])
    assert data.episodes[index]["events"]["expert_fire_steps"]==4
    assert data.episodes[index]["events"]["fire_onsets"]==1
    assert data.episodes[index]["events"]["reload_onsets"]==0
    a=data.chunk(index,0,4); b=data.chunk(index,4,8)
    assert a["expert"].sum()==0 and b["expert"].sum()==4
    assert b["frames"][0,0,0,0]==14 and b["frames"][1,0,0,0]==15
    assert b["previous_actions"][0,0]==1 and b["previous_actions"][2,0]==2
    assert not b["reset"].any() and not b["valid"][5:].any()
    assert all(p.read_bytes()==v for p,v in before.items())
    with pytest.raises(ValueError): SequenceDataset(tmp_path/"shards",split="dev")


def test_budgets_are_explicit():
    for kwargs in ({"max_updates":0},{"max_seconds":0},{"max_epochs":0},{"max_expert_frames":0},{"head_lr":float("nan")}):
        with pytest.raises(ValueError): TrainConfig(**kwargs).validate()
    for kw in ({"transition_weight":99},{"max_class_ratio":0},{"objective":"unknown"}):
        with pytest.raises(ValueError):TrainConfig(**kw).validate()


def test_event_objective_excludes_prefix_counts_and_keeps_plain_loss(tmp_path,model):
    from valorant_lab.sequence.objective import count_expert_actions,SequenceObjective
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64);record(tmp_path/"raw",config)
    build_shards([tmp_path/"raw"],tmp_path/"shards");data=SequenceDataset(tmp_path/"shards")
    stats=count_expert_actions(data)
    assert stats["expert_frames"]==4 and stats["counts"][0]==[0,0,4]
    assert stats["counts"][6]==[0,4] and stats["nonneutral_onsets"][6]==1
    frames=torch.zeros((1,5,3,150,280),dtype=torch.uint8)
    previous=torch.tensor(NOOP).repeat(1,5,1);labels=previous.clone();labels[:,:,6]=1
    mask=torch.tensor([[False,True,True,True,False]])
    output=model(frames,previous)
    plain=SequenceObjective(stats)
    torch.testing.assert_close(plain(output,labels,mask,torch.ones_like(mask),previous),expert_loss(output,labels,mask,torch.ones_like(mask)))
    data.episodes[0]["split"]="validation"
    with pytest.raises(ValueError,match="only train"):count_expert_actions(data)


def test_event_objective_weights_fire_start_and_stop_without_relabeling(model):
    from valorant_lab.sequence.objective import SequenceObjective
    from valorant_lab.sequence.policy import PolicyOutput
    from valorant_lab.sequence.contract import ACTION_SIZES
    stats={"counts":[[100]+[1]*(n-1) for n in ACTION_SIZES],"transitions":[2]*8,"expert_frames":101}
    plain=SequenceObjective(stats);weighted=SequenceObjective(stats,mode="balanced_events")
    labels=torch.tensor(NOOP).repeat(1,4,1);labels[0,1,6]=1
    previous=torch.tensor(NOOP).repeat(1,4,1);previous[0,2,6]=1
    expert=torch.tensor([[False,True,True,False]]);valid=torch.ones_like(expert)
    values=[torch.zeros(1,4,n,requires_grad=True) for n in ACTION_SIZES]
    output=PolicyOutput(values,labels,None)
    before=labels.clone();weighted(output,labels,expert,valid,previous).backward()
    assert torch.equal(labels,before) and values[6].grad[0,0].abs().sum()==0 and values[6].grad[0,3].abs().sum()==0
    event_grads=values[6].grad.clone()
    for x in values:x.grad=None
    plain(output,labels,expert,valid,previous).backward()
    assert event_grads[0,1].abs().sum()>values[6].grad[0,1].abs().sum()
    assert event_grads[0,2].abs().sum()>values[6].grad[0,2].abs().sum()


def test_smoke_runner_rejects_unbounded_or_unequal_candidates_before_start(tmp_path):
    import importlib.util
    script=Path(__file__).parents[1]/"scripts/run_sequence_smoke.py"
    spec=importlib.util.spec_from_file_location("sequence_runner_test",script)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    (tmp_path/"configs").mkdir();(tmp_path/"scripts").mkdir()
    for name in ["dependencies.lock.json","scripts/sequence_policy.py","configs/lotus_shooting.json","configs/lotus_route.json"]:
        (tmp_path/name).write_text("{}",encoding="utf-8")
    config={"max_updates":64,"max_expert_frames":4096,"max_seconds":1800,"seed":1}
    def save(name,**extra):
        (tmp_path/("configs/sequence_bc_"+name+"_smoke.json")).write_text(json.dumps({**config,"initialization":name,**extra}),encoding="utf-8")
    save("imagenet");save("csgo",max_updates=65)
    plan={"root":str(tmp_path),"output":str(tmp_path/"out"),"max_seconds":3600}
    with pytest.raises(ValueError,match="budget"):runner.run(plan)
    save("csgo",seed=2)
    with pytest.raises(ValueError,match="only initialization"):runner.run(plan)
    assert not (tmp_path/"out").exists()


def test_objective_runner_rejects_extra_changes_and_over_budget(tmp_path):
    import importlib.util
    script=Path(__file__).parents[1]/"scripts/run_sequence_smoke.py"
    spec=importlib.util.spec_from_file_location("event_runner_test",script)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    (tmp_path/"configs").mkdir();(tmp_path/"scripts").mkdir()
    for name in ["dependencies.lock.json","scripts/sequence_policy.py","configs/lotus_shooting.json","configs/lotus_route.json"]:
        (tmp_path/name).write_text("{}",encoding="utf-8")
    config={"initialization":"csgo","max_updates":256,"max_expert_frames":16384,"max_seconds":1800,"seed":1}
    def save(name,**extra):
        (tmp_path/("configs/sequence_onsets_"+name+".json")).write_text(json.dumps({**config,"objective":name,**extra}),encoding="utf-8")
    plan={"root":str(tmp_path),"output":str(tmp_path/"out"),"comparison":"objective","max_seconds":3600}
    save("plain");save("balanced_events",max_updates=257)
    with pytest.raises(ValueError,match="budget"):runner.run(plan)
    save("balanced_events",seed=2)
    with pytest.raises(ValueError,match="only objective"):runner.run(plan)
    assert not (tmp_path/"out").exists()


def test_offline_events_do_not_report_noop_accuracy_as_learning(tmp_path):
    from valorant_lab.sequence.training import offline_evaluate
    from valorant_lab.sequence.policy import PolicyOutput,ACTION_SIZES
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64)
    record(tmp_path/"raw",config,human_steps=4)
    build_shards([tmp_path/"raw"],tmp_path/"shards")
    class AlwaysNoop(torch.nn.Module):
        def forward(self,frames,previous,**kwargs):
            b,t=frames.shape[:2]
            return PolicyOutput([torch.zeros(b,t,n) for n in ACTION_SIZES],torch.tensor(NOOP).repeat(b,t,1),None)
    result=offline_evaluate(AlwaysNoop(),SequenceDataset(tmp_path/"shards"),length=3)
    assert result["expert_frames"]==4 and result["context_frames"]==5
    assert result["events"]["start_counts"][0]==0 # prefix already moved forward; human reverses
    assert result["transition_counts"][0]==1
    assert result["events"]["start_counts"][6]==1 # fire begins across a real chunk/prefix boundary
    assert result["events"]["active_counts"][6]==4
    assert result["events"]["active_exact_correct"][6]==0
    assert result["fire"]["recall"]==0 and result["fire"]["correct_onsets"]==0


@pytest.mark.parametrize("objective",["plain","balanced_events"])
@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU resume requires CUDA"))])
def test_checkpoint_resume_preserves_memory_cursor_budget_and_weights(tmp_path,model,monkeypatch,device,objective):
    from valorant_lab.sequence import training
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64)
    record(tmp_path/"raw",config,human_steps=7)
    build_shards([tmp_path/"raw"],tmp_path/"shards")
    def initialize(*args,**kwargs):
        return copy.deepcopy(model), {"fixture":True}
    monkeypatch.setattr(training,"initialized_policy",initialize)
    c=TrainConfig(max_updates=3,chunk_length=4,max_expert_frames=10,max_epochs=2,checkpoint_interval=1,objective=objective)
    whole=training.train(tmp_path/"shards",tmp_path,tmp_path/"whole",c,device=device)
    pause=training.train(tmp_path/"shards",tmp_path,tmp_path/"resumed",c,stop_after_updates=1,device=device)
    original=tmp_path/"resumed"/pause["checkpoint"]["file"]; original_bytes=original.read_bytes()
    resume=training.train(tmp_path/"shards",tmp_path,tmp_path/"resumed",c,resume=original,device=device)
    assert resume["updates"]==whole["updates"]==3
    assert resume["deadline"]==pause["deadline"] and resume["expert_frames"]<=c.max_expert_frames
    assert original.read_bytes()==original_bytes
    a=torch.load(tmp_path/"whole"/whole["checkpoint"]["file"],weights_only=True)
    b=torch.load(tmp_path/"resumed"/resume["checkpoint"]["file"],weights_only=True)
    for key in a["model"]: torch.testing.assert_close(a["model"][key],b["model"][key],rtol=0,atol=0)
    with pytest.raises(FileExistsError): training.train(tmp_path/"shards",tmp_path,tmp_path/"whole",c)
    with pytest.raises(ValueError): training.train(tmp_path/"shards",tmp_path,tmp_path/"resumed",dataclasses.replace(c,head_lr=.1),resume=original)


def test_cache_invalidates_after_weights_or_unfreezing(tmp_path,model):
    from valorant_lab.sequence.cache import build_features,FeatureCache
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64); legacy(tmp_path/"raw",config)
    build_shards([tmp_path/"raw"],tmp_path/"shards"); data=SequenceDataset(tmp_path/"shards")
    current=copy.deepcopy(model)
    build_features(data,current,tmp_path/"cache",batch_size=2)
    FeatureCache(tmp_path/"cache",data,current)
    current.set_visual_trainable(True)
    with pytest.raises(ValueError): FeatureCache(tmp_path/"cache",data,current)
    current.set_visual_trainable(False)
    with torch.no_grad(): next(current.vision.parameters()).add_(.1)
    with pytest.raises(ValueError): FeatureCache(tmp_path/"cache",data,current)


def test_related_heads_condition_on_movement(model):
    h=torch.randn(1,256,8,16); previous=torch.tensor(NOOP)[None]; goal=torch.zeros(1,dtype=torch.long)
    first=previous.clone(); second=previous.clone(); second[0,0]=1
    logits,_=model.decoder(h,previous,goal,first); changed,_=model.decoder(h,previous,goal,second)
    torch.testing.assert_close(logits[0],changed[0])
    assert not torch.equal(logits[6],changed[6])


def test_new_course_is_separate_and_public_intent_cannot_encode_enemy():
    from valorant_lab.scenario import validate_scenario,contract
    root=Path(__file__).parents[1]
    old=load_scenario(root/"configs/lotus_shooting.json")
    new=load_scenario(root/"configs/lotus_continuous.json")
    assert new["max_steps"]==1800 and old["max_steps"]==1200
    assert "public_goal" not in contract(old) and "public_goal" in contract(new)
    new["public_goal"]["id"]="enemy_on_right"
    with pytest.raises(ValueError): validate_scenario(new)


@pytest.mark.parametrize("change",[{"split":"dev","engine_seed":200043},{"final":{"is_success":False}},
                                  {"accepted":"yes"},{"quality_issues":None}])
def test_shard_builder_does_not_trust_accepted_flag_alone(tmp_path,change):
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64); writer=legacy(tmp_path/"raw",config)
    path=writer.directory/"episode.json"; meta=json.loads(path.read_text(encoding="utf-8")); meta.update(change)
    path.write_text(json.dumps(meta),encoding="utf-8")
    with pytest.raises(ValueError): build_shards([tmp_path/"raw"],tmp_path/"derived")


def test_scene_session_cannot_cross_training_partition(tmp_path):
    config=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    config.update(width=64,height=64)
    a=legacy(tmp_path/"raw",config); b=legacy(tmp_path/"raw",config,seed=100043,split="validation")
    for writer in (a,b):
        path=writer.directory/"episode.json"; meta=json.loads(path.read_text(encoding="utf-8"))
        meta["recording_session_id"]="same-real-recording-session"; path.write_text(json.dumps(meta),encoding="utf-8")
    with pytest.raises(ValueError,match="Session/case"): build_shards([tmp_path/"raw"],tmp_path/"derived")


def test_game_probe_cannot_count_budget_cutoff_as_success_and_records_video(tmp_path,monkeypatch):
    from valorant_lab.sequence import evaluation
    from PIL import Image
    instances=[]
    class Actor:
        identity={"fixture":True}
        def __init__(self,*args): self.resets=0; self.acks=[]; instances.append(self)
        def reset(self): self.resets+=1
        def act(self,rgb):
            assert isinstance(rgb,np.ndarray) and rgb.shape==(144,256,3)
            return np.array(NOOP)
        def observe_executed(self,action): self.acks.append(action.tolist())
    class Env:
        engine_metadata={"fixture":True}
        def __init__(self,*a,**kw): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def reset(self,**kw): self.step_index=0; return np.zeros((144,256,3),np.uint8),{}
        def step(self,action):
            self.step_index+=1
            pixels=np.full((144,256,3),self.step_index*40,np.uint8)
            return pixels,0.,False,False,{"is_success":True,"action_applied":[1,0,0,4,4,0,0,0],
                "position":[0,0,0],"view_pitch":0.,"shots":0,"hits":0,"kills":0,"enemies_spawned":0}
    monkeypatch.setattr(evaluation,"SourceActor",Actor); monkeypatch.setattr(evaluation,"ValorantEnv",Env)
    result=evaluation.evaluate(backend="tf-source",model_path=tmp_path,
        scenario=Path(__file__).parents[1]/"configs/lotus_shooting.json",output=tmp_path/"evaluation",
        episodes=2,max_steps=2,video_stride=1,video_max_frames=3)
    assert result["success_rate"]==0 and result["strict_successes"]==0
    assert instances[0].resets==2 and len(instances[0].acks)==4
    assert instances[0].acks[0][0]==1
    with Image.open(tmp_path/"evaluation/episode-0000/rollout.webp") as video: assert video.n_frames==3
