"""Parent initialization is a new bounded run, never optimizer/state resume."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")
from valorant_lab.sequence import training
from valorant_lab.dataset import sha256

class Tiny:
    def __init__(self): self.configured=None
    def set_visual_trainable(self, flag): self.configured=flag

def test_verified_parent_preserves_model_and_starts_new_identity(tmp_path, monkeypatch):
    p=tmp_path/"retained.pt";p.write_bytes(b"preserved model")
    model=Tiny()
    old={"config":dataclasses.asdict(training.TrainConfig(initialization="csgo")),
         "frozen_identity":"old-run","progress":{"updates":713,"expert_frames":195328}}
    monkeypatch.setattr(training,"load_policy",lambda *args:(model,old))
    result,identity=training.initialize_parent(p,sha256(p),training.TrainConfig(initialization="csgo"))
    assert result is model and model.configured is False
    assert identity["sha256"]==sha256(p) and identity["parent_updates"]==713
    assert identity["optimizer"]=="fresh" and identity["recurrent_state"]=="fresh"
    assert p.read_bytes()==b"preserved model"

def test_parent_hash_or_preprocessing_change_fails_closed(tmp_path, monkeypatch):
    p=tmp_path/"retained.pt";p.write_bytes(b"retained")
    def load(*args):
        return Tiny(), {"config":dataclasses.asdict(training.TrainConfig(initialization="csgo")),
                        "frozen_identity":"old","progress":{"updates":713}}
    monkeypatch.setattr(training,"load_policy",load)
    with pytest.raises(ValueError,match="identity"):
        training.initialize_parent(p,"0"*64,training.TrainConfig(initialization="csgo"))
    with pytest.raises(ValueError,match="preprocessing"):
        training.initialize_parent(p,sha256(p),training.TrainConfig(initialization="imagenet"))
    with pytest.raises(ValueError,match="architecture"):
        training.initialize_parent(p,sha256(p),training.TrainConfig(initialization="csgo",related=False))

def test_parent_requires_both_path_and_hash_before_creating_output(tmp_path):
    output=tmp_path/"should-not-exist"
    with pytest.raises(ValueError,match="together"):
        training.train("unused","unused",output,training.TrainConfig(),parent_checkpoint=tmp_path/"old.pt")
    assert not output.exists()
    with pytest.raises(ValueError,match="together"):
        training.train("unused","unused",output,training.TrainConfig(),objective_dataset="old-data")
    assert not output.exists()

def test_new_parent_run_is_bounded_and_keeps_parent_file(tmp_path, monkeypatch):
    import copy, json
    import numpy as np
    from test_sequence_policy import model as unused_fixture
    from test_takeover_dataset import record
    from valorant_lab.scenario import load_scenario
    from valorant_lab.sequence.data import build_shards
    from valorant_lab.sequence.policy import SequencePolicy
    layers=[
      {"class_name":"InputLayer","config":{"name":"input"},"inbound_nodes":[]},
      {"class_name":"Rescaling","config":{"name":"scale","scale":1/255},"inbound_nodes":[[["input",0,0,{}]]]},
      {"class_name":"Conv2D","config":{"name":"spatial","filters":112,"kernel_size":[1,1],"strides":[15,16],"use_bias":True,"padding":"valid","activation":"linear"},"inbound_nodes":[[["scale",0,0,{}]]]}]
    torch.set_num_threads(2)
    model=SequencePolicy({"vision":{"config":{"layers":layers,"output_layers":[["spatial",0,0]]}}})
    cfg=training.TrainConfig(max_updates=1,max_expert_frames=2,chunk_length=8,max_epochs=1,checkpoint_interval=1,max_seconds=60)
    parent=tmp_path/"parent.pt"
    torch.save({"schema":"valorant-sequence-checkpoint-v1","architecture":model.architecture,
                "config":dataclasses.asdict(cfg),"model":model.state_dict(),
                "frozen_identity":"older-run","progress":{"updates":713},
                "optimizer":{"not_for_this_run":True},"recurrent_state":"not_for_this_run"},parent)
    before=sha256(parent)
    c=load_scenario(Path(__file__).parents[1]/"configs/lotus_movement_combat.json")
    c.update(width=64,height=64)
    record(tmp_path/"raw",c,human_steps=3)
    data_manifest=build_shards([tmp_path/"raw"],tmp_path/"data")
    def no_reference(*args,**kwargs): raise AssertionError("Parent initialization must not reload/reset source weights")
    monkeypatch.setattr(training,"initialized_policy",no_reference)
    result=training.train(tmp_path/"data","unused",tmp_path/"candidate",cfg,
                          parent_checkpoint=parent,parent_sha256=before,
                          objective_dataset=tmp_path/"data",objective_sha256=data_manifest["identity_sha256"])
    assert result["updates"]==1 and result["expert_frames"]==2
    assert sha256(parent)==before
    saved=torch.load(tmp_path/"candidate"/result["checkpoint"]["file"],weights_only=True)
    assert all(float(s["step"])==1 for s in saved["optimizer"]["state"].values())
    frozen=json.loads((tmp_path/"candidate/frozen.json").read_text())
    assert frozen["initialization"]["sha256"]==before
    assert frozen["objective"]["reference_train_dataset"]==data_manifest["identity_sha256"]
    with pytest.raises(FileExistsError):
        training.train(tmp_path/"data","unused",tmp_path/"candidate",cfg,parent_checkpoint=parent,parent_sha256=before)


