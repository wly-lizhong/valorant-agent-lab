"""Coverage remains physical, partitioned, versioned, and compatible with B003."""
import copy
from collections import Counter
import json
from pathlib import Path
import pytest
from valorant_lab.scenario import contract, digest
from valorant_lab.sequence.coverage import make_panel, write_recording_batch
from valorant_lab.recording_batch import load_batch, task_request
from valorant_lab.sequence.contract import require_sequence_contract

ROOT = Path(__file__).parents[1]

def template():
    return json.loads((ROOT/"configs/lotus_shooting.json").read_text())

def test_panel_has_six_families_and_disjoint_physical_states():
    panels = {s:make_panel(template(),split=s) for s in ("train","validation","dev")}
    assert [len(panels[s]) for s in panels] == [18,6,48]
    keys = []
    for split, rows in panels.items():
        assert len(Counter(r["category"] for r in rows)) == 6
        for row in rows:
            c=row["scenario"]
            assert contract(c)==contract(template())
            assert c["goal"]==template()["goal"] and c["goal_radius"]==template()["goal_radius"]
            assert c["max_steps"]==1200 and abs(c["start_pitch"])<=12
            assert c["enemy_fire"] is False and c["start_jitter"]==c["yaw_jitter"]==0
            assert row["split"]==split
            keys.append(digest({k:c[k] for k in ("start","start_yaw","start_pitch","enemies","enemy_probability")}))
    assert len(set(keys))==sum(map(len,panels.values()))
    assert make_panel(template(),split="dev")==panels["dev"]
    with pytest.raises(ValueError):make_panel(template(),split="test")

def test_batch_is_frozen_and_only_declared_moderate_pitch_is_allowed(tmp_path):
    (tmp_path/"configs").mkdir()
    path=write_recording_batch(template(),tmp_path)
    train=load_batch(path,tmp_path,"train"); validation=load_batch(path,tmp_path,"validation")
    assert len(train.tasks)==18 and len(validation.tasks)==6
    for task in train.tasks:
        request=task_request(train,task,tmp_path,train.session_prefix+"probe")
        assert request["split"]=="train"
    with pytest.raises(ValueError):task_request(train,validation.tasks[0],tmp_path,train.session_prefix+"probe")
    before=path.read_bytes()
    with pytest.raises(FileExistsError):write_recording_batch(template(),tmp_path)
    assert path.read_bytes()==before

def test_extra_pitch_policy_cannot_silently_relax_older_batch(tmp_path):
    (tmp_path/"configs").mkdir()
    path=write_recording_batch(template(),tmp_path)
    m=json.loads(path.read_text(encoding="utf-8"))
    m.pop("view_policy")
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="normal-view"):load_batch(path,tmp_path)


@pytest.mark.parametrize("axis", ["yaw_bins", "pitch_bins"])
def test_same_number_of_bins_cannot_change_physical_angles(axis):
    c=template()
    c[axis]=[-12,-4,-2,-.5,0,.5,2,4,12]
    with pytest.raises(ValueError,match="contract mismatch"):
        make_panel(c,split="train")
    with pytest.raises(ValueError,match="contract mismatch"):
        require_sequence_contract(contract(c))

