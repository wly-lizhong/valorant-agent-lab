import json
from dataclasses import replace

import pytest

from valorant_lab.capture_presets import PRESETS, completed_presets, preset_request
from valorant_lab.env import ROOT
from valorant_lab.scenario import contract, digest, load_scenario


def test_presets_preserve_training_contract_and_lock_partition():
    expected = contract(load_scenario(ROOT / "configs/lotus_shooting.json"))
    assert len(PRESETS) == len({p.seed for p in PRESETS}) == 8
    for p in PRESETS:
        request = preset_request(p, ROOT)
        assert request["split"] == "train" and request["seed"] < 100000
        assert request["case"] is None
        assert contract(load_scenario(request["scenario"])) == expected
    with pytest.raises(ValueError):
        preset_request(replace(PRESETS[0], seed=200146), ROOT)


def test_clear_variants_change_enemy_presence_only():
    for side in ("left", "right"):
        combat = load_scenario(ROOT / f"configs/lotus_capture_{side}.json")
        clear = load_scenario(ROOT / f"configs/lotus_capture_clear_{side}.json")
        assert combat.pop("enemy_probability") == 1.0
        assert clear.pop("enemy_probability") == 0.0
        combat.pop("id"); clear.pop("id")
        assert combat == clear


def test_progress_excludes_validation_synthetic_incomplete_and_changed_scene(tmp_path):
    configs = tmp_path / "configs"; configs.mkdir()
    for name in {p.scenario for p in PRESETS}:
        (configs / (name + ".json")).write_bytes((ROOT / "configs" / (name + ".json")).read_bytes())
    for index, override in enumerate(({}, {"source": "script_test"}, {"split": "validation"},
                                     {"complete": False}, {"accepted": False}, {"scenario_hash": "changed"})):
        p = PRESETS[index]
        item = dict(source="human", split="train", complete=True, accepted=True,
                    engine_seed=p.seed, scenario_hash=digest(load_scenario(configs / (p.scenario + ".json"))))
        item.update(override)
        directory = tmp_path / "runs/demonstrations-v215" / f"episode-{index}"
        directory.mkdir(parents=True)
        (directory / "episode.json").write_text(json.dumps(item), encoding="utf-8")
    assert completed_presets(tmp_path) == {PRESETS[0].title}
