"""Real-map engineering QA only: scripted source and tail can never be expert data.

This does not load the 65k policy, imitate a person, or claim learning improvement.
Run only locally, with no other native recording open.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid
import traceback

import numpy as np

from valorant_lab.dataset import expert_sample_indices, sha256, write_json
from valorant_lab.env import ROOT, ValorantEnv
from valorant_lab.native_capture import record_native
from valorant_lab.scenario import load_scenario, noop
from valorant_lab.takeover import create_takeover_case


def check(output: Path, scenario: Path):
    output.mkdir(parents=True, exist_ok=False)
    config = load_scenario(scenario)
    # Keep the real course rules. Only shorten the engineering run's time limit.
    config["max_steps"] = 160
    write_json(output / "scenario.json", config)
    frames, trace = {}, []
    k = 12
    with ValorantEnv(output / "scenario.json") as env:
        frames[0], initial = env.reset(options={"engine_seed": 42})
        for i in range(k + 4):
            action = np.asarray(noop(config), dtype=np.int64)
            action[0] = 1
            action[3] = 5 if i < 6 else 3
            action[4] = 3  # A deliberately unrecovered high view, not a policy rollout.
            action[6] = int(i >= 6)  # Held fire must be released at handoff.
            frame, _, done, truncated, info = env.step(action)
            frames[i + 1] = frame
            trace.append({"observation_frame": i, "info": info})
            if done or truncated:
                raise AssertionError("Engineering source terminated before handoff")
        write_json(output / "source.json", {"source_type": "script_test", "initial": initial,
                   "trace": trace, "engine_metadata": env.engine_metadata})
    case = create_takeover_case(output / "cases", config, 42, trace, frames,
        initial_state=initial, split="train", model_hash=sha256(Path(__file__)),
        takeover_step=k, source_type="script_test")
    episode = record_native(scenario=output / "scenario.json", case=case,
        output=output / "demonstrations", script_test=True, test_steps=k + 12)
    meta = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "valorant-demo-v2"
    assert meta["source"] == "script_test" and not meta["accepted"]
    assert meta["correction"]["verification"]["usable"], meta["correction"]["verification"]
    first = meta["correction"]["first_human_verification"]
    assert first["usable"], first
    assert meta["segments"] == [
        {"start": 0, "end": k, "role": "agent_replay"},
        {"start": k, "end": k + 12, "role": "human_correction"}]
    assert not len(expert_sample_indices([(episode, meta)])), "QA must never supervise an expert"
    assert meta["final"]["shots"] == first["observed_state"]["shots"], "Replay fire leaked into scripted tail"
    result = {"schema": "valorant-takeover-engineering-qa-v1", "passed": True,
              "source_type": "script_test", "model_loaded": False,
              "case": str(case.relative_to(ROOT)), "episode": str(episode.relative_to(ROOT)),
              "takeover_step": k, "total_steps": meta["steps"],
              "expert_samples": 0, "accepted_for_training": False,
              "state_metrics": first["state_metrics"], "image_metrics": first["image_metrics"],
              "handoff": meta["correction"]["events"],
              "not_verified": ["65k genuine model failure", "human input feel",
                               "Windows/Linux replay", "BC learning effect"]}
    write_json(output / "result.json", result)
    print(json.dumps({"passed": True, "result": str(output / "result.json")}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=ROOT / "runs" / ("takeover-qa-" + uuid.uuid4().hex[:8]))
    parser.add_argument("--scenario", type=Path, default=ROOT / "configs/lotus_recovery.json")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        check(output, args.scenario.resolve())
    except Exception as exc:
        if output.is_dir() and not (output / "failure.json").exists():
            write_json(output / "failure.json", {"passed": False, "source_type": "script_test",
                "error": str(exc), "traceback": traceback.format_exc()})
        raise
