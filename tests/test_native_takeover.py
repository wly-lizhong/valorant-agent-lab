"""Disposable synthetic fixtures for the native handoff/import contract."""
import gzip
import json
import shutil
from pathlib import Path
from argparse import Namespace

import numpy as np
import pytest
from PIL import Image

from test_takeover_cases import state, make_case, config
from valorant_lab import native_capture
from valorant_lab.dataset import (DemonstrationDataset, expert_sample_indices,
                                 load_episodes, sha256, write_json)
from valorant_lab.scenario import contract, noop
from valorant_lab.takeover import verify_takeover


def job_fixture(tmp_path, config, *, case_data=None):
    case, source_rows, frames = case_data or make_case(tmp_path, config)
    task = tmp_path / "job/task"
    shutil.copytree(case.parent, task)
    job, raw = task.parent, task.parent / "capture"
    raw.mkdir()
    meta = json.loads(case.read_text(encoding='utf-8'))
    k = meta['takeover_step']
    initial = json.loads((case.parent/'replay-prefix.json').read_text(encoding='utf-8'))['initial_state']
    def source_state(step, **changes):
        value = dict(initial if step == 0 else source_rows[step-1]['info'])
        value.update(clock='native_fixed_step', **changes)
        return value
    write_json(job / "scenario.json", config)
    write_json(job / "request.json", {"engine_seed": 42, "split": "train", "case_id": meta["id"],
        "engine_contract": contract(config), "takeover_case_sha256": sha256(task / "case.json")})
    boundary = source_state(k)
    receipt = verify_takeover(task / "case.json", boundary, [frames[i] for i in range(k-3, k+1)])
    write_json(raw / "takeover-verdict.json", receipt)
    write_json(raw / "takeover-handoff.json", {"schema": "valorant-native-handoff-v1",
        "takeover_step": k, "simulation_steps": 0, "input_released": True,
        "physical_controls_released": True, "before": boundary, "after": boundary,
        "source": "human", "paused_seconds": 2.})
    rows = []
    for i in range(k+2):
        action = noop(config).tolist()
        action[0] = int(i >= k)
        prior = noop(config).tolist()
        prior[0] = int(i > k)
        rows.append({"index": i, "action": action,
            "before": source_state(i, action_applied=prior),
            "after": source_state(i + 1, action_applied=action),
            "phase": "agent_replay" if i < k else "human_correction",
            "timing": {"clock": "native_fixed_step", "alignment": "rendered_pre_action_v1",
                       "input_sampled": 10. + i * .05, "completed": 10.05 + i * .05,
                       "simulation_dt": .05}})
        with gzip.open(raw / f"frame-{i:06d}.rgb.gz", "wb") as f:
            f.write(frames[i].tobytes())
    rows[-1]["after"].update(is_success=True, termination_reason="success")
    (raw / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(raw / "native.json", {"schema": "valorant-native-v1", "source": "human",
        "engine": contract(config)["engine"], "engine_seed": 42, "steps": k+2,
        "completion_rule": config.get("completion_rule", "ordered_waypoints"),
        "visual_revision": "fixed-step-visuals-v4", "final": rows[-1]["after"],
        "accepted": True, "complete": True, "quality_issues": [],
        "takeover": {"verified": True, "resumed": True, "takeover_step": k}})
    return job, rows


def test_native_import_supervises_only_actual_human_with_local_history(tmp_path, config):
    job, _ = job_fixture(tmp_path, config)
    output = tmp_path / "demos"
    episode = native_capture.import_capture(job, output)
    assert native_capture.import_capture(job, output) == episode
    episodes = load_episodes(output, config)
    assert expert_sample_indices(episodes).tolist() == [5, 6]
    dataset = DemonstrationDataset(episodes)
    observation, action = dataset[0]
    assert len(dataset) == 2 and action[0] == 1
    assert observation[:, 0, 0].tolist() == [2] * 3 + [3] * 3 + [4] * 3 + [5] * 3


@pytest.mark.parametrize("problem", ["step", "yaw", "button", "phase", "prefix_action"])
def test_native_handoff_rejects_world_drift_and_prefix_relabel(tmp_path, config, problem):
    job, rows = job_fixture(tmp_path, config)
    raw = job / "capture"
    if problem in ("step", "yaw", "button"):
        p = raw / "takeover-handoff.json"
        event = json.loads(p.read_text())
        if problem == "button":
            event["physical_controls_released"] = False
        else:
            event["after"][problem] += 1
        write_json(p, event)
    else:
        if problem == "phase": rows[1]["phase"] = "human_correction"
        else: rows[1]["action"][0] = 1
        (raw / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        native_capture.import_capture(job, tmp_path / "demos")
    assert not load_episodes(tmp_path / "demos", config)


def test_changed_rgb_cannot_hide_behind_prior_import(tmp_path, config):
    job, _ = job_fixture(tmp_path, config)
    output = tmp_path / "demos"
    original = native_capture.import_capture(job, output)
    frame = np.full((config["height"], config["width"], 3), 250, np.uint8)
    with gzip.open(job / "capture/frame-000005.rgb.gz", "wb") as f:
        f.write(frame.tobytes())
    rejected = native_capture.import_capture(job, output)
    assert rejected != original
    meta = json.loads((rejected / "episode.json").read_text())
    assert not meta["accepted"] and "takeover_first_human_mismatch" in meta["quality_issues"]
    assert len(load_episodes(output, config)) == 1


def test_manifest_cannot_promote_unfinished_correction(tmp_path, config):
    job, rows = job_fixture(tmp_path, config)
    rows[-1]["after"].update(is_success=False, termination_reason="")
    (job / "capture/steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="last executed state"):
        native_capture.import_capture(job, tmp_path / "demos")
    assert not load_episodes(tmp_path / "demos", config)


def test_final_reward_diagnostics_may_be_consumed_after_last_tick():
    after = {"step": 7, "is_success": True, "termination_reason": "success",
             "reward_terms": {"progress": .2}}
    native_capture._check_takeover_final({"final": {**after, "reward_terms": {}},
        "accepted": True, "complete": True}, after)


def test_slow_verified_prefix_keeps_human_history_and_excludes_replay_labels(tmp_path, config):
    job, rows = job_fixture(tmp_path, config)
    for i, row in enumerate(rows[:5]):
        pause = 1.5 if i == 2 else 0.
        row['timing'].update(pacing='prefix_fixed_step_v1', paused_seconds=pause,
            replay_pause_before=1.5 if i > 2 else 0., replay_pause_after=1.5 if i >= 2 else 0.)
        row['timing']['completed'] += pause
    (job / 'capture/steps.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    result = native_capture.import_capture(job, tmp_path / 'demos')
    meta = json.loads((result / 'episode.json').read_text())
    assert meta['accepted'] and meta['expert_steps'] == 2
    dataset = DemonstrationDataset(load_episodes(tmp_path / 'demos', config))
    assert len(dataset) == 2
    assert dataset[0][0][:, 0, 0].tolist() == [2] * 3 + [3] * 3 + [4] * 3 + [5] * 3


@pytest.mark.parametrize('problem', ['human', 'unaccounted', 'nonfinite', 'over_budget', 'simulation', 'active_lag'])
def test_prefix_pause_cannot_bypass_human_quality_or_simulation_alignment(tmp_path, config, problem):
    job, rows = job_fixture(tmp_path, config)
    row = rows[5 if problem == 'human' else 2]
    row['timing'].update(pacing='prefix_fixed_step_v1', paused_seconds=1.5,
                        replay_pause_before=0., replay_pause_after=1.5)
    row['timing']['completed'] += 1.5
    if problem == 'unaccounted': row['timing']['replay_pause_after'] = 0.
    if problem == 'nonfinite': row['timing']['paused_seconds'] = float('nan')
    if problem == 'over_budget': row['timing']['replay_pause_after'] = 61.
    if problem == 'simulation': row['after']['simulation_time'] += .05
    if problem == 'active_lag': row['timing']['completed'] += .5
    (job / 'capture/steps.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='pause|timing'):
        native_capture.import_capture(job, tmp_path / 'demos')
    assert not load_episodes(tmp_path / 'demos', config)


def test_new_case_uses_native_entry_without_loading_pygame(monkeypatch, tmp_path, config):
    from valorant_lab import recording
    case, _, _ = make_case(tmp_path, config)
    called = []
    monkeypatch.setattr(native_capture, "record_native", lambda **kw: called.append(kw) or "native")
    args = Namespace(case=case, scenario=None, episodes=1, output=tmp_path, split="train", seed=42)
    assert recording.record(args) == "native"
    assert called[0]["case"] == case
    args.episodes = 2
    with pytest.raises(ValueError, match="每次录制一题"):
        recording.record(args)


def test_native_handshake_retries_temporary_windows_file_lock(monkeypatch, tmp_path, config):
    job, rows = job_fixture(tmp_path, config)
    raw = job / "capture"
    verdict = raw / "takeover-verdict.json"
    verdict.unlink()
    names = [f"takeover-history-{i}.png" for i in range(4)]
    for i, name in enumerate(names):
        Image.fromarray(np.full((config["height"], config["width"], 3), i + 2, np.uint8)).save(raw / name)
    observed = raw / "takeover-observed.json"
    write_json(observed, {"schema": "valorant-native-takeover-observed-v1",
        "history": names, "simulation_paused": True, "pending_action_released": True,
        "state": rows[5]["before"]})
    read_text = Path.read_text
    attempts = []
    def read(path, *args, **kw):
        if path == observed and not attempts:
            attempts.append(1)
            raise PermissionError("synthetic one-time sharing lock")
        return read_text(path, *args, **kw)
    class Process:
        returncode = 0
        args = ["synthetic"]
        def poll(self): return 0 if verdict.exists() else None
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(native_capture.time, "sleep", lambda _: None)
    native_capture._wait_native(Process(), job, True, timeout=2)
    assert json.loads(verdict.read_text())["usable"]
    assert json.loads((job / "takeover-io.json").read_text())["permission_retries"] == 1


def test_native_handshake_file_lock_has_a_fixed_timeout(monkeypatch, tmp_path, config):
    job, _ = job_fixture(tmp_path, config)
    observed = job / "capture/takeover-observed.json"
    write_json(observed, {})
    clock = iter(range(0, 1000, 10))
    read_text = Path.read_text
    def locked(path, *args, **kw):
        if path == observed:
            raise PermissionError("synthetic persistent sharing lock")
        return read_text(path, *args, **kw)
    class Process:
        returncode = None
        args = ["synthetic"]
        terminated = False
        def poll(self): return self.returncode
        def terminate(self): self.terminated = True; self.returncode = -1
        def wait(self, **kw): return self.returncode
    process = Process()
    monkeypatch.setattr(Path, "read_text", locked)
    monkeypatch.setattr(native_capture.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(native_capture.time, "sleep", lambda _: None)
    with pytest.raises(TimeoutError, match="30 seconds"):
        native_capture._wait_native(process, job, True, timeout=180)
    assert process.terminated
    assert not json.loads((job / "takeover-io.json").read_text())["receipt_written"]
