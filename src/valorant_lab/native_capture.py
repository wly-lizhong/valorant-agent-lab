"""Native Godot human capture and strict conversion to the existing BC dataset."""
from __future__ import annotations
import gzip
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import uuid
import numpy as np
from PIL import Image
from .env import ROOT, validate_assets, validate_runtime
from .scenario import load_scenario, digest, validate_scenario, contract
from .dataset import EpisodeWriter, split_seed, sha256, write_json, validate_native_alignment, validate_seed_split
from .corrections import load_case, update_case


def _takeover_case(job, request, config):
    """Only a hash-verified local task copy may describe replay context."""
    if not request.get("takeover_case_sha256"):
        return None
    from .takeover import load_takeover_case
    path = Path(job) / "task/case.json"
    if sha256(path) != request["takeover_case_sha256"]:
        raise ValueError("Takeover case changed after recording started")
    case = load_takeover_case(path)
    if (request["split"] != "train" or case["engine_seed"] != request["engine_seed"]
            or case["id"] != request.get("case_id") or case["scenario"] != config):
        raise ValueError("Takeover source scenario/seed identity mismatch")
    return case


def _takeover_provenance(job, request, case):
    raw = Path(job) / "capture"
    verdict = raw / "takeover-verdict.json"
    verification = json.loads(verdict.read_text(encoding="utf-8")) if verdict.is_file() else None
    handoff = raw / "takeover-handoff.json"
    events = [json.loads(handoff.read_text(encoding="utf-8"))] if handoff.is_file() else []
    provenance = {
        "case_id": case["id"], "case_sha256": request["takeover_case_sha256"],
        "source_split": "train", "source_engine_seed": case["engine_seed"],
        "source_scenario_hash": digest(case["scenario"]),
        "source_case_key": digest([case["scenario"], case["engine_seed"]]),
        "source_type": case["source_type"], "source_model_hash": case["source_model_hash"],
        "takeover_step": case["takeover_step"],
        "prefix_sha256": case["files"]["replay-prefix.json"],
        "reference_sha256": case["files"]["takeover-reference.json"],
        "verification": verification, "events": events,
    }
    if case.get("quality_failure") is not None:
        provenance.update(quality_failure=case["quality_failure"],
                          source_final=case["source_final"],
                          source_trace_sha256=case["source_trace_sha256"])
    if case.get("source_controller") is not None:
        provenance["source_controller"] = case["source_controller"]
    return provenance


def _check_native_handoff(correction, before):
    events = correction["events"]
    if len(events) != 1:
        raise ValueError("Missing native control handoff receipt")
    event = events[0]
    if (event.get("schema") != "valorant-native-handoff-v1"
            or event.get("simulation_steps") != 0
            or event.get("input_released") is not True
            or event.get("physical_controls_released") is not True
            or event.get("takeover_step") != correction["takeover_step"]):
        raise ValueError("Invalid native control handoff")
    # These states come from the same paused engine instance, so all simulation
    # fields must be identical. Only diagnostics tied to wall/render time may vary.
    ignored = {"wall_seconds", "realtime_factor", "frame_id", "dropped_seconds"}
    first, resumed = event["before"], event["after"]
    if ({k: v for k, v in first.items() if k not in ignored}
            != {k: v for k, v in resumed.items() if k not in ignored}
            or any(before.get(k) != v for k, v in resumed.items() if k not in ignored)):
        raise ValueError("World advanced or inputs changed during control handoff")


def _check_takeover_final(manifest, last_after):
    """A save flag cannot turn an unfinished trajectory into a successful expert."""
    # Per-action reward terms are consumed after the row is written. They are
    # diagnostics, not world state; the saved end state legitimately has {}.
    ignored = {"wall_seconds", "realtime_factor", "frame_id", "dropped_seconds", "reward_terms"}
    if last_after is None:
        if manifest.get("accepted"):
            raise ValueError("Empty takeover cannot be a successful demonstration")
        return
    final = manifest["final"]
    if any(final.get(k) != v for k, v in last_after.items() if k not in ignored):
        raise ValueError("Takeover final manifest differs from last executed state")
    if manifest.get("accepted") and (manifest.get("complete") is not True
            or last_after.get("is_success") is not True
            or last_after.get("termination_reason") != "success"):
        raise ValueError("Takeover acceptance requires an actual successful terminal step")


def _wait_native(process, job, case, *, timeout=None):
    """Small local file handshake; never policy inference, remote control or an LLM loop."""
    started, checked = time.monotonic(), False
    raw = Path(job) / "capture"
    sharing_first = None
    sharing_errors = 0
    try:
        while process.poll() is None:
            observed = raw / "takeover-observed.json"
            if case and not checked and observed.is_file():
                from .takeover import verify_takeover
                try:
                    data = json.loads(observed.read_text(encoding="utf-8"))
                    names = [f"takeover-history-{i}.png" for i in range(4)]
                    if (data.get("schema") != "valorant-native-takeover-observed-v1"
                            or data.get("history") != names
                            or data.get("simulation_paused") is not True
                            or data.get("pending_action_released") is not True):
                        raise ValueError("Invalid native takeover checkpoint")
                    frames = []
                    for name in names:
                        with Image.open(raw / name) as picture:
                            frames.append(np.asarray(picture).copy())
                    verification = verify_takeover(Path(job) / "task/case.json", data["state"], frames)
                    write_json(raw / "takeover-verdict.json", verification)
                    checked = True
                except PermissionError as exc:
                    # A short Windows sharing lock is availability, not a failed
                    # simulation check. Retry while the engine is still paused.
                    sharing_errors += 1
                    if sharing_first is None:
                        sharing_first = {"time": time.monotonic(), "error": str(exc)}
                    if time.monotonic() - sharing_first["time"] >= 30:
                        raise TimeoutError("Native takeover file stayed unavailable for 30 seconds") from exc
            if timeout is not None and time.monotonic() - started > timeout:
                raise subprocess.TimeoutExpired(process.args, timeout)
            time.sleep(.05)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=5)
        if sharing_first is not None:
            write_json(Path(job) / "takeover-io.json", {
                "permission_retries": sharing_errors, "first_error": sharing_first["error"],
                "receipt_written": checked, "elapsed_seconds": time.monotonic() - started})


def local_config(root=ROOT):
    root = Path(root)
    path = root / ("local.windows.json" if os.name == "nt" else "local.linux.json")
    if not path.is_file():
        path = root / "local.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def import_capture(job, output):
    job, output = Path(job), Path(output)
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    validate_seed_split(request.get("split"), request.get("engine_seed"))
    config = load_scenario(job / "scenario.json")
    takeover_case = _takeover_case(job, request, config)
    correction = _takeover_provenance(job, request, takeover_case) if takeover_case else None
    raw = job / "capture"
    manifest = json.loads((raw / "native.json").read_text(encoding="utf-8"))
    if (manifest.get("schema") != "valorant-native-v1" or manifest.get("source") not in ("human", "script_test")
            or request.get("engine_contract") != contract(config)
            or manifest.get("engine") != contract(config)["engine"]
            or manifest.get("completion_rule", "ordered_waypoints") != config.get("completion_rule", "ordered_waypoints")
            or manifest.get("engine_seed") != request["engine_seed"]
            or request["split"] not in ("train", "validation")
            or type(manifest.get("steps")) is not int or not 0 <= manifest["steps"] <= config["max_steps"]):
        raise ValueError("Invalid native capture manifest")
    rows_path = raw / "steps.jsonl"
    identity = [request, config, manifest, sha256(rows_path)]
    if correction:
        # A previous import must not hide changed local RGB or changed handoff
        # evidence. The first-human receipt is derived below, not an input ID.
        identity.extend([correction, [sha256(raw / f"frame-{i:06d}.rgb.gz")
                                     for i in range(manifest["steps"]) ]])
    capture_id = digest(identity)
    for existing in output.glob("episode-*/episode.json"):
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if previous.get("native_capture_id") == capture_id:
            return existing.parent
    writer = EpisodeWriter(output, config, request["engine_seed"], source=manifest["source"],
                           split=request["split"], case_id=request.get("case_id"),
                           **({"correction": correction} if correction else {}))
    writer.manifest.update(native_capture_id=capture_id, collection={"transport": "native_window_v1",
        "alignment": "rendered_pre_action_v1", "input": "scenario_action_bins", "physics_hz": 60,
        "visual_revision": manifest.get("visual_revision")})
    if request.get("recording_session_id"):
        writer.manifest["recording_session_id"] = request["recording_session_id"]
    if "performance" in manifest:
        writer.manifest["collection"]["performance"] = manifest["performance"]
    try:
        frame_size = config["width"] * config["height"] * 3
        count = 0
        last_after = None
        history = []
        prefix = None
        if correction:
            prefix = json.loads((job / "task/replay-prefix.json").read_text(encoding="utf-8"))["actions"]
        with rows_path.open(encoding="utf-8-sig") as stream:
            for index, line in enumerate(stream):
                if index >= config["max_steps"]:
                    raise ValueError("Too many native steps")
                row = json.loads(line)
                if row["index"] != index or row["before"]["step"] != index:
                    raise ValueError("Native step order mismatch")
                validate_native_alignment(config, row["before"], row["after"], row["timing"],
                    replay_context=bool(correction and index < correction["takeover_step"]
                                        and row.get("phase") == "agent_replay"))
                with gzip.open(raw / f"frame-{index:06d}.rgb.gz", "rb") as f:
                    pixels = f.read(frame_size + 1)
                if len(pixels) != frame_size:
                    raise ValueError("Native pixel length mismatch")
                frame = np.frombuffer(pixels, np.uint8).reshape(config["height"], config["width"], 3)
                history.append(frame.copy()); history = history[-4:]
                if correction:
                    k = correction["takeover_step"]
                    expected_role = "agent_replay" if index < k else "human_correction"
                    if row.get("phase") != expected_role:
                        raise ValueError("Native replay/expert phase order mismatch")
                    if index < k and (row["action"] != prefix[index]["action"]
                                      or row["after"].get("action_applied") != prefix[index]["action"]):
                        raise ValueError("Native replay did not execute the saved action prefix")
                    if index == k:
                        from .takeover import verify_takeover
                        _check_native_handoff(correction, row["before"])
                        # Re-check the REAL first expert observation/history, after menus
                        # and mouse capture changed, instead of trusting a pre-handoff PNG.
                        actual = verify_takeover(job / "task/case.json", row["before"], history)
                        write_json(raw / "takeover-first-human-verification.json", actual)
                        if not actual["usable"]:
                            writer.issue("takeover_first_human_mismatch")
                        writer.manifest["correction"]["first_human_verification"] = actual
                    writer.append(frame, np.asarray(row["action"]), before=row["before"], after=row["after"],
                                  timing=row["timing"], role=expected_role)
                else:
                    if row.get("phase", "human") != "human":
                        raise ValueError("Replay context is missing takeover provenance")
                    writer.append(frame, np.asarray(row["action"]), before=row["before"], after=row["after"], timing=row["timing"])
                count += 1
                last_after = row["after"]
        if count != manifest["steps"]:
            raise ValueError("Native step count mismatch")
        for issue in manifest.get("quality_issues", []):
            writer.issue(str(issue))
        if correction:
            _check_takeover_final(manifest, last_after)
            native_takeover = manifest.get("takeover") or {}
            if (native_takeover.get("verified") is not True or native_takeover.get("resumed") is not True
                    or native_takeover.get("takeover_step") != correction["takeover_step"]
                    or count <= correction["takeover_step"]):
                writer.issue("takeover_not_verified")
        return writer.finish(manifest["final"], accepted=manifest.get("accepted") is True,
                             complete=manifest.get("complete") is True)
    finally:
        if not writer.closed:
            writer.issue("native_import_failed")
            writer.finish({}, accepted=False, complete=False)


def record_native(*, scenario, output=None, seed=42, split="train",
                  case=None, root=ROOT, script_test=False, test_steps=None, recording_session_id=None):
    root = Path(root)
    # The source checkout and the user's recording root can be different.
    output = root / "runs/demonstrations-v215" if output is None else Path(output)
    correction = load_case(case) if case else None
    config = correction["scenario"] if correction else load_scenario(scenario)
    validate_scenario(config)
    if correction and split != "train":
        raise ValueError("Correction tasks belong to training only")
    takeover = correction and correction.get("replay") == "action_prefix_v1"
    if takeover and correction["source_type"] == "script_test" and not script_test:
        raise ValueError("工程测试题不能录成真人训练示范，请选择模型发出的训练纠错题。")
    engine_seed = correction["engine_seed"] if correction else split_seed(split, seed)
    local = local_config(root)
    validate_runtime(local)
    if config.get("require_real_map", True):
        validate_assets(Path(local["maps_dir"]), config["map"])
    job = root / "runs/native" / ("capture-" + uuid.uuid4().hex[:16])
    job.mkdir(parents=True)
    write_json(job / "scenario.json", config)
    request = {"engine_seed": engine_seed, "split": split, "engine_contract": contract(config),
               "case_id": correction["id"] if correction else None}
    if recording_session_id is not None:
        if not isinstance(recording_session_id, str) or not 1 <= len(recording_session_id) <= 100:
            raise ValueError("Invalid recording session")
        request["recording_session_id"] = recording_session_id
    if takeover:
        task = job / "task"; task.mkdir()
        for name in ["case.json", *correction["files"]]:
            shutil.copyfile(Path(case).parent / name, task / name)
        from .takeover import load_takeover_case
        load_takeover_case(task / "case.json")
        request["takeover_case_sha256"] = sha256(task / "case.json")
    write_json(job / "request.json", request)
    env = os.environ.copy()
    dotnet = Path(local["dotnet"]).parent
    env.update(DOTNET_ROOT=str(dotnet), DOTNET_CLI_TELEMETRY_OPTOUT="1",
               PATH=str(dotnet) + os.pathsep + env.get("PATH", ""))
    args = [local["godot"], "--path", local["project"], "--rendering-method", "gl_compatibility",
            "--audio-driver", "Dummy", "--resolution", f'{config["render_width"]}x{config["render_height"]}',
            "--windowed", "--", "--dev", "--data-dir", str(job / "settings"),
            "--agent-config", str(job / "scenario.json"), "--agent-human", str(job / "capture"),
            "--agent-seed", str(engine_seed)]
    if local.get("maps_dir"):
        args += ["--maps-dir", local["maps_dir"]]
    if script_test:
        args.append("--agent-human-test")
        if test_steps is not None:
            if type(test_steps) is not int or not 1 <= test_steps <= config["max_steps"]:
                raise ValueError("Invalid native test step limit")
            args += ["--agent-human-test-steps", str(test_steps)]
    if takeover:
        args += ["--agent-takeover-prefix", str(job / "task/replay-prefix.json")]
    with (job / "engine.log").open("wb") as log:
        process = subprocess.Popen(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        _wait_native(process, job, takeover, timeout=180 if script_test else None)
    episode = import_capture(job, output)
    result = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if correction and result["accepted"]:
        update_case(case, status="demonstrated", demonstration=episode.name)
    return episode


def run(args):
    print(record_native(scenario=args.scenario, output=args.output, seed=args.seed,
                        split=args.split, case=args.case), flush=True)
