from __future__ import annotations
from collections import deque
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .corrections import enqueue_failure, load_case, update_case
from .dataset import sha256, split_seed, write_json
from .env import ValorantEnv
from .scenario import FRAME_STACK, load_scenario, require_contract
from .policy_actions import PolicyActions, selection_settings


def stack_frame(history, frame, *, initial_padding="zero"):
    if initial_padding not in ("zero", "repeat-first"):
        raise ValueError("Unknown initial history padding")
    if not history:
        history.extend((np.zeros_like(frame) if initial_padding == "zero" else frame.copy())
                       for _ in range(FRAME_STACK - 1))
    history.append(frame)
    return np.concatenate(list(history), axis=2).transpose(2, 0, 1)


def evaluate(args):
    selection = selection_settings(args)
    history_padding = getattr(args, "history_padding", "zero")
    if history_padding not in ("zero", "repeat-first"):
        raise ValueError("Unknown initial history padding")
    if args.queue and args.split != "train":
        raise ValueError("Only --split train may generate correction tasks; dev remains held out")
    if args.case and args.split != "train":
        raise ValueError("Correction cases belong to training-bank diagnostics")
    if args.queue and getattr(args, "realtime", False):
        raise ValueError("Takeover tasks require reliable fixed-step rollouts; realtime traces cannot be issued")
    if args.queue and history_padding != "zero":
        raise ValueError("Takeover tasks require the accepted zero-padded history contract")
    if args.queue and args.case:
        raise ValueError("Issue takeover tasks from complete model rollouts, not from another case's mixed prefix")
    if args.queue and getattr(args, "workers", 1) > 1:
        raise ValueError("Takeover correction tasks require --workers 1 to retain the complete replay evidence")
    if not args.case and args.seed + args.episodes > 100000:
        raise ValueError("Evaluation seed range would cross the split boundary")
    if getattr(args, "workers", 1) > 1:
        from .evaluation_parallel import evaluate_parallel
        return evaluate_parallel(args)
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(args.cpu_threads)
    case = load_case(args.case) if args.case else None
    if case and case.get("replay") == "action_prefix_v1" and (args.realtime or history_padding != "zero"):
        raise ValueError("Takeover evaluation requires fixed steps and zero-padded history")
    output = Path(args.output)
    if (output / "report.json").exists() or any(output.glob("episode-*")):
        raise FileExistsError("Use a fresh evaluation output; previous results are retained")
    output.mkdir(parents=True, exist_ok=True)
    scenario = args.scenario
    if case:
        scenario = output / "case-scenario.json"
        write_json(scenario, case["scenario"])
    config = load_scenario(scenario)
    model_meta = require_contract(args.model, config)
    model = PPO.load(args.model, device=args.device)
    model_hash = sha256(Path(args.model))
    diagnostic_options = None
    if getattr(args, "diagnostics", False):
        from .gameplay_diagnostics import EpisodeDiagnostics
        diagnostic_options = {"frame_limit": getattr(args, "diagnostic_frames", 24),
                              "interval": getattr(args, "diagnostic_interval", 40)}
        EpisodeDiagnostics(output, config, **diagnostic_options)  # Validate before launching the engine.
    results = []
    with ValorantEnv(scenario, realtime=args.realtime) as env:
        for episode in range(1 if case else args.episodes):
            engine_seed = case["engine_seed"] if case else split_seed(args.split, args.seed + episode)
            selector = PolicyActions(model, selection, engine_seed)
            frame, info = env.reset(options={"engine_seed": engine_seed})
            # Training-bank diagnostics are distinct from every held-out evaluation.
            from .scenario import digest
            overlap = any(e["case_key"] == digest([config, engine_seed]) and e["split"] == "train"
                          for e in model_meta.get("episodes", []))
            if args.split != "train" and overlap:
                raise ValueError("Evaluation case occurs in this model's training data")
            history = deque(maxlen=FRAME_STACK)
            observation = stack_frame(history, frame, initial_padding=history_padding)
            initial_info = info
            trace, trace_rows, inference_ms, intervals = [], [], [], []
            total_reward = 0.
            directory = output / f"episode-{episode:04d}"
            directory.mkdir(exist_ok=True)
            diagnostics = EpisodeDiagnostics(directory, config, **diagnostic_options) if diagnostic_options else None
            Image.fromarray(frame).save(directory / "start.png")
            write_json(directory / "start-state.json", initial_info)
            frame_paths = {0: directory / "start.png"}
            started = time.monotonic()
            previous_received = started
            takeover_receipt = None
            prefix_rows = []
            if case and case.get("replay") == "action_prefix_v1":
                from .takeover import PREFIX_FILE, verify_takeover
                prefix = json.loads((Path(args.case).parent / PREFIX_FILE).read_text(encoding="utf-8"))
                for entry in prefix["actions"]:
                    frame, reward, terminated, truncated, info = env.step(np.asarray(entry["action"], dtype=np.int64))
                    trace.append(info)
                    total_reward += reward
                    prefix_rows.append({"observation_frame": entry["step"], "requested_action": entry["action"],
                                        "stage": "agent_replay", "reward": reward, "info": info})
                    observation = stack_frame(history, frame, initial_padding=history_padding)
                    if terminated or truncated:
                        failed = verify_takeover(args.case, info, list(history))
                        failed["errors"].append("prefix terminated before human/model continuation")
                        failed["usable"] = False
                        write_json(directory / "takeover-verification.json", failed)
                        write_json(directory / "takeover-prefix-failure.json", {"executed": prefix_rows})
                        for index, pixels in enumerate(history):
                            Image.fromarray(pixels).save(directory / f"takeover-observed-{index}.png")
                        raise RuntimeError("Takeover prefix became terminal; retaining evidence and refusing continuation")
                takeover_receipt = verify_takeover(args.case, info, list(history))
                write_json(directory / "takeover-verification.json", takeover_receipt)
                for index, pixels in enumerate(history):
                    Image.fromarray(pixels).save(directory / f"takeover-observed-{index}.png")
                if not takeover_receipt["usable"]:
                    write_json(directory / "takeover-prefix-failure.json", {"executed": prefix_rows})
                    raise RuntimeError("Takeover state or RGB history did not verify; see takeover-verification.json")
                previous_received = time.monotonic()
            with (directory / "trace.jsonl").open("w", encoding="utf-8") as log:
                for row in prefix_rows:
                    log.write(json.dumps(row) + "\n")
                    trace_rows.append(row)
                while True:
                    before_frame, before_info = frame, info
                    begin = time.monotonic()
                    if diagnostics:
                        action, decision = selector.predict_with_diagnostics(observation)
                    else:
                        action, decision = selector.predict(observation), None
                    infer = (time.monotonic() - begin) * 1000
                    frame, reward, terminated, truncated, info = env.step(action)
                    received = time.monotonic()
                    inference_ms.append(infer)
                    intervals.append((received - previous_received) * 1000)
                    previous_received = received
                    trace.append(info)
                    total_reward += reward
                    row = {"observation_frame": len(trace) - 1, "requested_action": action.tolist(),
                                          "inference_ms": infer, "received_seconds": received - started,
                                          "reward": reward, "info": info}
                    if diagnostics:
                        row["policy"] = decision
                        diagnostics.record(len(trace) - 1, before_frame, action, before_info, info, decision)
                    log.write(json.dumps(row) + "\n")
                    trace_rows.append(row)
                    # A queue request preserves the actual observations needed for a
                    # later four-frame takeover; sparse diagnostic screenshots cannot
                    # replace them or reconstruct unobserved intermediate history.
                    if args.save_frames or args.queue:
                        saved_frame = directory / f"frame-{len(trace):06d}.png"
                        Image.fromarray(frame).save(saved_frame)
                        frame_paths[len(trace)] = saved_frame
                    observation = stack_frame(history, frame, initial_padding=history_padding)
                    if terminated or truncated:
                        break
            Image.fromarray(frame).save(directory / "final.png")
            period_ms = config["action_repeat"] / config["physics_hz"] * 1000
            p95 = float(np.percentile(inference_ms, 95))
            interval95 = float(np.percentile(intervals, 95))
            realtime_ok = (args.realtime and info.get("realtime_factor", 0) >= .9
                           and info.get("dropped_seconds", 1) < .05
                           and info.get("watchdog_releases", 1) == 0
                           and p95 <= period_ms and interval95 <= 2 * period_ms)
            record = {"engine_seed": engine_seed, "success": bool(info["is_success"]),
                      "engine_metadata": dict(getattr(env, "engine_metadata", {})),
                      "policy_sampling_seed": selector.sampling_seed,
                      "reward": total_reward, "termination_reason": info.get("termination_reason"),
                      "simulation_seconds": info["simulation_time"], "elapsed_seconds": time.monotonic() - started,
                      "inference_p95_ms": p95, "observation_interval_p95_ms": interval95,
                      "realtime_timing_pass": bool(realtime_ok),
                      "realtime_task_pass": bool(realtime_ok and info["is_success"]),
                      "training_overlap": overlap, "final": info}
            if diagnostics:
                record["diagnostics"] = diagnostics.finish(frame, info)
            if takeover_receipt is not None:
                record["takeover_verification"] = takeover_receipt
                record["model_continuation_start_step"] = case["takeover_step"]
            if args.queue and not info["is_success"]:
                from .takeover import identities
                write_json(directory / "replay-source.json", {
                    "schema": "valorant-replay-source-v1", "split": args.split,
                    "engine_seed": engine_seed, "source_model_hash": model_hash,
                    "clock": "lockstep", "initial_state": initial_info,
                    "complete_trace_file": "trace.jsonl", "history_padding": history_padding,
                    **identities(config, initial_info.get("visual_revision"))})
                try:
                    record["correction_case"] = str(enqueue_failure(
                        args.queue, config, engine_seed, trace_rows, frame, split=args.split,
                        model_hash=model_hash, initial_state=initial_info, frames=frame_paths,
                        source_type="script_test" if model_meta.get("test_only", False) else "model_rollout"))
                except ValueError as error:
                    # A normal evaluation can finish even when its evidence is not
                    # sufficient for a reliable task. Never downgrade to a seed restart.
                    record["correction_rejected"] = str(error)
            if case:
                changes = {"last_model_result": record, "last_model_hash": model_hash}
                if info["is_success"]:
                    changes["status"] = "model_passed_once"
                update_case(args.case, **changes)
            results.append(record)
    report = {"model_sha256": model_hash, "model_test_only": model_meta.get("test_only", False),
              "purpose": "training_diagnostics" if args.split == "train" else "heldout_evaluation",
              "diagnostics_enabled": bool(diagnostic_options),
              "action_selection": selection,
              "history_padding": history_padding,
              "split": args.split, "clock": "realtime" if args.realtime else "lockstep",
              "scenario": config, "success_rate": float(np.mean([r["success"] for r in results])),
              "realtime_task_pass_rate": float(np.mean([r["realtime_task_pass"] for r in results])),
              "episodes": results}
    write_json(output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("episodes", "scenario")}, indent=2), flush=True)
    return report
