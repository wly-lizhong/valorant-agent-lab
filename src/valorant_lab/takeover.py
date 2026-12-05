"""Fail-closed, fixed-step correction tasks at an observed model failure state.

``takeover_step=k`` means actions 0..k-1 have run.  The first expert action
is action k, observed through frames k-3..k.  State diagnostics are verifier
inputs only; policy inputs remain the four RGB observations.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from PIL import Image

from .dataset import sha256, validate_seed_split, write_json
from .scenario import action_sizes, contract, digest, noop, validate_scenario


SCHEMA = "valorant-correction-v3"
PREFIX_FILE = "replay-prefix.json"
REFERENCE_FILE = "takeover-reference.json"
HISTORY_FILES = tuple(f"history-{i}.png" for i in range(4))
PAYLOAD_FILES = (PREFIX_FILE, REFERENCE_FILE, *HISTORY_FILES)
ROOT = Path(__file__).resolve().parents[2]
LIMITS = {
    "position_m": .02, "angle_degrees": .05, "velocity_m_s": .02,
    "speed_m_s": .02, "simulation_seconds": .002, "timer_seconds": .002,
    "health": .01, "rgb_mae": 3., "rgb_p99": 16.,
    "rgb_changed_pixel_fraction": .02, "rgb_changed_channel_threshold": 16,
    "rgb_max_tile_mae": 8., "rgb_tile_grid": 8,
}
VALIDATION_NOTE = ("Conservative engineering tolerances; cross-platform rendering has not "
                   "been accepted. Both state and all four RGB comparisons must pass.")
QUALITY_KIND = "stationary_no_enemy_v1"
QUALITY_RULE = {"minimum_seconds": 3., "max_speed_m_s": .1, "max_displacement_m": .02}
EXACT_FIELDS = (
    "scenario", "family", "map", "mode", "visual_revision", "seed", "step",
    "accurate", "ammo", "reserve", "reloading", "shots", "hits", "kills",
    "moving_shots", "waypoint", "enemies_spawned", "grounded", "crouching",
    "is_success", "termination_reason", "action_applied",
)
NUMBER_FIELDS = ("yaw", "pitch", "view_yaw", "view_pitch", "speed", "hp", "shield",
                 "reload_left", "equip_left", "simulation_time")
BOOL_FIELDS = ("accurate", "reloading", "grounded", "crouching", "is_success")
INT_FIELDS = ("seed", "step", "ammo", "reserve", "shots", "hits", "kills",
              "moving_shots", "waypoint", "enemies_spawned")
TEXT_FIELDS = ("scenario", "family", "map", "mode", "visual_revision", "termination_reason")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _vector(value):
    return isinstance(value, list) and len(value) == 3 and all(_finite(x) for x in value)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _plain_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or non-ordinary takeover file: {path.name}")


def _action(value, config):
    return (isinstance(value, list) and len(value) == 8
            and all(type(v) is int and 0 <= v < n for v, n in zip(value, action_sizes(config))))


def validate_state(state, config, engine_seed, *, step=None, live=False):
    """Reject partial old diagnostics instead of inventing absent simulator state."""
    if not isinstance(state, dict):
        raise ValueError("Takeover state must be an object")
    required = set(EXACT_FIELDS) | set(NUMBER_FIELDS) | {"position", "velocity", "enemy_states", "clock"}
    missing = sorted(required - state.keys())
    if missing:
        raise ValueError("Incomplete takeover state: " + ", ".join(missing))
    if (any(type(state[k]) is not bool for k in BOOL_FIELDS)
            or any(type(state[k]) is not int or state[k] < 0 for k in INT_FIELDS)
            or any(not isinstance(state[k], str) for k in TEXT_FIELDS)
            or any(not _finite(state[k]) for k in NUMBER_FIELDS)
            or not _vector(state["position"]) or not _vector(state["velocity"])
            or not _action(state["action_applied"], config)):
        raise ValueError("Invalid takeover state field types or non-finite values")
    if (state["clock"] not in ("lockstep", "native_fixed_step")
            or state["scenario"] != config["id"] or state["map"] != config["map"]
            or state["family"] != config.get("family", "navigation-selftest")
            or state["mode"] != config.get("mode", "navigation")
            or state["seed"] != engine_seed or not state["visual_revision"]
            or (step is not None and state["step"] != step)):
        raise ValueError("Takeover state identity, step or fixed-step clock mismatch")
    expected_time = state["step"] * config["action_repeat"] / config["physics_hz"]
    if abs(state["simulation_time"] - expected_time) > LIMITS["simulation_seconds"]:
        raise ValueError("Takeover state has irregular simulation timing")
    if state.get("watchdog_releases", 0) != 0:
        raise ValueError("Takeover source has watchdog releases")
    enemies = state["enemy_states"]
    if not isinstance(enemies, list) or len(enemies) != state["enemies_spawned"] or len(enemies) > 8:
        raise ValueError("Incomplete takeover enemy states")
    for index, enemy in enumerate(enemies):
        if (not isinstance(enemy, dict) or enemy.get("index") != index
                or type(enemy.get("index")) is not int
                or type(enemy.get("exists")) is not bool or type(enemy.get("dead")) is not bool
                or not _finite(enemy.get("hp")) or not _finite(enemy.get("yaw"))
                or not _vector(enemy.get("position")) or not _vector(enemy.get("velocity"))
                or type(enemy.get("variant")) is not int):
            raise ValueError("Incomplete or invalid takeover enemy state")
    if live and (state["hp"] <= 0 or state["termination_reason"] or state["is_success"]
                 or state["step"] >= config["max_steps"]):
        raise ValueError("Cannot take over dead, terminal or completed states")
    return state


def identities(config, visual_revision):
    lock = _read(ROOT / "dependencies.lock.json")
    assets = lock["assets"]
    if config["map"] != assets["map"]:
        raise ValueError("Map has no pinned identity for reliable takeover")
    return {
        "scenario_hash": digest(config),
        "engine_identity": {"engine": contract(config)["engine"],
                            "upstream_sha256": lock["upstream"]["sha256"],
                            "visual_revision": visual_revision},
        "map_identity": {"map": assets["map"], "bundle_sha256": assets["bundle_sha256"],
                         "files_digest": digest(assets["files"])},
    }


def _info(row):
    return row.get("info", row)


def select_takeover_point(trace, config):
    """First evidenced failure onset, with two actions of recoverable lead-in.

    Enemy coordinates are deliberately not used. Late combat means visible
    damage to the player while the recorded action stream delayed shooting.
    """
    states = [_info(row) for row in trace]
    windows = {"look_limit": 8, "noop_stall": 20, "blocked_movement": 20, "late_combat": 12}
    runs = {key: 0 for key in windows}
    neutral = noop(config).tolist()
    for index, state in enumerate(states):
        action = state.get("action_applied")
        if not _action(action, config):
            raise ValueError("Complete actual applied actions required to select takeover")
        recent = states[max(0, index - 19):index + 1]
        blocked = (len(recent) == 20 and sum(bool(x["action_applied"][0] or x["action_applied"][1])
                   for x in recent) >= 16 and all(_vector(x.get("position")) for x in recent)
                   and max(np.linalg.norm(np.asarray(x["position"]) - recent[0]["position"])
                           for x in recent) < .1)
        flags = {"look_limit": abs(state.get("pitch", 0)) >= 70,
                 "noop_stall": action == neutral and not state.get("reloading", False),
                 "late_combat": (state.get("hp", 100) < 100 and action[6] == 0
                                 and state.get("enemies_spawned", 0) > state.get("kills", 0)),
                 "blocked_movement": bool(blocked)}
        for reason, active in flags.items():
            runs[reason] = runs[reason] + 1 if active else 0
            # The blocked predicate itself already represents a twenty-step window.
            length = 1 if reason == "blocked_movement" else windows[reason]
            if runs[reason] != length:
                continue
            onset = index + 1 - windows[reason] + 1  # State step, not trace-array offset.
            k = max(3, onset - 2)
            if k >= len(states):
                continue
            target = states[k - 1]
            if (target.get("hp", 0) > 0 and not target.get("termination_reason")
                    and not target.get("is_success")):
                return {"takeover_step": k, "reason": reason,
                        "evidence": {"rule": "first_failure_onset_v1", "onset_step": onset,
                                     "detected_step": index + 1, "window_steps": windows[reason]}}
    raise ValueError("No evidenced, recoverable takeover point; do not substitute a restart task")


def _rgb(value, shape):
    if isinstance(value, (str, Path)):
        with Image.open(value) as picture:
            if picture.mode != "RGB" or picture.size != (shape[1], shape[0]):
                raise ValueError("Takeover history must contain unchanged RGB observations")
            pixels = np.asarray(picture).copy()
    else:
        pixels = np.asarray(value)
    if pixels.shape != tuple(shape) or pixels.dtype != np.uint8:
        raise ValueError("Takeover history must contain unchanged uint8 RGB observations")
    return pixels


def navigation_stall_evidence(states, config):
    """Prove the first no-enemy NOOP stall from actual after-states.

    This is an offline qualification for a human question, never a policy input
    or permission to change an episode's terminal outcome. Three seconds is an
    explicit engineering threshold, not an inferred human performance bound.
    """
    dt = config["action_repeat"] / config["physics_hz"]
    required = math.ceil(QUALITY_RULE["minimum_seconds"] / dt - 1e-9)
    neutral = noop(config).tolist()
    run = []
    for state in states:
        eligible = (state["action_applied"] == neutral and state["speed"] <= QUALITY_RULE["max_speed_m_s"]
                    and state["grounded"] and not state["reloading"]
                    and state["equip_left"] <= 0 and state["reload_left"] <= 0
                    and state["enemies_spawned"] == 0 and state["enemy_states"] == []
                    and state["hp"] > 0 and not state["is_success"] and not state["termination_reason"])
        if not eligible:
            run = []
            continue
        if run and (state["step"] != run[-1]["step"] + 1
                    or state["waypoint"] != run[0]["waypoint"]
                    or np.linalg.norm(np.asarray(state["position"]) - run[0]["position"])
                    > QUALITY_RULE["max_displacement_m"]):
            run = []
        run.append(state)
        if len(run) >= required:
            return {"schema": "valorant-quality-failure-v1", "kind": QUALITY_KIND,
                    "rule": QUALITY_RULE.copy(), "onset_step": run[0]["step"],
                    "detected_step": state["step"], "window_steps": len(run),
                    "actual_action_seconds": len(run) * dt,
                    "stationary_state_span_seconds": (len(run) - 1) * dt}
    raise ValueError("No evidenced three-second stationary no-enemy navigation stall")


def _source_controller(value, model_hash):
    if value is None:
        return
    hashes = ("policy_model_sha256", "validity_model_sha256", "aim_model_sha256",
              "runtime_sha256", "source_files_sha256")
    if (not isinstance(value, dict) or value.get("schema") != "valorant-hybrid-source-v1"
            or value.get("policy_model_sha256") != model_hash
            or any(not _hash(value.get(k)) for k in hashes)
            or not isinstance(value.get("case_id"), str) or not value["case_id"]
            or value.get("policy_sampling_key") != int(digest({"case": value["case_id"]})[:8], 16)
            or type(value.get("forward_sampling_seed")) is not int
            or not 0 <= value["forward_sampling_seed"] < 2**32
            or value.get("forward_sampling_period") != 1
            or value.get("action_delay_windows") != 1
            or value.get("feedback_response") != "delayed-damped-associated-v1"
            or value.get("aim_filter") is not None):
        raise ValueError("Incomplete or inconsistent hybrid source controller identity")


def _case_key(config, seed, source_type, model_hash, prefix, quality=None, controller=None):
    identity = [SCHEMA, config, seed, source_type, model_hash, prefix]
    # Existing v3 terminal-failure task IDs remain byte-for-byte compatible.
    if quality is not None or controller is not None:
        identity.append({"quality_failure": quality, "source_controller": controller})
    return digest(identity)[:16]


def create_takeover_case(queue, config, engine_seed, trace, frames, *, initial_state,
                         split, model_hash, takeover_step=None, source_type="model_rollout",
                         failure_kind="terminal_failure", source_controller=None):
    """Freeze a complete action prefix and genuine historical observations.

    ``frames`` maps absolute observation step to an RGB array or PNG path.
    A missing frame/state is a hard error, including on old partial traces.
    """
    if split != "train":
        raise ValueError("Only train failures may generate takeover correction tasks")
    validate_seed_split(split, engine_seed)
    validate_scenario(config)
    if source_type not in ("model_rollout", "script_test") or not _hash(model_hash):
        raise ValueError("Invalid takeover source type or source_model_hash")
    _source_controller(source_controller, model_hash)
    if failure_kind not in ("terminal_failure", QUALITY_KIND):
        raise ValueError("Unknown correction qualification")
    if not trace or (failure_kind == "terminal_failure" and _info(trace[-1]).get("is_success") is not False):
        raise ValueError("Takeover cases require a failed source trajectory")
    if source_type == "model_rollout" and not _info(trace[-1]).get("termination_reason"):
        raise ValueError("Model failure trajectory is incomplete; keep the real final outcome")
    quality = None
    if failure_kind == QUALITY_KIND:
        if source_type != "model_rollout" or takeover_step is not None:
            raise ValueError("Quality stall requires the evidenced model-rollout boundary")
        # Validate all states before computing any evidence; incomplete diagnostics fail closed.
        for i, row in enumerate(trace):
            validate_state(_info(row), config, engine_seed, step=i + 1)
        quality = navigation_stall_evidence([_info(row) for row in trace], config)
        selection = {"takeover_step": quality["detected_step"],
                     "reason": "unproductive_navigation_stall", "evidence": quality}
    elif takeover_step is None:
        selection = select_takeover_point(trace, config)
    else:
        selection = {"takeover_step": takeover_step, "reason": "selected_failure",
                     "evidence": {"rule": "explicit_reviewed_point_v1"}}
    k = selection["takeover_step"]
    if type(k) is not int or not 3 <= k < min(len(trace) + 1, config["max_steps"]):
        raise ValueError("Takeover step must be >=3 with a complete action prefix")
    validate_state(initial_state, config, engine_seed, step=0, live=True)
    # Check the entire observed source, not just a plausible-looking tail.
    for i, row in enumerate(trace):
        if "observation_frame" in row and row["observation_frame"] != i:
            raise ValueError("Source trace does not start at action zero or has gaps")
        validate_state(_info(row), config, engine_seed, step=i + 1)
        if i < k and (_info(row)["termination_reason"] or _info(row)["is_success"]):
            raise ValueError("Prefix reaches a terminal state before takeover")
    state = validate_state(_info(trace[k - 1]), config, engine_seed, step=k, live=True)
    version = initial_state["visual_revision"]
    if any(_info(row)["visual_revision"] != version for row in trace):
        raise ValueError("Source trace changed visual engine identity")
    prefix = {"schema": "valorant-action-prefix-v1", "clock": "lockstep",
              "physics_hz": config["physics_hz"], "action_repeat": config["action_repeat"],
              "initial_state": initial_state,
              "actions": [{"step": i, "action": _info(trace[i])["action_applied"],
                           "repeat": config["action_repeat"], "after": _info(trace[i])}
                          for i in range(k)]}
    shape = contract(config)["shape"]
    images = []
    for i in range(k - 3, k + 1):
        if i not in frames:
            raise ValueError(f"Missing genuine observation {i}; history may not be reconstructed or zero-filled")
        images.append(_rgb(frames[i], shape))
    reference = {"schema": "valorant-takeover-reference-v1", "takeover_step": k,
                 "state": state, "history": [{"file": name, "observation_step": k - 3 + i}
                                             for i, name in enumerate(HISTORY_FILES)]}
    key = _case_key(config, engine_seed, source_type, model_hash, prefix, quality, source_controller)
    case = {"schema": SCHEMA, "id": key, "split": "train", "origin_split": "train",
            "purpose": "training_correction", "status": "pending", "occurrences": 1,
            "scenario": config, "engine_contract": contract(config), "engine_seed": engine_seed,
            "replay": "action_prefix_v1", "source_type": source_type, "source_model_hash": model_hash,
            "model_hash": model_hash, "last_model_hash": model_hash, "takeover_step": k,
            "prefix_file": PREFIX_FILE, "reference_file": REFERENCE_FILE,
            "reason": selection["reason"], "title": "从真实失败前状态接管纠正",
            "failure_evidence": selection["evidence"], "source_final": _info(trace[-1]),
            "source_trace_sha256": digest(trace), "history_padding": "zero",
            "limits": LIMITS.copy(), "validation_note": VALIDATION_NOTE,
            **identities(config, version)}
    if quality is not None:
        case["quality_failure"] = quality
        case["title"] = "从真实长停顿状态接管；来源终局结果保持不变"
    if source_controller is not None:
        case["source_controller"] = source_controller
    queue = Path(queue)
    queue.mkdir(parents=True, exist_ok=True)
    destination = queue / key
    if destination.is_symlink():
        raise ValueError("Takeover directory may not be a symlink")
    with tempfile.TemporaryDirectory(prefix=".takeover-", dir=queue) as temporary:
        stage = Path(temporary)
        write_json(stage / PREFIX_FILE, prefix)
        write_json(stage / REFERENCE_FILE, reference)
        for name, pixels in zip(HISTORY_FILES, images):
            Image.fromarray(pixels).save(stage / name)
        case["files"] = {name: sha256(stage / name) for name in PAYLOAD_FILES}
        write_json(stage / "case.json", case)
        load_takeover_case(stage / "case.json")
        if destination.exists():
            old = load_takeover_case(destination / "case.json")
            if immutable_identity(old) != immutable_identity(case):
                raise ValueError("Conflicting takeover identity; preserving existing case")
            return destination / "case.json"
        # Publish the validated directory atomically; TemporaryDirectory then finds it absent.
        stage.rename(destination)
    return destination / "case.json"


def immutable_identity(case):
    mutable = {"status", "occurrences", "last_model_hash", "last_model_result", "demonstration"}
    return {k: v for k, v in case.items() if k not in mutable}


def load_takeover_case(path):
    path = Path(path)
    _plain_file(path)
    case = _read(path)
    if (case.get("schema") != SCHEMA or case.get("replay") != "action_prefix_v1"
            or case.get("split") != "train" or case.get("origin_split") != "train"
            or case.get("purpose") != "training_correction"):
        raise ValueError("Invalid train takeover schema, origin or replay mode")
    config, seed = case["scenario"], case["engine_seed"]
    validate_scenario(config)
    validate_seed_split("train", seed)
    k = case.get("takeover_step")
    if (type(k) is not int or not 3 <= k < config["max_steps"]
            or case.get("engine_contract") != contract(config)
            or case.get("scenario_hash") != digest(config)
            or not _hash(case.get("source_model_hash"))
            or case.get("model_hash") != case["source_model_hash"]
            or case.get("source_type") not in ("model_rollout", "script_test")
            or not _hash(case.get("source_trace_sha256"))
            or not isinstance(case.get("id"), str) or not re.fullmatch(r"[0-9a-f]{16}", case["id"])
            or case.get("prefix_file") != PREFIX_FILE or case.get("reference_file") != REFERENCE_FILE
            or case.get("history_padding") != "zero" or case.get("limits") != LIMITS
            or not isinstance(case.get("files"), dict) or set(case["files"]) != set(PAYLOAD_FILES)):
        raise ValueError("Invalid takeover contract, immutable identity or exact file inventory")
    for name in PAYLOAD_FILES:
        target = path.parent / name
        _plain_file(target)
        if not _hash(case["files"][name]) or sha256(target) != case["files"][name]:
            raise ValueError("Corrupt takeover payload SHA-256: " + name)
    prefix, reference = _read(path.parent / PREFIX_FILE), _read(path.parent / REFERENCE_FILE)
    if (prefix.get("schema") != "valorant-action-prefix-v1" or prefix.get("clock") != "lockstep"
            or prefix.get("action_repeat") != config["action_repeat"]
            or prefix.get("physics_hz") != config["physics_hz"]
            or not isinstance(prefix.get("actions"), list) or len(prefix["actions"]) != k):
        raise ValueError("Incomplete or irregular fixed-step action prefix")
    initial = validate_state(prefix.get("initial_state"), config, seed, step=0, live=True)
    identity = identities(config, initial["visual_revision"])
    if any(case.get(name) != value for name, value in identity.items()):
        raise ValueError("Takeover engine/map/config identity mismatch")
    for i, row in enumerate(prefix["actions"]):
        if (not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != i
                or type(row.get("repeat")) is not int or row["repeat"] != config["action_repeat"]
                or not _action(row.get("action"), config)):
            raise ValueError("Action prefix must contain actual contiguous actions from zero")
        after = validate_state(row.get("after"), config, seed, step=i + 1, live=True)
        if after["action_applied"] != row["action"] or after["visual_revision"] != initial["visual_revision"]:
            raise ValueError("Prefix applied action or engine identity mismatch")
    expected_history = [{"file": name, "observation_step": k - 3 + i} for i, name in enumerate(HISTORY_FILES)]
    if (reference.get("schema") != "valorant-takeover-reference-v1" or reference.get("takeover_step") != k
            or reference.get("history") != expected_history
            or reference.get("state") != prefix["actions"][-1]["after"]):
        raise ValueError("Takeover reference/history is not at the action-prefix boundary")
    validate_state(reference["state"], config, seed, step=k, live=True)
    for name in HISTORY_FILES:
        _rgb(path.parent / name, contract(config)["shape"])
    final = validate_state(case.get("source_final"), config, seed)
    quality = case.get("quality_failure")
    if quality is not None:
        expected = navigation_stall_evidence([r["after"] for r in prefix["actions"]], config)
        if (case["source_type"] != "model_rollout" or quality != expected
                or case.get("failure_evidence") != expected or expected["detected_step"] != k
                or final["step"] <= k
                or case.get("reason") != "unproductive_navigation_stall"):
            raise ValueError("Quality-failure proof does not match the actual prefix and takeover boundary")
    if ((quality is None and final["is_success"]) or final["step"] < k
            or (case["source_type"] == "model_rollout" and not final["termination_reason"])):
        raise ValueError("Takeover source does not describe an observed failed trajectory")
    _source_controller(case.get("source_controller"), case["source_model_hash"])
    expected_id = _case_key(config, seed, case["source_type"], case["source_model_hash"], prefix,
                            quality, case.get("source_controller"))
    if case["id"] != expected_id:
        raise ValueError("Takeover ID does not match immutable source identity")
    return case


def _difference(expected, observed, *, angular=False):
    delta = float(observed) - float(expected)
    return abs((delta + 180) % 360 - 180) if angular else abs(delta)


def _compare_state(expected, observed):
    metrics, errors = {}, []
    for name in EXACT_FIELDS:
        passed = expected[name] == observed[name]
        metrics[name] = {"expected": expected[name], "observed": observed[name], "pass": passed}
        if not passed:
            errors.append("state." + name)

    def number(name, a, b, limit, angular=False, vector=False):
        delta = float(np.linalg.norm(np.asarray(b) - a)) if vector else _difference(a, b, angular=angular)
        passed = delta <= limit
        metrics[name] = {"difference": delta, "limit": limit, "pass": passed}
        if not passed:
            errors.append("state." + name)

    for name in ("position", "velocity"):
        number(name, expected[name], observed[name], LIMITS["position_m" if name == "position" else "velocity_m_s"], vector=True)
    for name in NUMBER_FIELDS:
        limit = (LIMITS["angle_degrees"] if name in ("yaw", "pitch", "view_yaw", "view_pitch") else
                 LIMITS["speed_m_s"] if name == "speed" else LIMITS["health"] if name in ("hp", "shield") else
                 LIMITS["simulation_seconds"] if name == "simulation_time" else LIMITS["timer_seconds"])
        number(name, expected[name], observed[name], limit, angular=name in ("yaw", "view_yaw"))
    a, b = expected["enemy_states"], observed["enemy_states"]
    metrics["enemy_count"] = {"expected": len(a), "observed": len(b), "pass": len(a) == len(b)}
    if len(a) != len(b):
        errors.append("state.enemy_count")
    for i, (old, new) in enumerate(zip(a, b)):
        for name in ("index", "exists", "dead", "variant"):
            key = f"enemy_states.{i}.{name}"
            passed = old[name] == new[name]
            metrics[key] = {"expected": old[name], "observed": new[name], "pass": passed}
            if not passed:
                errors.append("state." + key)
        for name, limit in (("hp", LIMITS["health"]), ("yaw", LIMITS["angle_degrees"]),
                            ("position", LIMITS["position_m"]), ("velocity", LIMITS["velocity_m_s"])):
            number(f"enemy_states.{i}.{name}", old[name], new[name], limit,
                   angular=name == "yaw", vector=name in ("position", "velocity"))
    return metrics, errors


def _image_metrics(expected, observed):
    delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
    tiles = [tile for row in np.array_split(delta, LIMITS["rgb_tile_grid"], axis=0)
             for tile in np.array_split(row, LIMITS["rgb_tile_grid"], axis=1)]
    metrics = {"mae": float(delta.mean()), "p99": float(np.percentile(delta, 99)),
               "changed_pixel_fraction": float(np.mean(delta.max(axis=2) > LIMITS["rgb_changed_channel_threshold"])),
               "max_tile_mae": max(float(tile.mean()) for tile in tiles),
               "expected_rgb_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
               "observed_rgb_sha256": hashlib.sha256(observed.tobytes()).hexdigest()}
    metrics["pass"] = (metrics["mae"] <= LIMITS["rgb_mae"] and metrics["p99"] <= LIMITS["rgb_p99"]
                       and metrics["changed_pixel_fraction"] <= LIMITS["rgb_changed_pixel_fraction"]
                       and metrics["max_tile_mae"] <= LIMITS["rgb_max_tile_mae"])
    return metrics


def verify_takeover(case_path, observed_state, observed_history_frames):
    """Return an auditable verdict, recording state AND render failures together."""
    receipt = {"schema": "valorant-takeover-verification-v1", "usable": False,
               "errors": [], "state_metrics": {}, "image_metrics": [],
               "limits": LIMITS.copy(), "validation_note": VALIDATION_NOTE,
               "expected_state": None, "observed_state": observed_state}
    try:
        case = load_takeover_case(case_path)
    except (OSError, ValueError, TypeError, KeyError) as error:
        receipt["errors"].append("case: " + str(error))
        return receipt
    path = Path(case_path)
    receipt.update(case_id=case["id"], case_sha256=sha256(path), source_type=case["source_type"],
                   source_model_hash=case["source_model_hash"], takeover_step=case["takeover_step"],
                   prefix_sha256=case["files"][PREFIX_FILE], reference_sha256=case["files"][REFERENCE_FILE])
    expected = _read(path.parent / REFERENCE_FILE)["state"]
    receipt["expected_state"] = expected
    try:
        validate_state(observed_state, case["scenario"], case["engine_seed"], step=case["takeover_step"], live=True)
        receipt["state_metrics"], errors = _compare_state(expected, observed_state)
        receipt["errors"].extend(errors)
    except (ValueError, KeyError, TypeError) as error:
        receipt["errors"].append("state: " + str(error))
    shape = contract(case["scenario"])["shape"]
    if not isinstance(observed_history_frames, (list, tuple)) or len(observed_history_frames) != 4:
        receipt["errors"].append("images: exactly four observed frames are required")
    else:
        for i, (name, observed) in enumerate(zip(HISTORY_FILES, observed_history_frames)):
            try:
                metrics = _image_metrics(_rgb(path.parent / name, shape), _rgb(observed, shape))
                metrics.update(file=name, observation_step=case["takeover_step"] - 3 + i)
                receipt["image_metrics"].append(metrics)
                if not metrics["pass"]:
                    receipt["errors"].append("images." + name)
            except (ValueError, OSError, TypeError) as error:
                receipt["image_metrics"].append({"file": name, "pass": False, "error": str(error)})
                receipt["errors"].append("images." + name + ": " + str(error))
    receipt["usable"] = not receipt["errors"]
    return receipt


def validate_verification_receipt(receipt, config, engine_seed, takeover_step):
    """Validate persisted verdict semantics; callers separately bind task hashes.

    This cannot re-create missing original RGB. Dataset/exchange must also bind
    the four observed RGB hashes to the actual local pre-action recording.
    """
    if (not isinstance(receipt, dict) or receipt.get("schema") != "valorant-takeover-verification-v1"
            or receipt.get("usable") is not True or receipt.get("errors") != []
            or receipt.get("limits") != LIMITS or receipt.get("takeover_step") != takeover_step):
        raise ValueError("Invalid or unverified takeover receipt and fixed tolerances")
    for name in ("expected_state", "observed_state"):
        validate_state(receipt.get(name), config, engine_seed, step=takeover_step, live=True)
    recomputed, errors = _compare_state(receipt["expected_state"], receipt["observed_state"])
    if errors or not recomputed or receipt.get("state_metrics") != recomputed:
        raise ValueError("Takeover receipt state evidence is missing or inconsistent")
    metrics = receipt.get("image_metrics")
    if not isinstance(metrics, list) or len(metrics) != 4:
        raise ValueError("Takeover receipt requires four RGB comparison metrics")
    for i, entry in enumerate(metrics):
        if (not isinstance(entry, dict) or entry.get("file") != HISTORY_FILES[i]
                or entry.get("observation_step") != takeover_step - 3 + i or entry.get("pass") is not True
                or not _hash(entry.get("expected_rgb_sha256")) or not _hash(entry.get("observed_rgb_sha256"))):
            raise ValueError("Takeover receipt RGB order, hashes or verdict is invalid")
        for field, limit in (("mae", LIMITS["rgb_mae"]), ("p99", LIMITS["rgb_p99"]),
                             ("changed_pixel_fraction", LIMITS["rgb_changed_pixel_fraction"]),
                             ("max_tile_mae", LIMITS["rgb_max_tile_mae"])):
            if not _finite(entry.get(field)) or not 0 <= entry[field] <= limit:
                raise ValueError("Takeover receipt RGB metrics exceed the fixed tolerance: " + field)
