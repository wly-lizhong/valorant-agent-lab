"""Training-bank failures: verified takeover tasks plus explicit legacy restarts."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .dataset import write_json, validate_seed_split
from .scenario import digest, contract, validate_scenario

SCHEMA = "valorant-correction-v2"

LABELS = {"look_limit": "调整视角后继续原路线", "blocked_movement": "脱离障碍并继续前进",
          "reload_needed": "安全换弹并完成原任务", "combat": "处理可见敌人后继续路线",
          "route_incomplete": "完成路线并处理沿途可见敌人", "fall": "沿可通行地面完成路线"}


def classify_failure(trace: list[dict]) -> str:
    if not trace:
        return "route_incomplete"
    tail = trace[-40:]
    last = trace[-1]
    if last.get("termination_reason") == "fall":
        return "fall"
    if len(tail) >= 20 and np.mean([abs(x.get("pitch", 0)) > 70 for x in tail]) > .8:
        return "look_limit"
    if last.get("ammo") == 0 and not last.get("reloading"):
        return "reload_needed"
    if last.get("termination_reason") == "death":
        return "combat"
    if len(tail) >= 20:
        positions = np.array([x.get("position", [0, 0, 0]) for x in tail])
        moving = [any(x.get("action_applied", [0, 0])[:2]) for x in tail]
        if np.mean(moving) > .7 and np.max(np.linalg.norm(positions - positions[0], axis=1)) < .5:
            return "blocked_movement"
    return "route_incomplete"


def enqueue_failure(queue, config, engine_seed, trace, image, *, split, model_hash,
                    initial_state=None, frames=None, takeover_step=None, source_type="model_rollout"):
    if split != "train":
        raise ValueError("Only training-bank rollouts may create correction tasks; keep dev/validation/test held out")
    validate_seed_split(split, engine_seed)
    if initial_state is not None or frames is not None:
        from .takeover import create_takeover_case
        if initial_state is None or frames is None:
            raise ValueError("Takeover generation requires both initial state and real historical frames")
        return create_takeover_case(queue, config, engine_seed, trace, frames,
                                    initial_state=initial_state, split=split, model_hash=model_hash,
                                    takeover_step=takeover_step, source_type=source_type)
    if not trace:
        raise ValueError("Correction tasks require a failed trajectory")
    if trace[-1].get("is_success"):
        raise ValueError("Successful episodes are not correction failures")
    reason = classify_failure(trace)
    last = trace[-1]
    cell = [round(float(v) / 2) for v in last.get("position", [0, 0, 0])]
    key = digest([SCHEMA, digest(config), reason, last.get("waypoint", 0), cell])[:16]
    directory = Path(queue) / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "case.json"
    if path.exists():
        case = load_case(path)
        case["occurrences"] += 1
        case["last_model_hash"] = model_hash
        if case.get("status") == "model_passed_once":
            case["status"] = "pending"
        write_json(path, case)
        return path
    case = {"schema": SCHEMA, "id": key, "split": split, "status": "pending",
            "purpose": "training_correction", "origin_split": "train",
            "reason": reason, "title": LABELS[reason], "task": config.get("task", "Complete the route"),
            "scenario": config, "engine_contract": contract(config), "engine_seed": engine_seed, "occurrences": 1,
            "model_hash": model_hash, "last_model_hash": model_hash,
            "replay": "restart_from_seed", "note": "从本次回合起点重做；当前不支持恢复任意时刻快照。"}
    write_json(path, case)
    write_json(directory / "failure-context.json", {"trace": trace[-80:]})
    Image.fromarray(image).save(directory / "failure.png")
    return path


def load_case(path, *, allow_legacy_readonly=False):
    path = Path(path)
    case = json.loads(path.read_text(encoding="utf-8"))
    if case.get("schema") == "valorant-correction-v3":
        from .takeover import load_takeover_case
        return load_takeover_case(path)
    current = (case.get("schema") == SCHEMA and case.get("split") == "train"
               and case.get("origin_split") == "train" and case.get("purpose") == "training_correction")
    legacy = (allow_legacy_readonly and case.get("schema") == "valorant-correction-v1"
              and case.get("split") == "dev")
    if not (current or legacy):
        raise ValueError("旧开发纠错题仅供分析，不能录成训练数据；请从 train 分区重新采集纠错题。")
    validate_seed_split(case["split"], case.get("engine_seed"))
    validate_scenario(case["scenario"])
    if case.get("engine_contract") != contract(case["scenario"]):
        raise ValueError("Correction task engine version changed; regenerate it with the current environment")
    if case.get("replay") != "restart_from_seed":
        raise ValueError("Legacy correction tasks only support restart_from_seed, never state takeover")
    return case


def update_case(path, **changes):
    case = load_case(path)
    case.update(changes)
    write_json(Path(path), case)


def list_queue(args):
    cases, legacy = [], 0
    for p in Path(args.queue).glob("*/case.json"):
        if json.loads(p.read_text(encoding="utf-8")).get("schema") == "valorant-correction-v1":
            legacy += 1
            continue
        cases.append((p, load_case(p)))
    cases.sort(key=lambda item: -item[1]["occurrences"])
    for path, c in cases:
        print(f"{c['status']:18} {c['occurrences']:5} 次  {c['title']}  {path}")
    if not cases:
        print("暂无训练纠错题。先运行 evaluate --split train --queue <目录>；开发集仅用于评估。")
    if legacy:
        print(f"保留 {legacy} 道旧开发题供分析，已从录制列表排除。")
