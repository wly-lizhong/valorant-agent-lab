"""Frozen human-practice assignments; no policy, synthetic labels or cloud calls."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from .dataset import sha256, split_seed, write_json
from .scenario import contract, digest, load_scenario


@dataclass(frozen=True)
class RecordingTask:
    id: str
    title: str
    scenario: str
    seed: int
    split: str
    instruction: str
    scenario_hash: str
    file_sha256: str
    case_id: str | None = None
    case_identity: str | None = None


@dataclass(frozen=True)
class RecordingBatch:
    id: str
    title: str
    split: str
    tasks: tuple[RecordingTask, ...]
    manifest_sha256: str

    @property
    def session_prefix(self):
        return f"{self.id}-{self.split}-"


def _scenario_path(root, name):
    if not isinstance(name, str) or not name.replace('_', '').isalnum():
        raise ValueError("Invalid recording scenario name")
    directory = (Path(root) / "configs").resolve()
    path = directory / (name + ".json")
    if path.resolve().parent != directory:
        raise ValueError("Recording scenario must stay in configs")
    return path


def _check_task(task, root):
    path = _scenario_path(root, task.scenario)
    config = load_scenario(path)
    if sha256(path) != task.file_sha256 or digest(config) != task.scenario_hash:
        raise ValueError("本批场景文件已变化，请核对题单版本；不能悄悄换题继续录制。")
    case_path(task,root,config=config)
    return path, config


def case_path(task,root,*,config=None):
    if task.case_id is None and task.case_identity is None:return None
    if (task.split!="train" or not isinstance(task.case_id,str) or len(task.case_id)!=16
            or any(c not in "0123456789abcdef" for c in task.case_id) or not task.case_identity):
        raise ValueError("Invalid train takeover task identity")
    from .takeover import load_takeover_case,immutable_identity
    directory=(Path(root)/"runs/corrections-v215").resolve()
    path=directory/task.case_id/"case.json"
    if not path.resolve().is_relative_to(directory):raise ValueError("Takeover must stay inside corrections")
    if not path.exists():raise ValueError("本批纠错题附件缺失，请使用配套题包；不要改成从起点重录。")
    case=load_takeover_case(path)
    if (digest(immutable_identity(case))!=task.case_identity or case["source_type"]!="model_rollout"
            or case["engine_seed"]!=split_seed(task.split,task.seed) or case["scenario_hash"]!=task.scenario_hash
            or (config is not None and case["scenario"]!=config)):
        raise ValueError("Frozen takeover origin, scenario or prefix changed")
    return path


def load_batch(path, root, split="train"):
    """Validate the entire frozen manifest before selecting one partition."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data.get("schema") != "valorant-recording-batch-v1"
            or data.get("source_type") != "human_practice"
            or split not in ("train", "validation")):
        raise ValueError("Invalid human recording batch or partition")
    batch_id = data.get("id", "")
    if not batch_id or len(batch_id) > 48 or not batch_id.replace('-', '').isalnum():
        raise ValueError("Invalid recording batch identity")
    tasks, ids, identities, expected = [], set(), set(), None
    view_policy = data.get("view_policy", "normal_view_v1")
    if view_policy not in ("normal_view_v1", "moderate_offset_v1"):
        raise ValueError("Unknown recording view policy")
    for item in data["tasks"]:
        task = RecordingTask(**item)
        if task.split not in ("train", "validation"):
            raise ValueError("Recording batch cannot use dev or final test")
        engine_seed = split_seed(task.split, task.seed)
        if not task.id or task.id in ids:
            raise ValueError("Duplicate recording task ID")
        ids.add(task.id)
        _, config = _check_task(task, root)
        identity = (task.scenario_hash, engine_seed)
        if identity in identities:
            raise ValueError("Duplicate recording scene/seed")
        identities.add(identity)
        if view_policy == "normal_view_v1" and config.get("start_pitch", 0) != 0:
            raise ValueError("This batch is for normal-view starts only")
        if view_policy == "moderate_offset_v1" and abs(config.get("start_pitch", 0)) > 12:
            raise ValueError("Coverage batch pitch must remain within12degrees")
        current = contract(config)
        if expected is None:
            expected = current
        if current != expected:
            raise ValueError("Batch scenes have different action/observation contracts")
        if task.split == split:
            tasks.append(task)
    if not tasks or data.get("counts", {}).get(split) != len(tasks):
        raise ValueError("Recording task count mismatch")
    return RecordingBatch(batch_id, data["title"], split, tuple(tasks), sha256(Path(path)))


def task_request(batch, task, root, session_id):
    if task not in batch.tasks or task.split != batch.split:
        raise ValueError("Task does not belong to this partition")
    if not session_id.startswith(batch.session_prefix):
        raise ValueError("Recording session belongs to another batch or partition")
    path, _ = _check_task(task, root)
    return dict(scenario=path, seed=task.seed, split=task.split, case=case_path(task,root),
                recording_session_id=session_id)


def _matches(batch, task, meta):
    return (meta.get("split") == task.split
            and meta.get("engine_seed") == split_seed(task.split, task.seed)
            and meta.get("scenario_hash") == task.scenario_hash
            and meta.get("recording_session_id", "").startswith(batch.session_prefix)
            and meta.get("case_id") == task.case_id)


def completed_tasks(batch, root):
    """Local saved progress only; full dataset audit is still required before BC."""
    tasks = {(t.scenario_hash, split_seed(t.split, t.seed)): t for t in batch.tasks}
    complete = set()
    for path in (Path(root) / "runs/demonstrations-v215").glob("episode-*/episode.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8-sig"))
            task = tasks.get((meta.get("scenario_hash"), meta.get("engine_seed")))
            if (task and _matches(batch, task, meta) and meta.get("source") == "human"
                    and meta.get("accepted") is True and meta.get("complete") is True
                    and meta.get("steps", 0) > 0 and not meta.get("quality_issues")
                    and meta.get("native_capture_id")
                    and meta.get("collection", {}).get("alignment") == "rendered_pre_action_v1"):
                complete.add(task.id)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return complete


def selection_index(batch, complete, previous_title=None):
    for index, task in enumerate(batch.tasks):
        if task.title == previous_title and task.id not in complete:
            return index
    return next((i for i, task in enumerate(batch.tasks) if task.id not in complete), 0)


def save_receipt(batch, task, episode, root):
    """Link an untouched native episode to the frozen assignment (including failures)."""
    episode = Path(episode)
    meta = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if task not in batch.tasks or not _matches(batch, task, meta):
        raise ValueError("录制结果与本批任务不一致，已保留原始文件，请停止并检查。")
    directory = Path(root) / "runs/recording-batches" / batch.id / "receipts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task.id}-{episode.name}.json"
    write_json(path, dict(schema="valorant-recording-receipt-v1", batch_id=batch.id,
                         batch_sha256=batch.manifest_sha256, task_id=task.id,
                         split=task.split, episode=episode.name,
                         episode_sha256=sha256(episode / "episode.json"),
                         scenario_hash=task.scenario_hash, engine_seed=meta["engine_seed"],
                         accepted=meta.get("accepted") is True,
                         complete=meta.get("complete") is True,
                         quality_issues=meta.get("quality_issues", [])))
    return path
