"""Small, explicitly train-only human recording batch; no model rollout labels."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .dataset import split_seed
from .scenario import digest, load_scenario


@dataclass(frozen=True)
class CapturePreset:
    title: str
    scenario: str
    seed: int
    instruction: str


ENGAGE = ("看清目标后直接修正瞄准，不必先按 W。优先头部，也允许上半身命中；"
          "停稳后单发或短连射，确认倒地后立即停火，不额外补枪，继续走到绿色终点圈。")
CLEAR = "先看清通道，再转回前进方向并走到绿色终点圈；全程不开枪，不模仿有敌人关的停枪动作。"
RECOVER = "开局视角偏高；先用鼠标恢复到正常高度，看清通道再走到绿色终点圈。无人，不开枪，不先对墙长按 W。"

PRESETS = (
    CapturePreset("本轮 01 · 左侧接敌", "lotus_capture_left", 511, ENGAGE),
    CapturePreset("本轮 02 · 左侧接敌", "lotus_capture_left", 512, ENGAGE),
    CapturePreset("本轮 03 · 右侧接敌", "lotus_capture_right", 513, ENGAGE),
    CapturePreset("本轮 04 · 右侧接敌", "lotus_capture_right", 514, ENGAGE),
    CapturePreset("本轮 05 · 偏角无人", "lotus_capture_clear_left", 515, CLEAR),
    CapturePreset("本轮 06 · 偏角无人", "lotus_capture_clear_right", 516, CLEAR),
    CapturePreset("本轮 07 · 视角恢复", "lotus_recovery", 517, RECOVER),
    CapturePreset("本轮 08 · 视角恢复", "lotus_recovery", 518, RECOVER),
)


def preset_request(preset: CapturePreset, root: Path) -> dict:
    """The actual launch ignores stale/free-form UI seed and split values."""
    split_seed("train", preset.seed)
    return {"scenario": Path(root) / "configs" / (preset.scenario + ".json"),
            "seed": preset.seed, "split": "train", "case": None}


def completed_presets(root: Path) -> set[str]:
    """UI progress means locally saved, not uploaded or manually approved."""
    root = Path(root)
    expected = {(digest(load_scenario(root / "configs" / (p.scenario + ".json"))), p.seed): p.title
                for p in PRESETS}
    complete = set()
    for path in (root / "runs/demonstrations-v215").glob("episode-*/episode.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8-sig"))
            if (item.get("source") != "human" or item.get("split") != "train"
                    or item.get("accepted") is not True or item.get("complete") is not True):
                continue
            title = expected.get((item.get("scenario_hash"), item.get("engine_seed")))
            if title:
                complete.add(title)
        except (OSError, ValueError, TypeError):
            continue  # A partial manifest is not a finished recording.
    return complete
