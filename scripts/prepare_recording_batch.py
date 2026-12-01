"""Generate a new frozen practice manifest; never replace an issued batch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from valorant_lab.dataset import sha256
from valorant_lab.env import ROOT
from valorant_lab.scenario import digest, load_scenario


GROUPS = {
    "full": ("行走接敌", "lotus_shooting", "从 A Root 沿通道前进，看到敌人才停稳瞄准；敌人倒下立即停火，再走到绿色终点圈（A入口训练区）。不要求先走几秒，没看见敌人不开枪。"),
    "right": ("右侧接敌", "lotus_capture_right", "从路线中段开始，观察并转向画面里的敌人；停稳瞄准头或上胸，确认倒下立即停火，继续到绿色终点圈。不要为了模板先按 W。"),
    "left": ("左侧接敌", "lotus_capture_left", "从路线中段开始，观察并转向画面里的敌人；停稳瞄准头或上胸，确认倒下立即停火，继续到绿色终点圈。不要为了模板先按 W。"),
    "route_clear": ("完整无人路线", "lotus_route", "从 A Root 沿通道走到绿色终点圈；自然观察和转弯，全程不开枪，不模仿有敌人时的停枪动作。"),
    "clear_right": ("右偏无人通行", "lotus_capture_clear_right", "从中段偏角开始，观察通道，调整行进方向后走到绿色终点圈；没有敌人，不开枪，不故意等待。"),
    "clear_left": ("左偏无人通行", "lotus_capture_clear_left", "从中段偏角开始，观察通道，调整行进方向后走到绿色终点圈；没有敌人，不开枪，不故意等待。"),
}


def make_manifest(root=ROOT):
    first = ["full", "right", "left", "route_clear", "clear_right", "clear_left"]
    cycle = ["full", "right", "full", "left", "route_clear", "full",
             "clear_right", "full", "clear_left", "full", "right", "left"]
    orders = {
        "train": first + cycle * 3 + ["full", "right", "full", "left", "full", "full"],
        "validation": first + ["full", "right", "left", "route_clear", "full", "full"],
    }
    result = dict(schema="valorant-recording-batch-v1", id="normal-view-20261201-v1",
                  title="正常视角连续任务 · 12月1日采集批次", source_type="human_practice",
                  purpose="用户主动扩充短完整任务；非模型失败接管，不证明现有数据不足。",
                  counts={s: len(order) for s, order in orders.items()},
                  group_counts={s: dict(Counter(order)) for s, order in orders.items()}, tasks=[])
    for split, order in orders.items():
        for index, key in enumerate(order, 1):
            title, scenario, instruction = GROUPS[key]
            path = Path(root) / "configs" / (scenario + ".json")
            result["tasks"].append(dict(
                id=f"{split}-{index:02d}", title=f"本批 {index:02d}/{len(order)} · {title}",
                scenario=scenario, seed=(800 if split == "train" else 1800) + index,
                split=split, instruction=instruction, scenario_hash=digest(load_scenario(path)),
                file_sha256=sha256(path)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Exclusive creation protects the identity of already issued assignments.
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(make_manifest(), f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
