"""E8 两道真实失败接管题；只重放和录制，不加载模型。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from valorant_lab.dataset import sha256
from valorant_lab.env import ROOT
from valorant_lab.recording_batch import completed_tasks, load_batch


def verified_batch(root):
    root = Path(root)
    manifest = root / "configs/recording_batch_e8_corrections_v1.json"
    receipt = root / "configs/e8_corrections_preflight_v1.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    checked = json.loads(receipt.read_text(encoding="utf-8"))
    if (checked.get("status") != "passed"
            or checked.get("batch_sha256") != sha256(manifest)
            or set(checked.get("approved_task_ids", [])) != {t["id"] for t in data["tasks"]}):
        raise ValueError("题单与验收回执不匹配，请使用完整的 E8 两题包。")
    # Verify the published recorder and bundled context before installing cases.
    for relative, expected in checked["required_files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"录制代码或题包不匹配：{relative}。请保留现有录制，核对配套版本。")
    for task in data["tasks"]:
        case_id = task.get("case_id", "")
        if (task["split"] != "train" or len(case_id) != 16
                or any(c not in "0123456789abcdef" for c in case_id)):
            raise ValueError("E8 题包必须使用已冻结的训练分区真实接管题。")
        source = root / "assets/e8-corrections" / case_id
        target = root / "runs/corrections-v215" / case_id
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
    # Existing case status and human recordings are preserved; identity is rechecked.
    return load_batch(manifest, root, "train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    batch = verified_batch(ROOT)
    if args.check:
        print(f"{batch.title}：{len(completed_tasks(batch, ROOT))}/{len(batch.tasks)} 条已保存；题包及录制代码校验通过。")
        return
    from valorant_lab.windows_app import main as show
    show(batch=batch)


if __name__ == "__main__":
    main()
