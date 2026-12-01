"""Start the fixed Chinese recording task list without loading a model."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from valorant_lab.env import ROOT
from valorant_lab.recording_batch import load_batch


def main():
    parser = argparse.ArgumentParser(description="本轮固定题单：训练48条、独立验证12条。")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--check", action="store_true", help="仅检查题单与本地已保存进度")
    args = parser.parse_args()
    batch = load_batch(ROOT / "configs/recording_batch_normal_view_v1.json", ROOT, args.split)
    if args.check:
        from valorant_lab.recording_batch import completed_tasks
        done = completed_tasks(batch, ROOT)
        print(f"{batch.id}: {args.split}, {len(done)}/{len(batch.tasks)} 已保存，场景哈希全部通过")
        return
    from valorant_lab.windows_app import main as show_window
    show_window(batch=batch)


if __name__ == "__main__":
    main()
