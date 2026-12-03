"""B003中文短题入口；只采集本机真人操作，不加载模型。"""
import argparse,json,sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from valorant_lab.env import ROOT
from valorant_lab.recording_batch import load_batch,completed_tasks
from valorant_lab.dataset import sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["train","validation"],default="train")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    manifest=ROOT/"configs/recording_batch_b003_coverage_v1.json"
    # Bundled immutable context only; preserve existing local case status/data.
    document=json.loads(manifest.read_text(encoding="utf-8"))
    for task in document["tasks"]:
        case_id=task.get("case_id")
        if not case_id:continue
        if len(case_id)!=16 or any(c not in "0123456789abcdef" for c in case_id):
            raise ValueError("Invalid bundled case identity")
        target=ROOT/"runs/corrections-v215"/case_id
        source=ROOT/"assets/b003-corrections"/case_id
        if not target.exists() and source.is_dir():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(source,target)
    batch=load_batch(manifest,ROOT,args.split)
    receipt=ROOT/"configs/b003_coverage_preflight_v1.json"
    if not receipt.exists():
        raise SystemExit("本批关卡仍待真实引擎自检，请暂勿录制；工程完成后会补齐验收回执。")
    verified=json.loads(receipt.read_text(encoding="utf-8"))
    if (verified.get("status")!="passed" or verified.get("batch_sha256")!=sha256(manifest)
            or set(verified.get("approved_task_ids",[]))!={t["id"] for t in json.loads(manifest.read_text(encoding="utf-8"))["tasks"]}):
        raise SystemExit("自检回执与本批关卡不一致，已停止启动；请核对题单版本。")
    if args.check:
        print(f"{batch.title} · {batch.split}：{len(completed_tasks(batch,ROOT))}/{len(batch.tasks)}已保存；场景和回执校验通过。")
        return
    from valorant_lab.windows_app import main as show
    show(batch=batch)

if __name__=="__main__":main()

