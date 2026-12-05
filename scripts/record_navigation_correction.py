"""一条真实长停顿接管；只重放和录制，不加载模型。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE/'src'))
from valorant_lab.dataset import sha256
from valorant_lab.recording_batch import load_batch, completed_tasks


def verified_batch(root, source=SOURCE):
    root, source = Path(root).resolve(), Path(source).resolve()
    manifest = root/'configs/recording_batch_navigation_stall_v1.json'
    receipt = json.loads((root/'configs/navigation_stall_preflight_v1.json').read_text(encoding='utf-8'))
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if (receipt.get('status') != 'passed' or receipt.get('batch_sha256') != sha256(manifest)
            or receipt.get('linux_verified') is not True or receipt.get('windows_verified') is not True
            or set(receipt.get('approved_task_ids', [])) != {t['id'] for t in data['tasks']}):
        raise ValueError('长停顿题包尚未通过两端复现，请保留已有录制并核对配套版本。')
    for label, directory in [('source_files',source),('data_files',root)]:
        files=receipt.get(label)
        if not isinstance(files,dict) or not files:
            raise ValueError('题包缺少源码或数据身份清单。')
        for relative, expected in files.items():
            path=(directory/relative).resolve()
            if not path.is_relative_to(directory) or not path.is_file() or sha256(path)!=expected:
                raise ValueError(f'题包或录制程序已变化：{relative}；不要重新录旧题。')
    for task in data['tasks']:
        case_id=task.get('case_id','')
        if (task['split']!='train' or len(case_id)!=16 or any(c not in '0123456789abcdef' for c in case_id)):
            raise ValueError('本入口只接受训练来源的真实接管题。')
        origin=root/'assets/navigation-stall-correction'/case_id
        target=root/'runs/corrections-v215'/case_id
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(origin,target)
    return load_batch(manifest,root,'train')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=SOURCE)
    p.add_argument('--check',action='store_true')
    args=p.parse_args();batch=verified_batch(args.root)
    if args.check:
        print(f'{batch.title}：{len(completed_tasks(batch,args.root))}/{len(batch.tasks)} 条已保存；双端接管验真通过。')
        return
    from valorant_lab.windows_app import main as show
    show(batch=batch,data_root=args.root)


if __name__=='__main__':main()
