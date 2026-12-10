"""复用已核验题包的中文接管入口；本机不加载模型或复制游戏。"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE / 'src'))
from valorant_lab.dataset import sha256
from valorant_lab.recording_batch import load_batch, completed_tasks


def verified_batch(root, package, source=SOURCE):
    root, source = Path(root).resolve(), Path(source).resolve()
    if not isinstance(package, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', package):
        raise ValueError('题包名称无效。')
    manifest = root / 'configs' / f'recording_batch_{package}.json'
    receipt = json.loads((root / 'configs' / f'{package}_preflight.json').read_text(encoding='utf-8'))
    data = json.loads(manifest.read_text(encoding='utf-8'))
    tasks = data.get('tasks', [])
    if (receipt.get('status') != 'passed' or receipt.get('batch_sha256') != sha256(manifest)
            or receipt.get('linux_verified') is not True or receipt.get('windows_verified') is not True
            or not tasks or len(tasks) > 24 or len({t['id'] for t in tasks}) != len(tasks)
            or set(receipt.get('approved_task_ids', [])) != {t['id'] for t in tasks}):
        raise ValueError('题包尚未通过双端核验；请保留已有录制。')
    for label, directory in [('source_files', source), ('data_files', root)]:
        files = receipt.get(label)
        if not isinstance(files, dict) or not files:
            raise ValueError('题包缺少源码或数据身份清单。')
        for relative, expected in files.items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory) or not path.is_file() or sha256(path) != expected:
                raise ValueError(f'题包或录制程序已变化：{relative}；请核对配套版本。')
    # Validate the entire batch before copying any case, so a later non-train
    # task cannot leave a partially admitted package.
    for task in tasks:
        case_id = task.get('case_id', '')
        if task['split'] != 'train' or not re.fullmatch(r'[0-9a-f]{16}', case_id):
            raise ValueError('本入口只接受训练来源的真实接管题。')
    for task in tasks:
        origin = root / 'assets/navigation-corrections' / package / task['case_id']
        target = root / 'runs/corrections-v215' / task['case_id']
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(origin, target)
    return load_batch(manifest, root, 'train')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=SOURCE)
    parser.add_argument('--package', required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    batch = verified_batch(args.root, args.package)
    if args.check:
        print(f'{batch.title}：{len(completed_tasks(batch, args.root))}/{len(batch.tasks)} 条已保存；双端接管核验通过。')
        return
    from valorant_lab.windows_app import main as show
    show(batch=batch, data_root=args.root)


if __name__ == '__main__':
    main()
