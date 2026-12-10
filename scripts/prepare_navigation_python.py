"""Small private OpenCV overlay; never upgrades the shared recorder environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

VERSION = '4.10.0.84'


def prepare_python(root, python):
    root = Path(root).resolve()
    tag = subprocess.check_output([str(python), '-c',
        'import sys;print(sys.implementation.cache_tag)'], text=True).strip()
    target = root/'runs/navigation-python'/('opencv-'+VERSION+'-'+tag)
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(root/'src'), str(target)])
    check = [str(python), '-c',
        "import cv2,numpy,PIL,gymnasium,tkinter,json; "
        "assert cv2.__version__=='4.10.0'; "
        "print(json.dumps({'opencv':cv2.__version__,'numpy':numpy.__version__,'cv2_file':cv2.__file__}))"]
    if not (target/'ready.json').exists():
        if target.exists():
            raise RuntimeError('导航依赖准备曾失败，已保留首错：'+str(target))
        sys.path.insert(0, str(root/'src'))
        from valorant_lab.resources import preflight, tree_bytes
        occupied = tree_bytes(root/'runs/navigation-python')+tree_bytes(root/'runs/source-plan-windows')
        preflight(target, 200*1024**2, occupied_bytes=occupied)
        target.mkdir(parents=True)
        tmp = target/'tmp'; tmp.mkdir()
        env.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
        print('正在准备导航专用图像依赖；原录制环境保持不变。', flush=True)
        try:
            with (target/'install.log').open('w', encoding='utf-8') as log:
                subprocess.run([str(python), '-m', 'pip', 'install', '--no-deps',
                    '--only-binary=:all:', '--no-cache-dir', '--disable-pip-version-check',
                    '--target', str(target), 'opencv-python-headless=='+VERSION],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            result = subprocess.check_output(check, env=env, text=True, timeout=30)
            receipt = json.loads(result)
            if not Path(receipt['cv2_file']).resolve().is_relative_to(target):
                raise RuntimeError('OpenCV没有来自导航私有目录')
            (target/'ready.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        except BaseException as exc:
            (target/'first-error.txt').write_text(repr(exc), encoding='utf-8')
            raise
    subprocess.run(check, env=env, check=True, capture_output=True, timeout=30)
    return env
