"""Launch native source technical capture; Windows never loads a policy model."""
from __future__ import annotations
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
from .env import ROOT, validate_runtime, validate_assets
from .native_capture import local_config
from .dataset import write_json, sha256
from .scenario import load_scenario
from .source_capture import (finalize_clip, read_json, validate_prefix,
                             verify_handoff, prepare_prefix, load_clip)
from .resources import preflight

TRIALS = {
    '01': ('微小左右转向', 'micro_yaw', '站在原地。轻轻向左移动鼠标，停1秒，再向右；来回几次，最后回到大致原方向。不要开枪或走动。'),
    '02': ('微小上下转向', 'micro_pitch', '站在原地。轻轻向上、向下移动鼠标，每次停1秒；保持正常视角，不要看天或看地。'),
    '03': ('按住与松开', 'keys', '按W约1秒后完全松开1秒；再按A约半秒后松开，按D半秒后松开；最后按一次空格。'),
    '04': ('连续走路与转向', 'walk', '先按W走约1秒，松开，轻轻向右转；再走1秒、松开、向左转。按这个顺序慢慢重复。'),
    '05': ('点射连射与换弹', 'shoot', '先走1秒再停住，朝墙单点两次，每次相隔半秒；按住左键半秒后松开，再按一次R，等待换弹结束。无需找敌人。'),
    '06': ('重放后真人接管', 'handoff', '先自动重放第04条开头。看到核对通过后按Enter，松开所有键等待准备完成；轻轻修正方向，再走1秒、松开，完成后保存。'),
}


def source_identity(root):
    files = [root/'dependencies.lock.json', *sorted((root/'engine/overlay').glob('*.cs'))]
    return {p.relative_to(root).as_posix():sha256(p) for p in files}


def latest_walk_prefix(output, destination):
    candidates = sorted(Path(output).glob('source-*/capture.json'), key=lambda p:p.stat().st_mtime, reverse=True)
    for path in candidates:
        m=read_json(path)
        if m.get('trial')=='04' and m.get('accepted') and m.get('source')=='human':
            load_clip(path.parent,require_accepted=True)
            return prepare_prefix(path.parent,destination,windows=32)
    raise ValueError('请先完成并保存第04条；第06条将重放它的前2秒，不需要模型。')


def record_source(trial, *, root=ROOT, output=None, script_test=False, windows=None, prefix=None):
    root=Path(root);output=Path(output) if output else root/'runs/source-technical-clips'
    if trial not in TRIALS:raise ValueError('Unknown technical trial')
    length=windows if windows is not None else 320
    if type(length)is not int or not (16 if script_test else 240)<=length<=480:
        raise ValueError('技术片限定15–30秒；工程片另有短测试上限')
    local=local_config(root);validate_runtime(local)
    # Fail early if an old engine silently ignores the new command-line switch.
    overlay=Path(local['project'])/'src/AgentLab/AgentBridge.SourceHuman.cs'
    if not overlay.is_file() or sha256(overlay)!=sha256(root/'engine/overlay/AgentBridge.SourceHuman.cs'):
        raise ValueError('引擎未包含本版源策略录制器，请先运行项目安装/构建入口。')
    preflight(output,length*640*360*3+16*1024**2)
    job=root/'runs/native-source'/('job-'+uuid.uuid4().hex[:16]);job.mkdir(parents=True)
    if trial=='06' and prefix is None:prefix=latest_walk_prefix(output,job/'prefix')
    p=validate_prefix(prefix) if prefix else None
    config=p['scenario'] if p else load_scenario(root/'configs/lotus_route.json')
    config={**config,'width':640,'height':360,'render_width':640,'render_height':360,'max_steps':10000}
    if p and p['source_identity'] != source_identity(root):
        raise ValueError('接管前缀的引擎/动作实现与本机不一致，请使用匹配的录制版本。')
    validate_assets(Path(local['maps_dir']),config['map'])
    engine_seed=p['engine_seed'] if p else 26000+int(trial)
    capture=output/('source-'+uuid.uuid4().hex[:16]);output.mkdir(parents=True,exist_ok=True)
    write_json(job/'scenario.json',config)
    request={'split':'train','engine_seed':engine_seed,'trial':trial,'purpose':'technical_qa',
             'source_identity':source_identity(root),'recording_session':job.name}
    write_json(job/'request.json',request)
    dotnet=Path(local['dotnet']).parent;env=os.environ.copy()
    env.update(DOTNET_ROOT=str(dotnet),DOTNET_CLI_TELEMETRY_OPTOUT='1',PATH=str(dotnet)+os.pathsep+env.get('PATH',''))
    args=[local['godot'],'--path',local['project'],'--rendering-method','gl_compatibility',
          '--audio-driver','Dummy','--resolution','640x360','--windowed','--','--dev',
          '--data-dir',str(job/'settings'),'--agent-config',str(job/'scenario.json'),
          '--agent-human',str(capture),'--agent-seed',str(engine_seed),'--agent-source-human',
          '--source-capture-windows',str(length)]
    if local.get('maps_dir'):args+=['--maps-dir',local['maps_dir']]
    if prefix:args+=['--source-capture-prefix',str(Path(prefix).resolve())]
    if script_test:args+=['--agent-source-test','--source-test-recipe',TRIALS[trial][1]]
    start=time.monotonic();checked=False;anchors_copied=False
    with (job/'engine.log').open('wb') as log:
        process=subprocess.Popen(args,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if p and capture.is_dir() and not anchors_copied:
                    for name in p['expected_history']:shutil.copyfile(Path(prefix).parent/name,capture/name)
                    anchors_copied=True
                if p and not checked and (capture/'handoff.json').is_file():
                    # The bounded writer may still be flushing its last context image.
                    k=p['windows']
                    if all((capture/f'frame-{i:06d}.rgb.gz').is_file() for i in range(k-3,k)):
                        try:verdict=verify_handoff(prefix,capture)
                        except (EOFError,OSError):
                            time.sleep(.1);continue
                        write_json(capture/'handoff-verification.json',verdict);checked=True
                if time.monotonic()-start>(180 if script_test else 1800):
                    raise TimeoutError('Native technical recording timeout; raw evidence retained')
                time.sleep(.1)
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        if process.returncode:raise RuntimeError(f'录制引擎退出{process.returncode}；日志在 {job}')
    if p:
        first=verify_handoff(prefix,capture,first_human=True)
        write_json(capture/'first-human-verification.json',first)
        if not first['usable']:raise ValueError('接管后首帧或历史偏离，原始片段保留但不能作为有效纠正')
    return finalize_clip(capture,request,config)
