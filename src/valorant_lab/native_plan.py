"""Native Windows formal recording; no Torch, model loading or inference."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import uuid
from .env import ROOT, validate_runtime, validate_assets
from .native_capture import local_config
from .dataset import write_json, sha256
from .plan_capture import make_request, finalize_plan_clip, scenario_bytes
from .resources import preflight, process_environment, root as resource_root


def record_plan(trial, *, root=ROOT, output=None):
    root = Path(root)
    output = Path(output) if output else resource_root('run', root)/'source-plan-clips'
    local = local_config(root)
    validate_runtime(local)
    # A pre-v2 DLL must not silently ignore the declaration flag.
    overlay = Path(local['project'])/'src/AgentLab/AgentBridge.SourceHuman.cs'
    if not overlay.is_file() or sha256(overlay) != sha256(root/'engine/overlay/AgentBridge.SourceHuman.cs'):
        raise ValueError('引擎未包含本版正式录制入口，请先运行 start_source_plan_recording.cmd 完成构建。')
    session = 'plan-job-'+uuid.uuid4().hex[:16]
    request = make_request(root, trial, recording_session=session)
    scenario = request['scenario']
    validate_assets(Path(local['maps_dir']), scenario['map'])
    preflight(output, request['capture_windows']*640*360*3+16*1024**2, temporary=False)
    job = resource_root('run', root)/'native-plan'/session
    job.mkdir(parents=True, exist_ok=False)
    capture = output/('plan-'+uuid.uuid4().hex[:16])
    output.mkdir(parents=True, exist_ok=True)
    # Declare before the process starts. The engine will copy these exact bytes
    # into its newly-created capture directory and include their SHA in native.json.
    write_json(job/'request.json', request)
    (job/'scenario.json').write_bytes(scenario_bytes(scenario))
    dotnet = Path(local['dotnet']).parent
    env = process_environment()
    env.update(DOTNET_ROOT=str(dotnet), DOTNET_CLI_TELEMETRY_OPTOUT='1',
               PATH=str(dotnet)+os.pathsep+env.get('PATH', ''))
    args = [local['godot'], '--path', local['project'], '--rendering-method', 'gl_compatibility',
            '--audio-driver', 'Dummy', '--resolution', '640x360', '--windowed', '--', '--dev',
            '--data-dir', str(job/'settings'), '--agent-config', str(job/'scenario.json'),
            '--agent-human', str(capture), '--agent-seed', str(request['engine_seed']), '--agent-source-human',
            '--source-capture-windows', str(request['capture_windows']),
            '--source-capture-request', str(job/'request.json')]
    if local.get('maps_dir'): args += ['--maps-dir', local['maps_dir']]
    with (job/'engine.log').open('wb') as log:
        process = subprocess.Popen(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            process.wait(timeout=1800)
        except subprocess.TimeoutExpired as error:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
            raise TimeoutError(f'录制窗口超过30分钟，已停止；原始证据保留在 {job}') from error
        if process.returncode:
            raise RuntimeError(f'录制引擎退出 {process.returncode}，检查日志：{job}')
    if not (capture/'native.json').is_file():
        raise ValueError(f'尚未生成有效录制；原始日志保留在 {job}')
    return finalize_plan_clip(capture)
