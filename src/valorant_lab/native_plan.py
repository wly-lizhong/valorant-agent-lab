"""Native Windows formal recording; no Torch, model loading or inference."""
from __future__ import annotations
import os
import json
import shutil
import time
from pathlib import Path
import subprocess
import uuid
from .env import ROOT, validate_runtime, validate_assets
from .native_capture import local_config
from .dataset import write_json, sha256
from .plan_capture import make_request, finalize_plan_clip, scenario_bytes
from .resources import preflight, process_environment, root as resource_root


def record_plan(trial, *, root=ROOT, output=None):
    return _record(trial=trial,root=root,output=output)


def record_correction(case_path, *, root=ROOT, output=None, script_test=False):
    """Native replay, verified pause, then local human capture; no inference.

    script_test is strictly engineering QA: the native source flag prevents it
    from becoming accepted human training data, even if it reaches the goal.
    """
    return _record(case_path=Path(case_path),root=root,output=output,script_test=script_test)


def wait_for_capture(process, capture, job, *, deadline, prefix_path=None, prefix=None, case_path=None):
    """A partial handoff file may be retried, but cannot bypass the deadline."""
    from .source_capture import verify_handoff
    capture=Path(capture);job=Path(job);copied=False;checked=False
    while process.poll() is None:
        if time.monotonic()>=deadline:
            raise TimeoutError(f'录制等待超时，已停止；原始证据保留在 {job}')
        if prefix and capture.is_dir() and not copied:
            shutil.copyfile(case_path,capture/'case.json')
            for name in prefix['expected_history']:shutil.copyfile(case_path.parent/name,capture/name)
            copied=True
        if prefix and not checked and (capture/'handoff.json').is_file():
            k=prefix['windows']
            if all((capture/f'frame-{i:06d}.rgb.gz').is_file() for i in range(k-3,k)):
                try:verdict=verify_handoff(prefix_path,capture)
                except (EOFError,OSError,json.JSONDecodeError) as error:
                    if not (job/'first-handoff-read-error.json').exists():
                        write_json(job/'first-handoff-read-error.json',dict(error=repr(error)))
                    time.sleep(.1);continue
                write_json(capture/'handoff-verification.json',verdict);checked=True
                if not verdict['usable']:
                    raise ValueError(f'纠错现场复现不一致，已停止；原始证据保留在 {capture}')
        time.sleep(.1)


def _record(*, trial=None, case_path=None, root=ROOT, output=None, script_test=False):
    root = Path(root)
    output = Path(output) if output else resource_root('run', root)/('source-plan-corrections' if case_path else 'source-plan-clips')
    local = local_config(root)
    validate_runtime(local)
    # A pre-v2 DLL must not silently ignore the declaration flag.
    overlay = Path(local['project'])/'src/AgentLab/AgentBridge.SourceHuman.cs'
    if not overlay.is_file() or sha256(overlay) != sha256(root/'engine/overlay/AgentBridge.SourceHuman.cs'):
        raise ValueError('引擎未包含本版正式录制入口，请先运行 start_source_plan_recording.cmd 完成构建。')
    session = 'plan-job-'+uuid.uuid4().hex[:16]
    if case_path:
        from .plan_takeover import make_correction_request
        from .source_capture import validate_prefix, verify_handoff
        request = make_correction_request(root,case_path,recording_session=session)
        prefix_path=case_path.parent/'prefix.json';prefix=validate_prefix(prefix_path)
        if script_test:request['capture_windows']=240
    else:
        request = make_request(root, trial, recording_session=session)
        prefix=None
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
    env = process_environment(server=os.name!='nt')
    env.update(DOTNET_ROOT=str(dotnet), DOTNET_CLI_TELEMETRY_OPTOUT='1',
               PATH=str(dotnet)+os.pathsep+env.get('PATH', ''))
    args = [local['godot'], '--path', local['project'], '--rendering-method', 'gl_compatibility',
            '--audio-driver', 'Dummy', '--resolution', '640x360', '--windowed', '--', '--dev',
            '--data-dir', str(job/'settings'), '--agent-config', str(job/'scenario.json'),
            '--agent-human', str(capture), '--agent-seed', str(request['engine_seed']), '--agent-source-human',
            '--source-capture-windows', str(request['capture_windows']),
            '--source-capture-request', str(job/'request.json')]
    if local.get('maps_dir'): args += ['--maps-dir', local['maps_dir']]
    if prefix:args += ['--source-capture-prefix',str(prefix_path.resolve())]
    if script_test:args += ['--agent-source-test','--source-test-recipe','handoff']
    deadline=time.monotonic()+(240 if script_test else 1800)
    with (job/'engine.log').open('wb') as log:
        process = subprocess.Popen(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for_capture(process,capture,job,deadline=deadline,prefix_path=prefix_path if prefix else None,
                             prefix=prefix,case_path=case_path)
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        if process.returncode:
            raise RuntimeError(f'录制引擎退出 {process.returncode}，检查日志：{job}')
    if not (capture/'native.json').is_file():
        raise ValueError(f'尚未生成有效录制；原始日志保留在 {job}')
    if prefix:
        first=verify_handoff(prefix_path,capture,first_human=True)
        write_json(capture/'first-human-verification.json',first)
        if not first['usable']:raise ValueError('接管后首帧或本地历史偏离，原始片段保留但不能学习。')
    return finalize_plan_clip(capture)
