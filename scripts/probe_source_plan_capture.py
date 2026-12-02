"""One bounded native formal-flag smoke. Always script_test, never learning data."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from valorant_lab.dataset import write_json, sha256
from valorant_lab.native_capture import local_config
from valorant_lab.plan_capture import make_request, scenario_bytes, finalize_plan_clip, load_plan_clip
from valorant_lab.source_capture import read_json
from valorant_lab.resources import process_environment, preflight


def run(root, output, *, timeout=180):
    root, output = Path(root), Path(output)
    if not 30 <= timeout <= 180: raise ValueError('Smoke timeout must be between 30 and 180 seconds')
    # Formal contract requires 240-480 windows. Do not weaken it to make a
    # 16-window engineering smoke look like admissible formal data.
    request = make_request(root, 'T01', capture_windows=240, recording_session='formal-flag-smoke')
    preflight(output, 240*640*360*3+16*1024**2)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'request.json', request)
    (output/'scenario.json').write_bytes(scenario_bytes(request['scenario']))
    capture = output/('plan-'+uuid.uuid4().hex[:16])
    local = local_config(root)
    env = process_environment(server=sys.platform == 'linux')
    dotnet = Path(local['dotnet']).parent
    env.update(DOTNET_ROOT=str(dotnet), DOTNET_CLI_TELEMETRY_OPTOUT='1',
               PATH=str(dotnet)+os.pathsep+env.get('PATH', ''))
    args = [local['godot'], '--path', local['project'], '--rendering-method', 'gl_compatibility',
            '--audio-driver', 'Dummy', '--resolution', '640x360', '--windowed', '--', '--dev',
            '--data-dir', str(output/'settings'), '--agent-config', str(output/'scenario.json'),
            '--agent-human', str(capture), '--agent-seed', str(request['engine_seed']),
            '--agent-source-human', '--agent-source-test', '--source-test-recipe', 'micro_yaw',
            '--source-capture-windows', '240', '--source-capture-request', str(output/'request.json')]
    if local.get('maps_dir'): args += ['--maps-dir', local['maps_dir']]
    summary = dict(schema='source-plan-formal-flag-smoke-v1', status='running', started=time.time(),
                   learning_updates=0, capture_windows=240, human_acceptance_allowed=False,
                   request_sha256=sha256(output/'request.json'), scenario_file_sha256=sha256(output/'scenario.json'))
    write_json(output/'summary.json', summary)
    process = None
    try:
        with (output/'engine.log').open('wb') as log:
            process = subprocess.Popen(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            summary['engine_pid'] = process.pid; write_json(output/'summary.json', summary)
            process.wait(timeout=timeout)
            summary['exit_code'] = process.returncode
            if process.returncode: raise RuntimeError(f'Native engine exited {process.returncode}; see retained first engine.log')
        finalize_plan_clip(capture)
        meta, rows = load_plan_clip(capture)
        raw = read_json(capture/'native.json')
        assert raw['source'] == 'script_test' and raw['accepted'] is False
        assert meta['accepted'] is False and meta['train_eligible'] is False
        assert raw['request_sha256'] == summary['request_sha256']
        assert raw['scenario_file_sha256'] == summary['scenario_file_sha256']
        assert sha256(capture/'request.json') == summary['request_sha256']
        assert raw['complete'] and not raw['quality_issues'], raw['quality_issues']
        assert len(rows) == 240
        try: load_plan_clip(capture, for_learning=True)
        except ValueError as error: summary['learning_rejection'] = str(error)
        else: raise AssertionError('Scripted engineering clip was incorrectly admitted for learning')
        summary.update(status='completed', passed=True, clip_id=meta['clip_id'],
                       actual_horizontal_fov=raw['horizontal_fov'], windows=len(rows),
                       native_sha256=sha256(capture/'native.json'), source=raw['source'],
                       accepted=False, train_eligible=False)
    except BaseException as error:
        summary.update(status='failed', passed=False, first_error=repr(error))
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
            summary['exit_code'] = process.returncode
        summary.update(finished=time.time(), wall_seconds=time.time()-summary['started'])
        write_json(output/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=180)
    args = parser.parse_args()
    if sys.platform == 'linux':
        from valorant_lab.cloud import gpu_display
        with gpu_display() as graphics:
            os.environ.update(graphics); os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
            run(args.root, args.output, timeout=args.timeout)
    else:
        raise SystemExit('This smoke belongs on the Linux GPU server; Windows is reserved for human capture.')
