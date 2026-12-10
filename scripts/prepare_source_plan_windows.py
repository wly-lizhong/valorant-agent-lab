"""Reuse an existing Windows runtime while building a new isolated recorder.

This bootstrap is stdlib-only. Maps, Godot, .NET and the ancestor venv are read
in place; only a bounded engine project is copied. No Git or model downloads.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from valorant_lab.resources import preflight, tree_bytes


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def _linked(path):
    return path.is_symlink() or (hasattr(os.path, 'isjunction') and os.path.isjunction(path))


def copy_runtime(source, destination):
    """Editor layout/folding cache is disposable and can exceed MAX_PATH.

    Keep imported assets and the existing NuGet restore for the offline build.
    Skipping only .godot/editor does not hide real editor-named project sources.
    """
    ordinary=shutil.ignore_patterns('.git','.vs','*.log')
    def ignored(directory,names):
        skip=set(ordinary(directory,names))
        if Path(directory).name=='.godot':skip.add('editor')
        return skip
    shutil.copytree(source,destination,ignore=ignored)


def _check_project(project):
    project = Path(project)
    if _linked(project): raise ValueError('Engine source must not be a link or junction')
    for parent, directories, files in os.walk(project, followlinks=False):
        for name in directories+files:
            if _linked(Path(parent, name)):
                raise ValueError('Engine source contains a link/junction; preserving it without copying')
    for name in ('CaValAim.csproj', 'project.godot', 'src/Main.cs', 'src/Game/GameSession.cs'):
        if not (project/name).is_file(): raise ValueError('Configured reusable engine project is incomplete: '+name)


def build_plan(root=ROOT):
    """Read-only selection and peak estimate, also usable for compatibility QA."""
    root = Path(root).resolve()
    lock = read_json(root/'dependencies.lock.json')
    expected = lock['upstream']['sha256']
    ancestors = [root, *root.parents]
    pinned = []
    for base in ancestors:
        try:
            if read_json(base/'dependencies.lock.json')['upstream']['sha256'] == expected:
                pinned.append(base)
        except (OSError, ValueError, KeyError): pass
    pythons = [base/'.venv-windows/Scripts/python.exe' for base in pinned]
    python = next((p for p in pythons if p.is_file()), None)
    selected = None
    if python:
        for base in pinned:
            config_path = next((base/name for name in ('local.windows.json', 'local.json') if (base/name).is_file()), None)
            if config_path is None: continue
            try: local = read_json(config_path)
            except (OSError, ValueError): continue
            if local.get('upstream_sha256') != expected: continue
            if not all(isinstance(local.get(k), str) and Path(local[k]).is_file() for k in ('godot', 'dotnet')): continue
            if not (Path(local.get('maps_dir', ''))/'maps/lotus/manifest.json').is_file(): continue
            if not (Path(local.get('project', ''))/'CaValAim.csproj').is_file(): continue
            current_project = Path(local['project']).resolve()
            if current_project.is_relative_to(root/'runs/source-plan-windows'):
                # After the first preparation local.windows.json points at the
                # isolated output. Reuse the original copy source rather than
                # nesting a new copied runtime on every GUI launch.
                receipt_path = current_project.parent/'prepare.json'
                state = read_json(receipt_path) if receipt_path.is_file() else {}
                if state.get('status') != 'ready' or state.get('root') != str(root):
                    raise ValueError('Configured isolated engine has no ready preparation receipt')
                original = Path(state.get('source_project', '')).resolve()
                if original.is_relative_to(root/'runs/source-plan-windows'):
                    raise ValueError('Refuse a recursive isolated-engine copy source')
                local = {**local, 'project': str(original)}
            selected = (config_path, local); break
    if selected is None:
        return {'mode': 'fresh_setup', 'root': str(root), 'python': str(root/'.venv-windows/Scripts/python.exe'),
                'reason': 'No complete pinned Windows runtime+venv was found in this project or its ancestors'}
    config_path, local = selected
    source = Path(local['project']).resolve()
    _check_project(source)
    identity = {'upstream_sha256': expected, 'runtime_copy_version':'no-editor-layout-cache-v2',
                'overlays': {p.name:checksum(p) for p in sorted((root/'engine/overlay').glob('*.cs'))},
                'base_sources': {p.relative_to(source).as_posix():checksum(p) for p in sorted((source/'src').rglob('*.cs'))},
                'csproj':checksum(source/'CaValAim.csproj'), 'project_godot':checksum(source/'project.godot')}
    navigation_art=root/'nav-assets/lotus.png'
    if navigation_art.exists():
        if checksum(navigation_art)!='d533af2a6fbc09f12579b2d33438a610d5846db61e56842ad3038087155851c2':
            raise ValueError('Navigation minimap identity mismatch')
        identity['navigation_minimap_sha256']=checksum(navigation_art)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    directory = root/'runs/source-plan-windows'/fingerprint[:16]
    project = directory/'CaValAim'
    if project.resolve() == source or not project.resolve().is_relative_to(root/'runs/source-plan-windows'):
        raise ValueError('Refuse to modify the existing/shared engine')
    size = tree_bytes(source)
    # Source copy plus bounded compiler/import overhead. No map/tool/venv copy.
    peak = size+256*1024**2
    return dict(mode='reuse', root=str(root), python=str(python.resolve()),
                inherited_config=str(config_path), runtime=local, source_project=str(source),
                project=str(project), directory=str(directory), fingerprint=fingerprint,
                identity=identity, expected_peak_bytes=peak, source_project_bytes=size)


def prepare(root=ROOT):
    if os.name != 'nt': raise ValueError('Windows runtime preparation must run on Windows')
    root = Path(root).resolve(); plan = build_plan(root)
    if plan['mode'] == 'fresh_setup':
        subprocess.run([sys.executable, str(root/'scripts/start_windows.py'), '--setup-only'], cwd=root, check=True)
        return root/'.venv-windows/Scripts/python.exe'
    python = Path(plan['python'])
    # Do not install/upgrade the shared environment behind another working copy.
    subprocess.run([str(python), '-c', 'import numpy, PIL, gymnasium, tkinter'], check=True, timeout=30)
    directory, project = Path(plan['directory']), Path(plan['project'])
    receipt = directory/'prepare.json'
    if directory.exists():
        old = read_json(receipt) if receipt.is_file() else {}
        if old.get('status') != 'ready' or old.get('fingerprint') != plan['fingerprint']:
            raise ValueError(f'Previous preparation is incomplete; preserving the first error in {directory}')
        dll = project/'.godot/mono/temp/bin/Debug/CaValAim.dll'
        if (not dll.is_file() or checksum(dll) != old.get('dll_sha256')
                or any(not (project/'src/AgentLab'/name).is_file() or checksum(project/'src/AgentLab'/name) != value
                       for name, value in plan['identity']['overlays'].items())):
            raise ValueError('Prepared engine changed; refusing to overwrite evidence')
        if 'navigation_minimap_sha256' in plan['identity']:
            art=project/'assets/maps/lotus.png'
            if not art.is_file() or checksum(art)!=plan['identity']['navigation_minimap_sha256']:
                raise ValueError('Prepared navigation minimap changed; preserving the existing runtime')
    else:
        occupied = tree_bytes(root/'runs/source-plan-windows')+tree_bytes(root/'.cache/managed')
        preflight(project, plan['expected_peak_bytes'], occupied_bytes=occupied)
        directory.mkdir(parents=True, exist_ok=False)
        state = {**plan, 'status': 'preparing', 'started': time.time()}
        write_json(receipt, state)
        try:
            copy_runtime(plan['source_project'], project)
            overlays = project/'src/AgentLab'; overlays.mkdir(parents=True, exist_ok=True)
            for path in sorted((root/'engine/overlay').glob('*.cs')):
                shutil.copyfile(path, overlays/path.name)
            if 'navigation_minimap_sha256' in plan['identity']:
                destination=project/'assets/maps/lotus.png'
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists() and checksum(destination)!=plan['identity']['navigation_minimap_sha256']:
                    raise ValueError('Preserving different existing minimap art')
                if not destination.exists():shutil.copyfile(root/'nav-assets/lotus.png',destination)
            temporary = directory/'tmp'; temporary.mkdir()
            dotnet = Path(plan['runtime']['dotnet']).resolve()
            env = os.environ.copy()
            env.update(DOTNET_ROOT=str(dotnet.parent), DOTNET_CLI_TELEMETRY_OPTOUT='1', DOTNET_NOLOGO='1',
                       DOTNET_CLI_HOME=str(directory/'dotnet-home'), PATH=str(dotnet.parent)+os.pathsep+env.get('PATH', ''),
                       TMP=str(temporary), TEMP=str(temporary), TMPDIR=str(temporary))
            # The reused engine has an existing dependency restore. No implicit
            # network retry or shared pip/SDK mutation when a build fails.
            with (directory/'build.log').open('wb') as log:
                subprocess.run([str(dotnet), 'build', str(project/'CaValAim.csproj'), '-c', 'Debug', '--nologo',
                                '--no-restore', '-m:1'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            with (directory/'import.log').open('wb') as log:
                subprocess.run([plan['runtime']['godot'], '--headless', '--editor', '--path', str(project),
                                '--import', '--quit'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            dll = project/'.godot/mono/temp/bin/Debug/CaValAim.dll'
            state.update(status='ready', dll_sha256=checksum(dll), finished=time.time())
            write_json(receipt, state)
        except BaseException as error:
            state.update(status='failed', first_error=repr(error), finished=time.time())
            write_json(receipt, state)
            raise
    # Only this working copy changes its private local config. The inherited
    # project's configuration, old engine, tools and maps remain untouched.
    config = {**plan['runtime'], 'project': str(project)}
    config_path = root/'local.windows.json'
    backup = directory/'previous-local.windows.json'
    if config_path.is_file() and not backup.exists(): shutil.copyfile(config_path, backup)
    write_json(config_path, config)
    return python


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--plan-only', action='store_true', help='Read-only runtime/space plan; no copy or build')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--corrections',action='store_true',help='Open verified model-failure takeover cases')
    args = parser.parse_args()
    if args.plan_only:
        print(json.dumps(build_plan(args.root), ensure_ascii=False, indent=2))
    else:
        python = prepare(args.root)
        if not args.prepare_only:
            env = os.environ.copy(); env['PYTHONPATH'] = str(args.root.resolve()/'src')
            subprocess.run([str(python), str(args.root/'scripts/record_source_plan.py'), 'gui-corrections' if args.corrections else 'gui', '--root', str(args.root.resolve())],
                           cwd=args.root, env=env, check=True)
