"""Small path/first-error checks; fake SDK executables are never executed."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import pytest

spec = importlib.util.spec_from_file_location('plan_windows_prepare', Path(__file__).parents[1]/'scripts/prepare_source_plan_windows.py')
prepare_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(prepare_module)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if isinstance(value, dict) else value, encoding='utf-8')


def workspace(tmp_path):
    base = tmp_path/'project'; work = base/'runs/work/source'
    lock = {'upstream': {'sha256': 'a'*64}}
    write(base/'dependencies.lock.json', lock); write(work/'dependencies.lock.json', lock)
    write(base/'.venv-windows/Scripts/python.exe', 'not executable')
    write(base/'.tools/godot.exe', 'not executable'); write(base/'.tools/dotnet.exe', 'not executable')
    write(base/'assets/maps/maps/lotus/manifest.json', {})
    engine = base/'isolated-old-engine/CaValAim'
    for name in ('CaValAim.csproj', 'project.godot', 'src/Main.cs', 'src/Game/GameSession.cs'):
        write(engine/name, 'old source')
    write(work/'engine/overlay/AgentBridge.cs', 'new source')
    local = dict(upstream_sha256='a'*64, godot=str(base/'.tools/godot.exe'), dotnet=str(base/'.tools/dotnet.exe'),
                 project=str(engine), maps_dir=str(base/'assets/maps'))
    write(work/'local.windows.json', local); write(base/'local.windows.json', local)
    return base, work, engine


def test_plan_reuses_ancestor_tools_without_writing_or_copying(tmp_path):
    base, work, engine = workspace(tmp_path)
    before = (work/'local.windows.json').read_bytes()
    plan = prepare_module.build_plan(work)
    assert plan['mode'] == 'reuse'
    assert Path(plan['python']) == base/'.venv-windows/Scripts/python.exe'
    assert Path(plan['source_project']) == engine
    assert Path(plan['project']).is_relative_to(work/'runs/source-plan-windows')
    assert not Path(plan['directory']).exists()
    assert (work/'local.windows.json').read_bytes() == before
    assert plan['expected_peak_bytes'] < 2*1024**3


def test_already_prepared_local_config_does_not_nest_another_engine_copy(tmp_path):
    base, work, engine = workspace(tmp_path)
    first = prepare_module.build_plan(work)
    output = Path(first['project'])
    write(output/'CaValAim.csproj', 'new compiled project')
    write(output.parent/'prepare.json', {**first, 'status': 'ready'})
    local = json.loads((work/'local.windows.json').read_text()); local['project'] = str(output)
    write(work/'local.windows.json', local)
    again = prepare_module.build_plan(work)
    assert again['fingerprint'] == first['fingerprint']
    assert again['source_project'] == str(engine)
    assert again['project'] == first['project']


def test_fresh_machine_has_explicit_setup_plan(tmp_path):
    work = tmp_path/'new'; write(work/'dependencies.lock.json', {'upstream': {'sha256': 'b'*64}})
    assert prepare_module.build_plan(work)['mode'] == 'fresh_setup'


@pytest.mark.skipif(os.name != 'nt', reason='Windows-only setup branch; read-only planning tests are cross-platform')
def test_failed_build_preserves_old_runtime_and_never_blindly_retries(tmp_path, monkeypatch):
    base, work, engine = workspace(tmp_path)
    before = (work/'local.windows.json').read_bytes()
    base_before = (base/'local.windows.json').read_bytes()
    calls = []
    def fail_build(args, **kwargs):
        calls.append(args)
        if args[1] == 'build': raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0)
    monkeypatch.setattr(prepare_module.subprocess, 'run', fail_build)
    with pytest.raises(subprocess.CalledProcessError): prepare_module.prepare(work)
    plan = prepare_module.build_plan(work)
    receipt = json.loads((Path(plan['directory'])/'prepare.json').read_text())
    assert receipt['status'] == 'failed' and 'CalledProcessError' in receipt['first_error']
    assert (work/'local.windows.json').read_bytes() == before
    assert (base/'local.windows.json').read_bytes() == base_before
    assert (engine/'src/Main.cs').read_text() == 'old source'
    with pytest.raises(ValueError, match='Previous preparation is incomplete'): prepare_module.prepare(work)
    assert sum(args[1] == 'build' for args in calls) == 1
def test_runtime_copy_omits_editor_layout_but_keeps_imports_and_restore(tmp_path):
    source=tmp_path/'source';target=tmp_path/'deeper'/'runtime'
    for name in ('.godot/editor/long-folding.cfg','.godot/imported/map.ctex','.godot/mono/temp/obj/project.assets.json','src/Editor.cs'):
        file=source/name;file.parent.mkdir(parents=True,exist_ok=True);file.write_text('small fixture')
    prepare_module.copy_runtime(source,target)
    assert not (target/'.godot/editor').exists()
    assert (target/'.godot/imported/map.ctex').is_file()
    assert (target/'.godot/mono/temp/obj/project.assets.json').is_file()
    assert (target/'src/Editor.cs').is_file()

