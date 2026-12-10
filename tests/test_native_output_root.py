"""The recorder must save where the launched UI checks and uploads its data."""
import json
from pathlib import Path
import pytest
from valorant_lab import native_capture
from valorant_lab.scenario import load_scenario


@pytest.mark.parametrize('explicit_output', [False, True])
def test_launched_data_root_controls_import_destination(monkeypatch, tmp_path, explicit_output):
    source = Path(native_capture.__file__).resolve().parents[2]
    config = load_scenario(source / 'configs/lotus_route.json')
    config['require_real_map'] = False
    data_root = tmp_path / 'recording-machine'
    requested = tmp_path / 'explicit-export' if explicit_output else None
    expected = requested if explicit_output else data_root / 'runs/demonstrations-v215'
    seen = []
    monkeypatch.setattr(native_capture, 'local_config', lambda root: {
        'dotnet': str(tmp_path / 'dotnet.exe'), 'godot': 'fake-engine', 'project': str(source)})
    monkeypatch.setattr(native_capture, 'validate_runtime', lambda _: None)
    monkeypatch.setattr(native_capture, 'load_scenario', lambda _: config)
    monkeypatch.setattr(native_capture.subprocess, 'Popen', lambda *a, **kw: object())
    monkeypatch.setattr(native_capture, '_wait_native', lambda *a, **kw: None)

    def imported(job, output):
        seen.append((job, Path(output)))
        episode = Path(output) / 'episode-0123456789abcdef'
        episode.mkdir(parents=True)
        (episode / 'episode.json').write_text(json.dumps({'accepted': True}))
        return episode

    monkeypatch.setattr(native_capture, 'import_capture', imported)
    result = native_capture.record_native(scenario='fixture', root=data_root, output=requested)
    assert seen[0][0].is_relative_to(data_root / 'runs/native')
    assert seen[0][1] == expected
    assert result.is_relative_to(expected)
