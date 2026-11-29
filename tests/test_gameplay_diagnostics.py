import json
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.env import ROOT
from valorant_lab.scenario import load_scenario, noop
from valorant_lab.gameplay_diagnostics import EpisodeDiagnostics, render_diagnostics
from valorant_lab.dataset import write_json


def test_event_timing_keeps_requests_actual_motion_and_pre_action_pixels_separate(tmp_path):
    config = load_scenario(ROOT / 'configs/lotus_close_engagement.json')
    directory = tmp_path / 'episode-0000'
    directory.mkdir()
    collector = EpisodeDiagnostics(directory, config, frame_limit=4, interval=1)
    probabilities = {'head_probabilities': [[.8, .2]] * 8}
    before = {'position': [0, 0, 0], 'shots': 0, 'hits': 0, 'kills': 0}
    action = noop(config); action[6] = 1
    after = {**before, 'shots': 1, 'hits': 1, 'kills': 1}
    collector.record(0, np.zeros((64,64,3), np.uint8), action, before, after, probabilities)
    action[6], action[0] = 0, 1
    collector.record(1, np.ones((64,64,3), np.uint8), action, after, after, probabilities)
    moved = {**after, 'position': [1, 0, 0]}
    collector.record(2, np.full((64,64,3), 2, np.uint8), action, after, moved, probabilities)
    metadata = collector.finish(np.full((64,64,3), 3, np.uint8), moved)
    data = json.loads((directory / 'diagnostics.json').read_text(encoding='utf-8'))
    events = {e['event']: e['action_index'] for e in data['events']}
    assert events['kill'] == 0 and events['move_request_after_kill'] == 1
    assert events['translation_after_kill'] == 2
    assert len(data['frames']) == 4 and data['frames'][0]['timing'] == 'pre_action'
    assert all(f['visible_target'] is None for f in data['frames'])
    write_json(tmp_path / 'report.json', {'split': 'dev', 'clock': 'lockstep',
        'episodes': [{'engine_seed': 200042, 'diagnostics': metadata}]})
    page = render_diagnostics(tmp_path / 'report.json', tmp_path / 'review.html')
    assert '0.200' in page.read_text(encoding='utf-8')
    with pytest.raises(FileExistsError):
        render_diagnostics(tmp_path / 'report.json', page)
    (directory / 'diagnostic-frames/000.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        render_diagnostics(tmp_path / 'report.json', tmp_path / 'other.html')


def test_keyframe_budget_and_tail_idle_are_bounded(tmp_path):
    config = load_scenario(ROOT / 'configs/lotus_route.json')
    collector = EpisodeDiagnostics(tmp_path, config, frame_limit=4, interval=1)
    for step in range(250):
        collector.record(step, np.zeros((64,64,3), np.uint8), noop(config), {}, {},
                         {'head_probabilities': [[1.,0.]] * 8})
    collector.finish(np.zeros((64,64,3), np.uint8), {})
    assert len(collector.frames) <= 4
    assert collector.idle == 250
    assert [e['action_index'] for e in collector.events if e['event']=='idle_2s'] == [39]


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_diagnostic_decisions_preserve_saved_policy_and_sample_rng(tmp_path,device):
    torch = pytest.importorskip('torch')
    PPO = pytest.importorskip('stable_baselines3').PPO
    from valorant_lab.learning import OfflineSpaces, policy_kwargs
    from valorant_lab.policy_actions import PolicyActions, selection_settings
    torch.set_num_threads(1)
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA device unavailable')
    config = load_scenario(ROOT / 'configs/lotus_route.json')
    config.update(width=64, height=64)
    model = PPO('CnnPolicy', OfflineSpaces(config), n_steps=2, batch_size=2,
                policy_kwargs=policy_kwargs('normalized-relu'), device=device, seed=42)
    pixels = np.random.default_rng(8).integers(0,256,(12,64,64),dtype=np.uint8)
    for mode in ('mode','sample'):
        settings = selection_settings(SimpleNamespace(action_selection=mode))
        a, b = PolicyActions(model, settings, 42), PolicyActions(model, settings, 42)
        for _ in range(12):
            action, details = b.predict_with_diagnostics(pixels)
            assert np.array_equal(a.predict(pixels), action)
            assert all(abs(sum(p)-1) < 1e-5 for p in details['head_probabilities'])
    model.get_env().close()
