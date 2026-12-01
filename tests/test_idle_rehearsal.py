import numpy as np
import pytest

from valorant_lab.rehearsal_sampling import cap_idle_run_indices


def test_idle_cap_keeps_actions_episode_boundaries_and_endpoints():
    labels = np.zeros((20, 8), dtype=np.int64)
    labels[5, 3] = 1   # Aim while stopped must remain.
    labels[13, 6] = 1  # Fire while stopped must remain.
    original = labels.copy()
    selected = np.arange(20)
    kept = cap_idle_run_indices(labels, selected, [10, 10], np.zeros(8), 2)
    assert kept.tolist() == [0, 4, 5, 6, 9, 10, 12, 13, 14, 19]
    assert np.array_equal(labels, original)
    assert cap_idle_run_indices(labels, selected, [10, 10], np.zeros(8), 0) is selected
    assert cap_idle_run_indices(labels, selected, [10, 10], np.zeros(8), 2, [False, True]).tolist() == list(range(10)) + [10, 12, 13, 14, 19]


def test_gaps_in_selected_samples_break_idle_runs():
    labels = np.zeros((10, 8), dtype=np.int64)
    selected = np.array([0, 1, 2, 5, 6, 7, 8, 9])
    assert cap_idle_run_indices(labels, selected, [10], np.zeros(8), 2).tolist() == [0, 2, 5, 9]


@pytest.mark.parametrize('cap', [-1, .5, True])
def test_invalid_cap_rejected(cap):
    with pytest.raises(ValueError):
        cap_idle_run_indices(np.zeros((2, 8), dtype=int), np.arange(2), [2], np.zeros(8), cap)


def test_invalid_partition_and_eligibility_rejected():
    for lengths, eligible in (([1], None), ([2], [True, False]), ([2], [1])):
        with pytest.raises(ValueError):
            cap_idle_run_indices(np.zeros((2, 8), dtype=int), np.arange(2), lengths, np.zeros(8), 2, eligible)


def test_idle_sampling_is_train_only_and_resumes_exactly(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('stable_baselines3')
    from valorant_lab.dataset import EpisodeWriter, load_episodes, sha256
    from valorant_lab.env import ROOT
    from valorant_lab.learning import OfflineSpaces, policy_kwargs
    from valorant_lab.online_learning import RehearsalPPO
    from valorant_lab.scenario import load_scenario, noop
    config = load_scenario(ROOT/'configs/lotus_recovery.json')
    config.update(width=64, height=64)
    for split, seed in (('train', 42), ('validation', 100142)):
        writer = EpisodeWriter(tmp_path/'data', config, seed, source='script_test', split=split)
        for step in range(20):
            action = noop(config)
            if step in (2, 3, 12, 19): action[4] = 1 if split == 'train' else 8
            writer.append(np.full((64,64,3), step+1, np.uint8), action, before={}, after={}, timing={})
        writer.finish({'is_success': True}, accepted=True)
    episodes = load_episodes(tmp_path/'data', config, allow_test_data=True)
    hashes = {p:sha256(p) for p in (tmp_path/'data').rglob('*') if p.is_file()}
    torch.set_num_threads(1)
    model = RehearsalPPO('CnnPolicy', OfflineSpaces(config), n_steps=2, batch_size=2,
        policy_kwargs=policy_kwargs('normalized'), device='cpu', seed=5)
    options = dict(updates=1, batch_size=8, reset_prefix_fraction=.25, idle_run_cap=2, idle_scenario_ids=[config['id']])
    details = model.configure_rehearsal(episodes, config, **options)
    assert details['sampling']['idle_run_cap']['removed_samples'] == 10
    assert model._rehearsal_indices.tolist() == [2, 3, 4, 11, 12, 13, 18, 19]
    x, y = model._rehearsal_dataset.batch([12])
    assert x[0,:,0,0].tolist() == [10]*3 + [11]*3 + [12]*3 + [13]*3
    assert not bool((model._rehearsal_batch()[1][:,4] == 8).any())
    model._rehearse(); model.save(tmp_path/'model.zip')
    loaded = RehearsalPPO.load(tmp_path/'model.zip', device='cpu')
    with pytest.raises(ValueError, match='changed on resume'):
        loaded.configure_rehearsal(episodes, config, **dict(options, idle_run_cap=1))
    loaded.configure_rehearsal(episodes, config, **options)
    assert all(torch.equal(a,b) for a,b in zip(model._rehearsal_batch(), loaded._rehearsal_batch()))
    model._rehearse(); loaded._rehearse()
    assert all(torch.equal(v, loaded.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
    assert hashes == {p:sha256(p) for p in hashes}
    model.get_env().close()
