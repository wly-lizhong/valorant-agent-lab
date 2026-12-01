import numpy as np
import pytest

from valorant_lab.rehearsal_sampling import action_event_groups, event_rehearsal_indices, stationary_history_rows


def test_event_bins_use_only_selected_labels_and_preserve_zero_fraction():
    actions = np.zeros((10, 8), dtype=np.int64)
    actions[:, 4] = [0, 1, 1, 4, 4, 5, 5, 5, 8, 8]
    selected = np.arange(8)
    groups = action_event_groups(actions, selected, head=4, neutral=4)
    assert {k:v.tolist() for k,v in groups.items()} == {0:[0], 1:[1,2], 5:[5,6,7]}
    assert event_rehearsal_indices(selected, groups, batch_size=8, fraction=0., seed=1, update=2) is selected
    rows = event_rehearsal_indices(selected, groups, batch_size=8, fraction=.5, seed=1, update=2)
    assert np.array_equal(rows[:4], selected[:4])
    assert set(rows[4:]) <= {0,1,2,5,6,7}
    _, counts = np.unique(actions[rows[4:],4], return_counts=True)
    assert max(counts) - min(counts) <= 1
    assert np.array_equal(rows, event_rehearsal_indices(selected, groups, batch_size=8, fraction=.5, seed=1, update=2))


@pytest.mark.parametrize('fraction', [-.1,.6,float('nan'),float('inf')])
def test_reject_invalid_fractions(fraction):
    with pytest.raises(ValueError):
        event_rehearsal_indices(np.arange(8), {1:np.array([1])}, batch_size=8, fraction=fraction, seed=1, update=2)
    with pytest.raises(ValueError):
        stationary_history_rows(8, fraction, 1, 2)


def test_empty_event_pool_or_zero_rounded_count_fails():
    for fraction, groups in ((.5,{}),(.01,{1:np.array([1])})):
        with pytest.raises(ValueError):
            event_rehearsal_indices(np.arange(8), groups, batch_size=8, fraction=fraction, seed=1, update=2)


def test_history_selection_is_reproducible_without_replacement():
    a = stationary_history_rows(24,.25,1,2)
    assert len(set(a)) == 6 and min(a) >= 0 and max(a) < 24
    assert np.array_equal(a, stationary_history_rows(24,.25,1,2))
    assert len(stationary_history_rows(24,0.,1,2)) == 0


def test_opt_in_sampling_and_history_resume_without_changing_raw_data(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('stable_baselines3')
    from valorant_lab.dataset import EpisodeWriter, load_episodes, sha256
    from valorant_lab.env import ROOT
    from valorant_lab.learning import OfflineSpaces, policy_kwargs
    from valorant_lab.online_learning import RehearsalPPO
    from valorant_lab.scenario import load_scenario, noop
    config = load_scenario(ROOT/'configs/lotus_movement_combat.json')
    config.update(width=64,height=64)
    for split,seed in (('train',42),('validation',100142)):
        writer = EpisodeWriter(tmp_path/'data',config,seed,source='script_test',split=split)
        for step in range(16):
            action = noop(config)
            if step>=3: action[4] = (step%3 if split=='train' else 8)
            writer.append(np.full((64,64,3),step+10,np.uint8),action,before={},after={},timing={})
        writer.finish({'is_success':True},accepted=True)
    episodes = load_episodes(tmp_path/'data',config,allow_test_data=True)
    before = {p:sha256(p) for p in (tmp_path/'data').rglob('*') if p.is_file()}
    torch.set_num_threads(1)
    model = RehearsalPPO('CnnPolicy',OfflineSpaces(config),n_steps=2,batch_size=2,
        policy_kwargs=policy_kwargs('normalized'),device='cpu',seed=5)
    options=dict(updates=1,batch_size=12,reset_prefix_fraction=.25,pitch_event_fraction=.25,stationary_history_fraction=.5)
    model.configure_rehearsal(episodes,config,**options)
    assert 8 not in model._rehearsal_pitch_groups  # Validation-only label excluded.
    cache=model._rehearsal_dataset.frames.clone()
    x,y=model._rehearsal_batch()
    assert len(x)==12 and torch.equal(cache,model._rehearsal_dataset.frames)
    assert (y[:,4]!=8).all()
    rows=stationary_history_rows(9,.5,42,0)
    for row in rows:
        assert torch.equal(x[row,:3],x[row,-3:]) and torch.equal(x[row,3:6],x[row,-3:])
    model._rehearse();model.save(tmp_path/'checkpoint.zip')
    loaded=RehearsalPPO.load(tmp_path/'checkpoint.zip',device='cpu')
    assert not hasattr(loaded,'_rehearsal_pitch_groups')
    with pytest.raises(ValueError,match='changed on resume'):
        loaded.configure_rehearsal(episodes,config,**dict(options,stationary_history_fraction=0.))
    loaded.configure_rehearsal(episodes,config,**options)
    assert all(torch.equal(a,b) for a,b in zip(model._rehearsal_batch(),loaded._rehearsal_batch()))
    model._rehearse();loaded._rehearse()
    assert all(torch.equal(t,loaded.policy.state_dict()[n]) for n,t in model.policy.state_dict().items())
    assert before=={p:sha256(p) for p in (tmp_path/'data').rglob('*') if p.is_file()}
    model.get_env().close()
