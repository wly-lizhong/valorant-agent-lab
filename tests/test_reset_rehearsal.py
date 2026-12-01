import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
from valorant_lab.dataset import EpisodeWriter, load_episodes, sha256
from valorant_lab.env import ROOT
from valorant_lab.learning import OfflineSpaces, policy_kwargs
from valorant_lab.online_learning import RehearsalPPO
from valorant_lab.rehearsal_sampling import rehearsal_batch_indices
from valorant_lab.scenario import load_scenario, noop


@pytest.mark.parametrize("fraction,data", [(.25,None),(-.1,"data"),(.51,"data"),(float("nan"),"data"),(float("inf"),"data")])
def test_cli_rejects_reset_settings_before_environment_creation(fraction, data):
    from types import SimpleNamespace
    from valorant_lab.cli import train
    with pytest.raises(ValueError, match="Reset-prefix rehearsal"):
        train(SimpleNamespace(rehearsal_reset_prefix_fraction=fraction, rehearsal_data=data))


def test_reset_rehearsal_preserves_data_labels_and_exact_resume(tmp_path):
    config = load_scenario(ROOT / "configs/lotus_movement_combat.json")
    config.update(width=64, height=64)
    for split, seed in (("train", 42), ("validation", 100142)):
        writer = EpisodeWriter(tmp_path / "data", config, seed, source="script_test", split=split)
        for step in range(10):
            action = noop(config)
            if step >= 3:
                action[3] = 7
            writer.append(np.full((64,64,3), step + 10, np.uint8), action,
                          before={}, after={}, timing={})
        writer.finish({"is_success": True}, accepted=True)
    episodes = load_episodes(tmp_path / "data", config, allow_test_data=True)
    before = {p:sha256(p) for p in (tmp_path / "data").rglob("*") if p.is_file()}
    torch.set_num_threads(1)
    model = RehearsalPPO("CnnPolicy", OfflineSpaces(config), n_steps=2, batch_size=2,
                         policy_kwargs=policy_kwargs("normalized"), device="cpu", seed=42)
    details = model.configure_rehearsal(episodes, config, updates=1, batch_size=8, reset_prefix_fraction=.5)
    assert details["reset_prefix"] == {"version":1,"fraction":.5,"examples":3}
    assert len(model._rehearsal_dataset) == 10  # No validation frames enter the cache.
    cache = model._rehearsal_dataset.frames.clone()
    histories = model._rehearsal_dataset.histories.clone()
    normal, extra = rehearsal_batch_indices(model._rehearsal_indices,model._rehearsal_prefixes,8,.5,42,0)
    images, actions = model._rehearsal_batch()
    assert len(images) == 7  # Same update size as legacy with this small dataset.
    for row, (index, keep) in enumerate(extra, start=len(normal)):
        original, target = model._rehearsal_dataset.batch([index])
        assert torch.count_nonzero(images[row, :-3*keep]) == 0
        assert torch.equal(images[row, -3*keep:], original[0, -3*keep:])
        assert torch.equal(actions[row], target[0])
    assert torch.equal(cache,model._rehearsal_dataset.frames)
    assert torch.equal(histories,model._rehearsal_dataset.histories)
    model._rehearse()
    model.save(tmp_path / "checkpoint.zip")
    loaded = RehearsalPPO.load(tmp_path / "checkpoint.zip", device="cpu")
    assert not hasattr(loaded, "_rehearsal_prefixes")
    with pytest.raises(ValueError, match="changed on resume"):
        loaded.configure_rehearsal(episodes, config, updates=1, batch_size=8)
    loaded.configure_rehearsal(episodes, config, updates=1, batch_size=8, reset_prefix_fraction=.5)
    model._rehearse(); loaded._rehearse()
    assert model.rehearsal_updates == loaded.rehearsal_updates == 2
    assert all(torch.equal(t,loaded.policy.state_dict()[n]) for n,t in model.policy.state_dict().items())
    assert before == {p:sha256(p) for p in (tmp_path / "data").rglob("*") if p.is_file()}
    model.get_env().close()
