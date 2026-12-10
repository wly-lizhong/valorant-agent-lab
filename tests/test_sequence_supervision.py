"""Reaction loss masking preserves actual history and all later stop targets."""
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.sequence.contract import NOOP
from valorant_lab.sequence.supervision import takeover_idle_ranges, apply_takeover_idle_mask

torch = pytest.importorskip("torch")
from test_sequence_policy import model


def dataset(prefix=3, idle=9, split="train", active=True):
    n = prefix + idle + 4
    actions = np.tile(NOOP, (n, 1))
    if active:
        actions[prefix + idle:prefix + idle + 2, 3] = 3
    arrays = dict(actions=actions, expert=np.arange(n) >= prefix, valid=np.ones(n, bool))
    return SimpleNamespace(episodes=[dict(id="episode-a", split=split)], arrays=lambda i: arrays)


def test_only_short_takeover_reaction_is_selected():
    d = dataset()
    before = {k: v.copy() for k, v in d.arrays(0).items()}
    assert takeover_idle_ranges(d, 20) == {"episode-a": dict(start=3, end=12)}
    assert takeover_idle_ranges(d, 0) == {}
    assert takeover_idle_ranges(dataset(prefix=0), 20) == {}
    assert takeover_idle_ranges(dataset(idle=21), 20) == {}
    assert takeover_idle_ranges(dataset(active=False), 20) == {}
    assert takeover_idle_ranges(dataset(idle=0), 20) == {}
    for k in before:
        np.testing.assert_array_equal(before[k], d.arrays(0)[k])


def test_nontrain_invalid_or_discontinuous_data_is_not_masked():
    for split in ("validation", "dev", "test"):
        with pytest.raises(ValueError):
            takeover_idle_ranges(dataset(split=split), 20)
    d = dataset(); d.arrays(0)["valid"][1] = False
    assert takeover_idle_ranges(d, 20) == {}
    d = dataset(); d.arrays(0)["expert"][-1] = False
    assert takeover_idle_ranges(d, 20) == {}


@pytest.mark.parametrize("bad", [True, -1, 21, 1.2])
def test_invalid_configuration_is_rejected(bad):
    with pytest.raises(ValueError):
        takeover_idle_ranges(dataset(), bad)


def test_chunk_boundary_preserves_context_and_later_stops():
    torch = pytest.importorskip("torch")
    d = dataset(); arrays = d.arrays(0); ranges = takeover_idle_ranges(d, 20)
    total = 0
    for start, end in ((0, 8), (8, 16)):
        batch = {k: torch.as_tensor(v[start:end].copy())[None] for k, v in arrays.items()}
        batch["frames"] = torch.arange(8)[None] + start
        batch["reset"] = torch.tensor([[start == 0] + [False] * 7])
        batch["previous_actions"] = batch["actions"].clone()
        result, excluded = apply_takeover_idle_mask(batch, [dict(episode_id="episode-a", start=start, end=end)], ranges)
        total += excluded
        for k in batch:
            if k != "expert":
                assert result[k] is batch[k]
        assert torch.equal(batch["expert"], torch.as_tensor(arrays["expert"][start:end])[None])
        for local, absolute in enumerate(range(start, end)):
            assert bool(result["expert"][0, local]) == (absolute >= 12)
    assert total == 9


def test_no_effect_when_disabled_and_empty_rows_are_safe():
    torch = pytest.importorskip("torch")
    batch = dict(expert=torch.ones((2, 3), dtype=torch.bool), valid=torch.ones((2, 3), dtype=torch.bool))
    assert apply_takeover_idle_mask(batch, [None, None], {}) == (batch, 0)
    result, excluded = apply_takeover_idle_mask(batch, [None, dict(episode_id="other", start=0, end=3)], {"episode-a": dict(start=0, end=2)})
    assert excluded == 0 and torch.equal(result["expert"], batch["expert"])


def test_old_config_default_and_crop_interlock():
    pytest.importorskip("torch")
    from valorant_lab.sequence.training import TrainConfig
    TrainConfig().validate()
    assert TrainConfig().takeover_idle_mask_frames == 0
    with pytest.raises(ValueError):
        TrainConfig(takeover_idle_mask_frames=20, initial_idle_jitter=1).validate()


def test_warmup_keeps_identical_memory_and_excludes_reaction_gradients(model):
    from valorant_lab.sequence.training import sequence_chunk
    frames = torch.randn(1, 8, 112, 10, 18, requires_grad=True)
    batch = dict(frames=frames, actions=torch.tensor(NOOP).repeat(1, 8, 1),
                 previous_actions=torch.tensor(NOOP).repeat(1, 8, 1),
                 expert=torch.tensor([[False] * 3 + [True] * 5]),
                 valid=torch.ones((1, 8), dtype=torch.bool),
                 reset=torch.tensor([[True] + [False] * 7]))
    batch["actions"][0, 5:7, 3] = 3
    masked, n = apply_takeover_idle_mask(batch, [dict(episode_id="episode-a", start=0, end=8)],
                                         {"episode-a": dict(start=3, end=5)})
    with torch.no_grad():
        expected = model(frames, batch["previous_actions"], reset=batch["reset"], encoded=True)
    loss, state, count = sequence_chunk(model, masked, encoded=True)
    assert n == 2 and count == 3
    for actual, target in zip(state, expected.state):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    loss.backward()
    assert frames.grad[:, :5].abs().sum() == 0
    assert frames.grad[:, 5:].abs().sum() > 0
    assert batch["expert"].sum() == 5
