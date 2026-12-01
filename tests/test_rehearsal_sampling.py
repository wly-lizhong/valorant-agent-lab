import numpy as np
import pytest

from valorant_lab.rehearsal_sampling import reset_prefix_examples, rehearsal_batch_indices


def episode(steps, split="train"):
    return (None, {"steps": steps, "split": split})


def test_prefix_windows_follow_selected_actions_without_crossing_episodes():
    episodes = [episode(8), episode(5), episode(2), episode(4)]
    selected = np.array([3, 4, 5, 6, 7, 12, 13, 14])
    # A full idle-only episode is absent; a zero-idle episode is not duplicated.
    assert reset_prefix_examples(episodes, selected).tolist() == [[3, 1], [4, 2], [5, 3], [12, 1]]


@pytest.mark.parametrize("selected", [[], [-1], [8], [1, 1], [2, 1], [1.5], [1, 3, 4]])
def test_rejects_invalid_or_non_suffix_indices(selected):
    with pytest.raises(ValueError):
        reset_prefix_examples([episode(5)], selected)


def test_never_accepts_validation_or_test_episodes():
    for split in ("validation", "dev", "test"):
        with pytest.raises(ValueError, match="training episodes"):
            reset_prefix_examples([episode(5, split)], [2, 3, 4])


def test_legacy_sampling_and_counter_resume_are_identical():
    indices = np.arange(30)
    prefixes = np.array([[1, 1], [2, 2], [3, 3]])
    expected = np.random.default_rng(np.random.SeedSequence([42, 17])).choice(indices, size=8, replace=False)
    normal, extra = rehearsal_batch_indices(indices, prefixes, 8, 0., 42, 17)
    assert np.array_equal(normal, expected) and len(extra) == 0
    a = rehearsal_batch_indices(indices, prefixes, 8, .25, 42, 18)
    b = rehearsal_batch_indices(indices, prefixes, 8, .25, 42, 18)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert len(a[0]) == 6 and len(a[1]) == 2
    assert len(set(a[1][:, 0])) == 2


@pytest.mark.parametrize("fraction", [-.1, .51, float("nan"), float("inf")])
def test_fraction_is_bounded(fraction):
    with pytest.raises(ValueError, match="fraction"):
        rehearsal_batch_indices(np.arange(5), np.array([[1, 1]]), 4, fraction, 42, 0)
