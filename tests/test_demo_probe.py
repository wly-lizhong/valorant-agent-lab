import numpy as np
from valorant_lab.demo_probe import behavior_metrics
from valorant_lab.scenario import load_scenario, action_sizes, noop
from valorant_lab.env import ROOT


def test_wrong_direction_and_post_fire_freeze_are_not_counted_as_learning():
    config = load_scenario(ROOT / 'configs/lotus_shooting.json')
    target = np.tile(noop(config), (6, 1))
    target[:2, 3] = 0
    target[2, 4] = 0
    target[2, 6] = 1
    target[3:, 0] = 1
    predicted = np.tile(noop(config), (6, 1))
    predicted[:2, 3] = len(config['yaw_bins']) - 1
    probabilities = [np.eye(size)[predicted[:, i]] for i, size in enumerate(action_sizes(config))]
    result = behavior_metrics(target, probabilities, config)
    assert result['metrics']['turn']['recall'] == 1  # Turns, but the wrong way.
    assert result['behaviors']['yaw_negative']['correct_direction'] == 0
    assert result['behaviors']['pitch_negative']['samples'] == 1
    assert result['behaviors']['movement_after_last_demonstrated_fire']['samples'] == 3
    assert result['behaviors']['movement_after_last_demonstrated_fire']['correct_axes'] == 0


def test_absent_fire_or_pitch_is_undefined_not_a_perfect_skill():
    config = load_scenario(ROOT / 'configs/lotus_shooting.json')
    target = np.tile(noop(config), (4, 1))
    p = [np.eye(size)[target[:, i]] for i, size in enumerate(action_sizes(config))]
    report = behavior_metrics(target, p, config)
    assert report['metrics']['fire']['recall'] is None
    assert report['behaviors']['pitch_negative']['mean_correct_direction_probability'] is None
    assert report['behaviors']['movement_after_last_demonstrated_fire']['samples'] == 0
