"""Quality failure must not falsify the real successful terminal outcome."""
import copy
import json

import pytest

from valorant_lab.dataset import write_json
from valorant_lab.scenario import load_scenario
from valorant_lab.env import ROOT
from valorant_lab.takeover import (QUALITY_KIND, create_takeover_case, load_takeover_case,
                                  navigation_stall_evidence, verify_takeover)
from test_takeover_cases import inputs, state, replace_payload


def source():
    config = load_scenario(ROOT / 'configs/lotus_route.json')
    rows, frames = inputs(config, length=68)
    for row in rows:
        row['info'].update(enemies_spawned=0, enemy_states=[])
    rows[-1]['info'].update(is_success=True, termination_reason='success')
    initial = state(config, 0, enemies_spawned=0, enemy_states=[])
    return config, rows, frames, initial


def create(tmp_path):
    config, rows, frames, initial = source()
    before = copy.deepcopy(rows)
    path = create_takeover_case(tmp_path, config, 42, rows, frames, initial_state=initial,
        split='train', model_hash='a'*64, failure_kind=QUALITY_KIND)
    assert rows == before
    return path, config, rows, frames


def test_successful_episode_retains_outcome_and_exact_stall_boundary(tmp_path):
    path, config, rows, frames = create(tmp_path)
    case = load_takeover_case(path)
    assert case['source_final'] == rows[-1]['info']
    assert case['source_final']['is_success'] is True
    assert case['takeover_step'] == 60
    assert case['quality_failure']['actual_action_seconds'] == 3.
    assert case['quality_failure']['stationary_state_span_seconds'] == pytest.approx(2.95)
    prefix = json.loads((path.parent/'replay-prefix.json').read_text(encoding='utf-8'))
    assert len(prefix['actions']) == 60
    assert [r['step'] for r in prefix['actions']] == list(range(60))
    receipt = verify_takeover(path, rows[59]['info'], [frames[i] for i in range(57,61)])
    assert receipt['usable']
    assert [r['observation_step'] for r in receipt['image_metrics']] == [57,58,59,60]


@pytest.mark.parametrize('change', ['short', 'enemy', 'reloading', 'equip', 'airborne', 'moving', 'displaced', 'action'])
def test_no_quality_question_without_the_declared_actual_evidence(change):
    config, rows, _, _ = source()
    states = [r['info'] for r in rows[:60]]
    if change == 'short': states = states[:59]
    elif change == 'enemy': states[30].update(enemies_spawned=1)
    elif change == 'reloading': states[30]['reloading'] = True
    elif change == 'equip': states[30]['equip_left'] = .1
    elif change == 'airborne': states[30]['grounded'] = False
    elif change == 'moving': states[30]['speed'] = .2
    elif change == 'displaced': states[30]['position'][0] = .03
    elif change == 'action': states[30]['action_applied'][0] = 1
    with pytest.raises(ValueError, match='No evidenced'):
        navigation_stall_evidence(states, config)


@pytest.mark.parametrize('change', ['claim_only', 'lower_threshold', 'different_boundary', 'prefix_action'])
def test_serialized_quality_proof_is_recomputed_not_trusted(tmp_path, change):
    path, _, _, _ = create(tmp_path)
    case = json.loads(path.read_text(encoding='utf-8'))
    if change == 'claim_only': case.pop('quality_failure')
    elif change == 'lower_threshold': case['quality_failure']['rule']['minimum_seconds'] = 1
    elif change == 'different_boundary': case['quality_failure']['detected_step'] = 59
    else:
        replace_payload(path, 'replay-prefix.json',
            lambda p:p['actions'][20]['after']['action_applied'].__setitem__(0, 1))
        case = json.loads(path.read_text(encoding='utf-8'))
    write_json(path, case)
    with pytest.raises(ValueError): load_takeover_case(path)


def test_quality_trigger_cannot_bypass_train_partition_or_terminal_requirement(tmp_path):
    config, rows, frames, initial = source()
    for split in ('dev','validation','test'):
        with pytest.raises(ValueError):
            create_takeover_case(tmp_path, config,42,rows,frames,initial_state=initial,
                split=split, model_hash='a'*64, failure_kind=QUALITY_KIND)
    with pytest.raises(ValueError, match='failed source'):
        create_takeover_case(tmp_path,config,42,rows,frames,initial_state=initial,
            split='train',model_hash='a'*64)
    rows[-1]['info']['termination_reason'] = ''
    with pytest.raises(ValueError, match='incomplete'):
        create_takeover_case(tmp_path,config,42,rows,frames,initial_state=initial,
            split='train',model_hash='a'*64,failure_kind=QUALITY_KIND)
    assert not list(tmp_path.iterdir())


def test_quality_takeover_import_labels_only_two_human_actions_with_real_history(tmp_path):
    from test_native_takeover import job_fixture
    from valorant_lab.native_capture import import_capture
    from valorant_lab.dataset import load_episodes, expert_sample_indices, DemonstrationDataset
    path, config, rows, frames = create(tmp_path/'origin')
    job, _ = job_fixture(tmp_path/'record', config, case_data=(path, rows, frames))
    output = tmp_path/'demonstrations'
    import_capture(job, output)
    episodes = load_episodes(output, config)
    assert episodes[0][1]['correction']['source_final']['is_success'] is True
    assert episodes[0][1]['correction']['quality_failure']['actual_action_seconds'] == 3.
    assert expert_sample_indices(episodes).tolist() == [60,61]
    dataset = DemonstrationDataset(episodes)
    observation, action = dataset[0]
    assert len(dataset) == 2 and action[0] == 1
    assert observation[:,0,0].tolist() == [57]*3+[58]*3+[59]*3+[60]*3
