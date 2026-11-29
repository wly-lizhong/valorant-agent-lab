from copy import deepcopy
import pytest
from valorant_lab.env import ROOT
from valorant_lab.scenario import load_scenario
from valorant_lab.curriculum import allocate, load_curriculum, validate_resume_curriculum


def test_four_courses_share_contract_and_have_equal_transition_budget():
    config = load_scenario(ROOT / 'configs/lotus_shooting.json')
    paths, identity = load_curriculum(ROOT / 'configs/curricula/lotus_mixed_v1.json', 8, config)
    assert len(paths) == 8 and len(set(paths)) == 4
    assert [c['workers'] for c in identity['courses']] == [2]*4
    assert [c['scenario']['enemy_probability'] for c in identity['courses']] == [0,1,0,1]
    validate_resume_curriculum({'curriculum':identity}, identity, config)
    changed = deepcopy(identity); changed['courses'][0]['workers'] += 1
    with pytest.raises(ValueError, match='Resume'):
        validate_resume_curriculum({'curriculum':identity}, changed, config)
    with pytest.raises(ValueError, match='contract'):
        load_curriculum(ROOT / 'configs/curricula/lotus_mixed_v1.json', 8, {**config,'width':64})


@pytest.mark.parametrize('weights,count', [([1]*4,3),([1,0],4),([float('nan'),1],4)])
def test_allocation_refuses_missing_courses_or_invalid_weights(weights,count):
    with pytest.raises(ValueError):
        allocate(weights,count)


def test_old_single_course_resume_cannot_silently_change_task():
    config = load_scenario(ROOT / 'configs/lotus_shooting.json')
    validate_resume_curriculum({'scenario':config},None,config)
    with pytest.raises(ValueError,match='scenario'):
        validate_resume_curriculum({'scenario':config},None,{**config,'enemy_probability':0})
