import pytest
from valorant_lab.scenario import digest
from valorant_lab.sequence.sampling_identity import (
    case_sampling_key,sampling_identity,verify_sampling_identity)


def test_historical_case_algorithm_and_seed_namespaces():
    case='dev-startup_recovery-09'
    expected=int(digest({'case':case})[:8],16)
    a=sampling_identity(case,204630,forward_seed=12077)
    assert a['policy_sampling_key']==expected!=a['engine_seed']
    assert sampling_identity(case,7,forward_seed=12077)['policy_sampling_key']==expected
    assert case_sampling_key('other-case')!=expected
    assert verify_sampling_identity(a,case,204630,forward_seed=12077)==expected


def test_replay_rejects_engine_seed_as_policy_key_and_config_mismatch():
    a=sampling_identity('case',42,forward_seed=12077)
    for changed in [dict(a,policy_sampling_key=42),dict(a,forward_period=3),
                    dict(a,forward_seed=12078),dict(a,case_id='other'),None]:
        with pytest.raises(ValueError):
            verify_sampling_identity(changed,'case',42,forward_seed=12077)


def test_deterministic_mode_still_records_both_identities():
    a=sampling_identity('case',42)
    assert a['forward_seed'] is None and a['look_seed'] is None
    assert a['forward_period']==1
    with pytest.raises(ValueError):sampling_identity('case',42,forward_period=3)
    with pytest.raises(ValueError):sampling_identity('case',True)
