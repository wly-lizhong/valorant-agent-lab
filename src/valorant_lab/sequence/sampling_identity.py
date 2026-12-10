"""Explicit episode RNG identity; engine reset seeds are a different namespace."""
from ..scenario import digest


def case_sampling_key(case_id):
    if not isinstance(case_id, str) or not case_id:
        raise ValueError('A nonempty public case ID is required for sampling')
    # Preserve the exact algorithm used by historical coverage evaluations.
    return int(digest({'case': case_id})[:8], 16)


def sampling_identity(case_id, engine_seed, *, forward_seed=None, look_seed=None,
                      forward_period=1):
    for value in (engine_seed, forward_seed, look_seed):
        if value is not None and (type(value) is not int or not 0 <= value < 2**32):
            raise ValueError('Sampling and engine seeds must be uint32 integers')
    if engine_seed is None or (forward_seed is not None and look_seed is not None):
        raise ValueError('Record the engine seed and one stochastic head mode')
    if type(forward_period) is not int or forward_period not in (1,3) or (
            forward_period != 1 and forward_seed is None):
        raise ValueError('Forward correlation requires an explicit forward seed')
    return dict(schema='sequence-episode-sampling-v1', case_id=case_id,
                engine_seed=engine_seed, policy_sampling_key=case_sampling_key(case_id),
                key_algorithm='scenario-digest-case-first8hex-v1',
                forward_seed=forward_seed, look_seed=look_seed,
                forward_period=forward_period)


def verify_sampling_identity(record, case_id, engine_seed, **kwargs):
    expected=sampling_identity(case_id,engine_seed,**kwargs)
    if record != expected:
        raise ValueError('Episode RNG identity differs; never substitute the engine seed')
    return expected['policy_sampling_key']
