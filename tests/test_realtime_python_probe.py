import gc
import pytest
from valorant_lab.sequence.realtime_python_probe import PythonInferenceProbe


class Work:
    def run(self, value, *, fail=False):
        if fail:
            raise LookupError('original error')
        return value + 1


def test_probe_preserves_result_exception_methods_and_callbacks():
    work = Work()
    prior = list(gc.callbacks)
    enabled = gc.isenabled()
    probe = PythonInferenceProbe()
    with pytest.raises(LookupError, match='original error'):
        with probe:
            probe.wrap(work, 'run', 'work')
            assert work.run(7) == 8
            work.run(9, fail=True)
    assert 'run' not in vars(work)
    assert work.run(11) == 12
    assert gc.callbacks == prior
    assert gc.isenabled() == enabled
    data = probe.snapshot()
    assert data['complete'] and not data['train_eligible']
    assert [x['failed'] for x in data['events']] == [False, True]


def test_nested_scopes_and_real_gc_are_attributed_without_disabling_gc():
    probe = PythonInferenceProbe()
    with probe:
        with probe.scope('outer'):
            with probe.scope('inner'):
                gc.collect(0)
    data = probe.snapshot()
    inner, outer = data['events']
    assert inner['parent'] == outer['id']
    paired = [x for x in data['gc_events'] if x['scope'] == inner['id']]
    assert [x['phase'] for x in paired] == ['start', 'stop']
    assert paired[1]['wall'] >= paired[0]['wall']
    assert inner['wall_ms'] >= 0 and inner['thread_cpu_ms'] >= 0


def test_probe_cap_fails_without_hiding_incomplete_history():
    probe = PythonInferenceProbe(limit=1)
    with pytest.raises(RuntimeError, match='budget'):
        with probe:
            with probe.scope('one'):
                with probe.scope('two'):
                    pass
    assert not probe.snapshot()['complete']
    assert probe._gc not in gc.callbacks


def test_preexisting_instance_method_and_context_ownership():
    work = Work()
    original = lambda value: value * 3
    work.run = original
    probe = PythonInferenceProbe()
    with probe:
        probe.wrap(work, 'run', 'owned')
        assert work.run(4) == 12
        with pytest.raises(RuntimeError, match='nested'):
            probe.__enter__()
        with pytest.raises(RuntimeError, match='Export'):
            probe.snapshot()
    assert work.run is original
