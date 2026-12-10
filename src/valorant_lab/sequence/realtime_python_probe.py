"""Opt-in, bounded CPU/GC attribution; no model/clock or CUDA synchronization.

This diagnostic is not a speed optimization. Timers can perturb the workload,
so a matching uninstrumented control is required. Export only after gameplay.
"""
from contextlib import contextmanager
from functools import wraps
import gc
import threading
import time


class PythonInferenceProbe:
    def __init__(self, limit=16384):
        if type(limit) is not int or limit < 1:
            raise ValueError("Positive finite event limit required")
        self.limit = limit
        self.events = []
        self.gc_events = []
        self.stack = []
        self.overflow = False
        self._restores = []
        self._entered = False
        self._sequence = 0
        self._thread = None

    def _gc(self, phase, info):
        if len(self.gc_events) >= self.limit:
            self.overflow = True
            return
        self.gc_events.append(dict(phase=phase, wall=time.perf_counter(),
            thread_cpu=time.thread_time(), generation=info['generation'],
            collected=info.get('collected', 0),
            thread=threading.get_ident(),
            scope=self.stack[-1] if self.stack and threading.get_ident() == self._thread else None))

    @contextmanager
    def scope(self, name):
        if not self._entered:
            raise RuntimeError("Enter the explicit diagnostic context first")
        if threading.get_ident() != self._thread:
            raise RuntimeError('Scope must stay on its owning inference thread')
        if self._sequence >= self.limit:
            self.overflow = True
            raise RuntimeError("Diagnostic event budget exhausted")
        identity = self._sequence
        self._sequence += 1
        parent = self.stack[-1] if self.stack else None
        started = time.perf_counter()
        cpu = time.thread_time()
        self.stack.append(identity)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            finished = time.perf_counter()
            used = time.thread_time() - cpu
            assert self.stack.pop() == identity
            self.events.append(dict(id=identity, parent=parent, name=name,
                begin=started, end=finished, wall_ms=(finished-started)*1000,
                thread_cpu_ms=used*1000, failed=failed))

    def wrap(self, obj, attribute, name):
        if not self._entered:
            raise RuntimeError("Enter the diagnostic context before wrapping")
        original = getattr(obj, attribute)
        owned = attribute in vars(obj)
        previous = vars(obj).get(attribute)

        @wraps(original)
        def observed(*args, **kwargs):
            with self.scope(name):
                return original(*args, **kwargs)

        setattr(obj, attribute, observed)
        self._restores.append((obj, attribute, owned, previous, observed))

    def __enter__(self):
        if self._entered:
            raise RuntimeError("No nested ownership of a probe")
        self._entered = True
        self._thread = threading.get_ident()
        gc.callbacks.append(self._gc)
        return self

    def __exit__(self, *_):
        conflicts = []
        try:
            for obj, attribute, owned, previous, observed in reversed(self._restores):
                if getattr(obj, attribute) is not observed:
                    conflicts.append(attribute)
                    continue
                if owned:
                    setattr(obj, attribute, previous)
                else:
                    delattr(obj, attribute)
        finally:
            self._restores.clear()
            gc.callbacks.remove(self._gc)
            self._entered = False
        if conflicts:
            raise RuntimeError('Wrapped method ownership changed: ' + ', '.join(conflicts))

    def snapshot(self):
        if self._entered or self.stack:
            raise RuntimeError("Export only after the diagnostic has stopped")
        return dict(schema='python-inference-stage-probe-v1',
            complete=not self.overflow, events=self.events.copy(),
            gc_events=self.gc_events.copy(), limit=self.limit,
            timers='CPU wall and main-thread CPU; not CUDA kernel durations',
            train_eligible=False, policy_inputs_unchanged=True,
            caution='Probe overhead must be compared with an uninstrumented run')
