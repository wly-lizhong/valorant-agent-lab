"""Reuse the existing actual-engine identity gate; no build or game launch."""
from pathlib import Path


def capture_runtime(root):
    from ..correction_finetune import _engine_runtime_identity
    return _engine_runtime_identity(Path(root))


def verify_runtime(root, expected=None):
    actual=capture_runtime(root)
    if expected is not None and actual != expected:
        raise ValueError("Frozen actual engine executable/build/resource identity changed")
    return actual
