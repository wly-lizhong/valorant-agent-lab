"""Explicit one-window causal delay for lockstep diagnostics, not real time.

Queued predictions are never execution acknowledgements. The caller must
acknowledge the engine's actual action after stepping, including initial NOOP.
"""
import numpy as np
from .contract import ACTION_SIZES, NOOP


class WindowDelay:
    def __init__(self, windows=0):
        if type(windows) is not int or windows not in (0, 1):
            raise ValueError('Only explicit zero/one-window diagnostics are supported')
        self.windows = windows
        self.pending = {}
        self.next_frame = {}

    def reset(self, slot):
        self.pending[slot] = (np.asarray(NOOP, dtype=np.int64), None)
        self.next_frame[slot] = 0

    def submit(self, slot, frame, prediction):
        value = np.asarray(prediction)
        if (slot not in self.pending or type(frame) is not int
                or frame != self.next_frame[slot] or value.shape != (8,)
                or value.dtype.kind not in 'iu' or np.any(value < 0)
                or np.any(value >= ACTION_SIZES)):
            raise ValueError('Ordered per-episode frames and protocol predictions required')
        current = (value.copy(), frame)
        result = self.pending[slot] if self.windows else current
        self.pending[slot] = current
        self.next_frame[slot] += 1
        return result[0].copy(), result[1]
