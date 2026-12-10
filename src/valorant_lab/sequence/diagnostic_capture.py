"""Bounded lossless action-before RGB evidence, never an expert dataset.

Privileged views are recorded for post-run scoring only. No actor uses this
object. Lockstep simulation intervals are not claimed to be realtime receipts.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import numpy as np
from PIL import Image


class FullObservationTrace:
    def __init__(self, directory, *, max_frames, byte_limit=256 * 1024 * 1024):
        if type(max_frames) is not int or not 1 <= max_frames <= 1200:
            raise ValueError('Bounded diagnostic episode required')
        if type(byte_limit) is not int or not 1 <= byte_limit <= 256 * 1024 * 1024:
            raise ValueError('Bounded diagnostic image archive required')
        self.path = Path(directory) / 'action-observations.zip'
        self.max_frames, self.byte_limit = max_frames, byte_limit
        self.frames = self.bytes = 0
        self.archive = None

    def __enter__(self):
        self.archive = zipfile.ZipFile(self.path, 'x', compression=zipfile.ZIP_STORED)
        return self

    def __exit__(self, *args):
        if self.archive is not None:
            self.archive.close()

    def record(self, index, rgb, info, view, *, client_consumed_wall):
        if self.archive is None or index != self.frames or index >= self.max_frames:
            raise ValueError('Sequential action-before observations required')
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Exact uint8 policy RGB required')
        if not 16 <= min(rgb.shape[:2]) <= max(rgb.shape[:2]) <= 1024:
            raise ValueError('Bounded RGB shape required')
        if info['frame_id'] != index or len(info['action_applied']) != 8:
            raise ValueError('Observation and actual previous action are misaligned')
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format='PNG')
        data = buffer.getvalue()
        if self.bytes + len(data) > self.byte_limit:
            raise ValueError('Diagnostic archive budget exhausted')
        name = f'{index:06d}.png'
        self.archive.writestr(name, data)
        self.frames += 1
        self.bytes += len(data)
        return dict(schema='diagnostic-lockstep-full-rgb-v1', train_eligible=False,
                    expert=False, observation_id=index, rgb_entry=name,
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    rgb_shape=list(rgb.shape), info=json.loads(json.dumps(info)),
                    view=json.loads(json.dumps(view)), actual_previous_action=list(info['action_applied']),
                    client_consumed_wall=float(client_consumed_wall),
                    time_semantics='client consumption timestamp; simulation interval recorded separately; not realtime capture time')
