"""Per-run bounded cache of immutable visual features, never recurrent state.

Encode one actual image at a time: batching the old visual network can change
roundoff and threshold decisions. Recheck raw identities even on a cache hit.
Labels, h/c and expert masks always come from the normal chronological caller.
"""
from collections import OrderedDict
import numpy as np
import torch
from ..dataset import sha256


class FrozenPlanFeatures:
    def __init__(self, model, data, *, device, max_bytes):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('Feature cache needs a positive bounded byte budget')
        self.model, self.data, self.device = model, data, device
        self.max_bytes = max_bytes; self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0
        self.signature = self._signature()

    def _signature(self):
        vision = self.model.source.vision
        if vision.training or any(p.requires_grad for p in vision.parameters()):
            raise ValueError('Feature reuse requires frozen eval vision')
        if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('Feature cache currently requires explicit FP32 without autocast')
        return tuple((name, id(value), value.data_ptr(), value._version, value.dtype, value.device)
                     for name, value in list(vision.named_parameters())+list(vision.named_buffers()))

    def stats(self):
        return dict(schema='serial-frozen-features-v1', bytes=self.bytes,
                    max_bytes=self.max_bytes, hits=self.hits, misses=self.misses,
                    evictions=self.evictions, visual_batch=1, recurrent_states_cached=0)

    def chunk(self, split, index, start, length):
        if self._signature() != self.signature:
            raise ValueError('Frozen vision changed; discard this run cache')
        clip = self.data.clips[split][index]
        end = min(start+length, len(clip['rows']))
        if start < 0 or end <= start:
            raise ValueError('Empty temporal chunk')
        key = split, index, start, end
        if key in self.entries:
            for i in range(start, end):
                name = f'frame-{i:06d}.rgb.gz'
                if sha256(clip['directory']/name) != clip['meta']['files'][name]:
                    raise ValueError('Frozen local observation changed while learning')
            features = self.entries.pop(key); self.entries[key] = features; self.hits += 1
        else:
            item = self.data.chunk(split, index, start, length)
            frames = torch.from_numpy(np.ascontiguousarray(item['frames'])).permute(0, 3, 1, 2).to(self.device)
            with torch.no_grad():
                features = torch.cat([self.model.source.encode(frames[i:i+1]) for i in range(len(frames))])
            if features.dtype != torch.float32:
                raise ValueError('Feature cache supports FP32 features only')
            self.misses += 1
            size = features.numel()*features.element_size()
            if size <= self.max_bytes:
                while self.bytes+size > self.max_bytes:
                    _, old = self.entries.popitem(last=False)
                    self.bytes -= old.numel()*old.element_size(); self.evictions += 1
                self.entries[key] = features; self.bytes += size
        return dict(features=features, labels=list(clip['labels'][start:end]),
                    roles=[r['role'] for r in clip['rows'][start:end]], reset=start==0)
