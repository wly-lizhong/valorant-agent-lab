"""Bounded, chronological frozen-feature reuse; no real model fixtures."""
import copy
import hashlib
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from torch import nn
from valorant_lab.sequence.keras_compat import SourcePolicy
from valorant_lab.sequence.plan_model import PlanPolicy
from valorant_lab.sequence.plan_feature_cache import FrozenPlanFeatures
from valorant_lab.sequence.plan_training import PlanTrainConfig, sequence_chunk
from test_plan_learning_torch import label


class Memory(nn.Module):
    def __init__(self):
        super().__init__(); self.layer = nn.Linear(4, 256)
    def forward(self, x, state=None):
        h = self.layer(x.mean((-2, -1))).reshape(-1, 256, 1, 1)
        if state is not None: h = h + .25*state[0]
        return h, h*2


class TinySource(SourcePolicy):
    def __init__(self):
        nn.Module.__init__(self)
        self.vision = nn.Conv2d(3, 4, 1); self.memory = Memory()
        self.heads = nn.ModuleList(nn.Linear(256, n) for n in (13, 23, 15, 1))
        self.activations = ['sigmoid', 'softmax', 'softmax', 'linear']


class Data:
    def __init__(self, directory):
        self.loads = 0
        self.pixels = np.stack([np.full((8, 8, 3), i+1, np.uint8) for i in range(3)])
        files = {}
        for i in range(3):
            name = f'frame-{i:06d}.rgb.gz'; payload = bytes([i])
            (directory/name).write_bytes(payload); files[name] = hashlib.sha256(payload).hexdigest()
        clip = dict(directory=directory, meta={'files':files},
                    rows=[{'role':'replay_context'}, {'role':'human_correction'}, {'role':'human_correction'}],
                    labels=[None, label(1), label(2)])
        self.clips = {'train':[clip], 'validation':[copy.deepcopy(clip)]}
    def chunk(self, split, index, start, length):
        self.loads += 1; clip = self.clips[split][index]
        return dict(frames=self.pixels[start:start+length], labels=clip['labels'][start:start+length],
                    roles=[r['role'] for r in clip['rows'][start:start+length]], reset=start==0)


def test_reuse_preserves_context_gradient_and_history(tmp_path):
    torch.manual_seed(8); model = PlanPolicy(TinySource()).train(); data = Data(tmp_path)
    cache = FrozenPlanFeatures(model, data, device='cpu', max_bytes=1<<20)
    raw = data.chunk('train', 0, 0, 3)
    a, sa, na = sequence_chunk(model, raw); a.backward()
    gradients = {k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    cached = cache.chunk('train', 0, 0, 3)
    b, sb, nb = sequence_chunk(model, cached); b.backward()
    assert torch.equal(a, b) and na == nb == 2
    assert all(torch.equal(x, y) for x,y in zip(sa,sb))
    assert all(torch.equal(gradients[k], p.grad) for k,p in model.named_parameters() if k in gradients)
    assert all(p.grad is None for p in model.source.vision.parameters())
    assert not cached['features'].requires_grad and 'frames' not in cached
    before = data.loads; again = cache.chunk('train', 0, 0, 3)
    assert data.loads == before and cache.stats()['hits'] == 1
    assert again['labels'][0] is None and again['reset']
    context = cache.chunk('train', 0, 0, 1)
    loss, state, count = sequence_chunk(model, context)
    assert loss is None and count == 0 and all(x.grad_fn is None for x in state)
    rest = cache.chunk('train', 0, 1, 2)
    _, state, count = sequence_chunk(model, rest, state)
    assert not rest['reset'] and count == 2
    assert all(torch.equal(x, y) for x,y in zip(sa,state))


def test_cache_rechecks_files_and_model_and_bounds_memory(tmp_path):
    model = PlanPolicy(TinySource()).train(); data = Data(tmp_path)
    cache = FrozenPlanFeatures(model, data, device='cpu', max_bytes=1024)
    cache.chunk('train', 0, 0, 1); cache.chunk('train', 0, 1, 1)
    assert cache.stats()['bytes'] <= 1024 and cache.stats()['evictions'] == 1
    before = data.loads; cache.chunk('validation', 0, 1, 1)
    assert data.loads == before+1  # Splits never share a cache key.
    (tmp_path/'frame-000001.rgb.gz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='observation changed'): cache.chunk('validation', 0, 1, 1)
    with torch.no_grad(): model.source.vision.weight.add_(1)
    with pytest.raises(ValueError, match='vision changed'): cache.chunk('train', 0, 0, 1)


def test_cache_rejects_unfrozen_visual_and_retains_legacy_default(tmp_path):
    model = PlanPolicy(TinySource()).train(); data = Data(tmp_path)
    model.source.vision.train()
    with pytest.raises(ValueError, match='frozen eval'): FrozenPlanFeatures(model, data, device='cpu', max_bytes=1024)
    model.source.vision.eval(); model.source.vision.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='frozen eval'): FrozenPlanFeatures(model, data, device='cpu', max_bytes=1024)
    assert PlanTrainConfig().feature_cache_mib == 0
    PlanTrainConfig(feature_cache_mib=512).validate()
    for value in (-1, 4097, True, 1.5):
        with pytest.raises(ValueError): PlanTrainConfig(feature_cache_mib=value).validate()


def test_bounded_training_and_validation_use_cache(tmp_path, monkeypatch):
    import valorant_lab.sequence.plan_training as pt
    import valorant_lab.sequence.plan_model as pm
    raw = tmp_path/'raw'; raw.mkdir(); data = Data(raw)
    for split in data.clips:
        data.clips[split][0]['meta']['clip_id'] = split+'-synthetic'
    data.identity = {'sha256':'synthetic-only'}
    monkeypatch.setattr(pt, 'PlanDataset', lambda *a,**k: data)
    monkeypatch.setattr(pm, 'load_plan', lambda *a,**k: (PlanPolicy(TinySource()), {'artifacts':{}}))
    reference = tmp_path/'reference'; reference.mkdir(); (reference/'receipt.json').write_text('{}')
    cfg = PlanTrainConfig(feature_cache_mib=1, max_updates=2, max_epochs=1,
                          chunk_length=1, max_seconds=30, checkpoint_interval=2, validation_interval=1)
    result = pt.train('fake-manifest', reference, tmp_path/'candidate', cfg, device='cpu')
    assert result['updates'] == 2 and result['expert_windows'] == 2
    assert result['feature_cache']['hits'] == 3 and result['feature_cache']['misses'] == 6
    assert all(v['complete'] for v in result['validation'])
    assert result['feature_cache']['recurrent_states_cached'] == 0
