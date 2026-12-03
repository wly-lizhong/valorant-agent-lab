import pytest

from test_plan_capture import formal_clip
from test_source_capture import clip as technical_clip
from valorant_lab import source_capture


def test_replay_loader_accepts_formal_without_relabelling(tmp_path):
    folder = formal_clip(tmp_path)
    before = (folder/'capture.json').read_bytes()
    meta, rows = source_capture.load_replay_clip(folder, require_accepted=True)
    assert meta['protocol'] == 'source-plan-v2' and meta['split'] == 'train'
    assert len(rows) == 6 and (folder/'capture.json').read_bytes() == before


def test_replay_loader_preserves_technical_identity(tmp_path):
    folder = technical_clip(tmp_path)
    before = (folder/'capture.json').read_bytes()
    meta, rows = source_capture.load_replay_clip(folder)
    assert meta['purpose'] == 'technical_qa' and rows
    assert (folder/'capture.json').read_bytes() == before


def test_replay_loader_still_rejects_unaccepted_formal(tmp_path):
    folder = formal_clip(tmp_path, complete=False)
    with pytest.raises(ValueError):
        source_capture.load_replay_clip(folder, require_accepted=True)
