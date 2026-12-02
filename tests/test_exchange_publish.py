"""First-upload and partial-success regression checks; no network or large data."""
import hashlib
import json

import pytest

from valorant_lab import exchange
from valorant_lab.dataset import sha256


@pytest.fixture
def publish_environment(tmp_path, monkeypatch):
    run_root = tmp_path / 'new-run'
    cache_root = tmp_path / 'cache'
    monkeypatch.setenv('VALAB_RUN_ROOT', str(run_root))
    monkeypatch.setenv('VALAB_CACHE_ROOT', str(cache_root))
    calls = []

    def pack(directory, kind, archive):
        calls.append(('pack', kind))
        archive.write_bytes(b'small test bundle')
        archive.with_suffix('.zip.sha256').write_text(sha256(archive))
        return archive

    def git_sha(*args, **kwargs):
        assert args[0] == ['git', 'rev-parse', 'HEAD']
        return 'a' * 40 + '\n'

    def gh(*args):
        assert args[:2] == ('release', 'create')
        assert (run_root / 'exchange/published').is_dir()
        calls.append(('publish', args[2]))
        return ''

    monkeypatch.setattr(exchange, 'pack', pack)
    monkeypatch.setattr(exchange.subprocess, 'check_output', git_sha)
    monkeypatch.setattr(exchange, 'gh', gh)
    return run_root, cache_root, calls


@pytest.mark.parametrize('kind', ['source-clips', 'demos', 'tasks'])
def test_first_publish_creates_receipt_and_cleans_own_archive(publish_environment, tmp_path, kind):
    run_root, cache_root, calls = publish_environment
    assert not run_root.exists()
    tag = exchange.push(tmp_path / 'recordings', kind, 'owner/project')
    receipt_path = run_root / 'exchange/published' / f'{tag}.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    assert receipt == {'tag': tag, 'repo': 'owner/project',
                       'sha256': hashlib.sha256(b'small test bundle').hexdigest(),
                       'bytes': len(b'small test bundle')}
    assert calls == [('pack', kind), ('publish', tag)]
    assert not receipt_path.with_suffix('.json.tmp').exists()
    assert list((cache_root / 'exchange').iterdir()) == []


def test_bad_receipt_path_fails_before_pack_or_remote_publish(publish_environment, tmp_path):
    run_root, _, calls = publish_environment
    run_root.mkdir()
    (run_root / 'exchange').write_text('not a directory')
    with pytest.raises(OSError):
        exchange.push(tmp_path / 'recordings', 'source-clips')
    assert calls == []


def test_receipt_failure_explains_remote_success_and_preserves_evidence(
    publish_environment, tmp_path, monkeypatch
):
    run_root, cache_root, calls = publish_environment

    def fail_receipt(*args):
        raise OSError('disk write failed')

    monkeypatch.setattr(exchange, 'write_json', fail_receipt)
    with pytest.raises(RuntimeError, match='数据已上传到 GitHub') as error:
        exchange.push(tmp_path / 'recordings', 'source-clips')
    published = [call for call in calls if call[0] == 'publish']
    assert len(published) == 1
    assert published[0][1] in str(error.value)
    assert '请勿重复上传' in str(error.value)
    assert isinstance(error.value.__cause__, OSError)
    assert not list((run_root / 'exchange/published').glob('*.json'))
    assert len(list((cache_root / 'exchange').glob('*/*.valab.zip'))) == 1


def test_remote_failure_never_writes_success_receipt(publish_environment, tmp_path, monkeypatch):
    run_root, cache_root, _ = publish_environment

    def fail_upload(*args):
        raise RuntimeError('remote upload failed')

    monkeypatch.setattr(exchange, 'gh', fail_upload)
    with pytest.raises(RuntimeError, match='remote upload failed'):
        exchange.push(tmp_path / 'recordings', 'source-clips')
    assert not list((run_root / 'exchange/published').glob('*.json'))
    assert len(list((cache_root / 'exchange').glob('*/*.valab.zip'))) == 1
