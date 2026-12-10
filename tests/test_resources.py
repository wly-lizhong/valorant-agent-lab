import json
import os
import subprocess
import sys
from pathlib import Path
import pytest


@pytest.mark.skipif(os.name != 'nt',reason='Windows MAX_PATH regression')
def test_tree_bytes_counts_deep_compiler_cache(tmp_path):
    base=Path('\\\\?\\'+str(tmp_path.resolve()))
    deep=base/('a'*90)/('b'*90)/('c'*60)
    deep.mkdir(parents=True);(deep/'analyzer.dll').write_bytes(b'1234567')
    assert r.tree_bytes(tmp_path)==7
from valorant_lab import resources as r


def test_storage_import_needs_only_stdlib_and_keeps_public_env_alias():
    source=Path(__file__).parents[1]/'src'
    code=f"import sys;sys.path.insert(0,{str(source)!r});import valorant_lab.resources as r;assert 'gymnasium' not in sys.modules;r.root('cache')"
    subprocess.run([sys.executable,'-S','-c',code],check=True)
    from valorant_lab import ValorantNavigationEnv
    from valorant_lab.env import ValorantNavigationEnv as direct
    assert ValorantNavigationEnv is direct


@pytest.fixture
def roots(tmp_path,monkeypatch):
    for kind in ('DATA','RUN','CACHE','TMP'): monkeypatch.setenv('VALAB_'+kind+'_ROOT',str(tmp_path/kind))
    monkeypatch.setenv('VALAB_LOCAL_CACHE_BUDGET_BYTES','4096')
    monkeypatch.setenv('VALAB_EXECUTION','local')
    return tmp_path


def test_budget_counts_old_cache_never_deletes_originals(roots):
    cache=r.root('cache'); cache.mkdir(); (cache/'prior').write_bytes(b'a'*2048)
    with pytest.raises(ValueError,match='budget'): r.preflight(cache,2049)
    assert (cache/'prior').stat().st_size==2048
    r.preflight(cache,2048)


def test_disk_peak_rejects_before_writing(roots,monkeypatch):
    from collections import namedtuple
    monkeypatch.setattr(r.shutil,'disk_usage',lambda p:namedtuple('Disk','total used free')(2*r.GIB,r.GIB,r.GIB))
    with pytest.raises(ValueError,match='headroom'): r.preflight(roots/'new',1)
    assert not (roots/'new').exists()


def test_environment_is_child_scoped_and_workspace_cleanup(roots):
    before=dict(os.environ); env=r.process_environment()
    assert os.environ==before
    assert env['TMPDIR']==str(r.root('tmp'))
    with r.temporary_workspace('test',100) as work: (work/'small').write_text('ok')
    assert not work.exists()
    with pytest.raises(RuntimeError):
        with r.temporary_workspace('test',100) as failed:
            (failed/'error.txt').write_text('first error'); raise RuntimeError('stop')
    assert (failed/'error.txt').exists()


def test_small_collection_checks_identity_and_refuses_models(roots):
    source=roots/'source'; source.mkdir(); (source/'status.json').write_text('{}')
    (source/'model.pt').write_bytes(b'model')
    with pytest.raises(ValueError): r.collect_small_artifacts(source,roots/'bad',['model.pt'])
    with pytest.raises(ValueError): r.collect_small_artifacts(source,roots/'escape',['../DATA'])
    result=r.collect_small_artifacts(source,roots/'return',['status.json'])
    assert len(result)==1 and len(result[0]['sha256'])==64
    assert (source/'model.pt').read_bytes()==b'model'
    assert json.loads((roots/'return/manifest.json').read_text())==result


@pytest.mark.parametrize('timeout',[False,True])
def test_runner_saves_exit_and_cleans_only_successful_workspace(roots,monkeypatch,timeout):
    monkeypatch.setenv('VALAB_LOCAL_CACHE_BUDGET_BYTES',str(2*r.GIB))
    script=Path(__file__).parents[1]/'scripts/resource_run.py'
    body='import time;time.sleep(5)' if timeout else "import tempfile;print(tempfile.gettempdir())"
    child=subprocess.run([sys.executable,str(script),'--light','--expected-peak-mib','1','--timeout','1','--',
                          sys.executable,'-c',body],capture_output=True,text=True,timeout=15)
    assert child.returncode==(124 if timeout else 0)
    receipts=list(r.root('run').glob('resource-jobs/*/status.json'));assert len(receipts)==1
    record=json.loads(receipts[0].read_text());assert record['exit_code']==child.returncode
    assert record['temporary_cleaned'] is (not timeout)
    assert Path(record['temporary']).is_relative_to(r.root('tmp'))
