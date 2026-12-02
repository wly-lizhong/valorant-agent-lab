"""Network-free checks for bootstrap download preflight and bounded streaming."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('resource_download',Path(__file__).parents[1]/'scripts/download.py')
download=importlib.util.module_from_spec(spec);spec.loader.exec_module(download)


class Response:
    status=200
    def __init__(self,content,known=True):
        self.content=content;self.headers={'Content-Length':str(len(content))} if known else {}
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read1(self,n):
        result=self.content[:n];self.content=self.content[n:];return result


def test_known_size_rejects_before_partial_file_is_opened(tmp_path,monkeypatch):
    monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**kw:Response(b'abc'))
    def refuse(*args,**kwargs):raise ValueError('budget')
    monkeypatch.setattr(download,'preflight',refuse)
    with pytest.raises(ValueError,match='budget'):download.fetch('https://test.invalid/model',tmp_path/'model',hashlib.sha256(b'abc').hexdigest())
    assert not (tmp_path/'model.part').exists()


def test_unknown_size_is_checked_during_stream_and_atomic_on_success(tmp_path,monkeypatch):
    monkeypatch.setattr(download.urllib.request,'urlopen',lambda *a,**kw:Response(b'abc',False))
    checks=[];monkeypatch.setattr(download,'preflight',lambda p,n,**kw:checks.append(n))
    monkeypatch.setenv('VALAB_CACHE_ROOT',str(tmp_path/'cache'))
    target=download.fetch('https://test.invalid/model',tmp_path/'model',hashlib.sha256(b'abc').hexdigest())
    assert checks==[3] and target.read_bytes()==b'abc' and not (tmp_path/'model.part').exists()
