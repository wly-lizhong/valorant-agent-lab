from types import SimpleNamespace
import pytest
from valorant_lab.navigation.data import file_sha,verify_weight_reference


def snapshot(tmp,name,rows,parent=None):
    path=tmp/name;path.write_text(name)
    manifest={'schema':'navigation-direct-trajectories-v1'}
    if parent:manifest['parent_manifest_sha256']=file_sha(parent.path)
    episodes=[dict(id=x,sha256='actual-'+x,split='train',group_id=x,
        raw_sha256='raw-'+x,source_context_sha256='context-'+x) for x in rows]
    manifest['episodes']=episodes
    return SimpleNamespace(path=path,manifest=manifest,episodes=episodes)


def test_reference_requires_both_immutable_explicit_links(tmp_path):
    a=snapshot(tmp_path,'a',['a']);b=snapshot(tmp_path,'b',['a','b'],a);c=snapshot(tmp_path,'c',['a','b','c'],b)
    assert verify_weight_reference(c,a,b)=='verified-two-link-ancestry'
    assert verify_weight_reference(b,a)=='direct-parent'
    assert verify_weight_reference(a,a)=='same-manifest'
    with pytest.raises(ValueError,match='ancestry'):verify_weight_reference(c,a)
    b.episodes[0]['sha256']='tampered'
    with pytest.raises(ValueError,match='replaced'):verify_weight_reference(c,a,b)


def test_unrelated_snapshot_cannot_bypass_reference_hash(tmp_path):
    a=snapshot(tmp_path,'a',['a']);b=snapshot(tmp_path,'b',['a','b'],a);c=snapshot(tmp_path,'c',['a','b','c'],b)
    unrelated=snapshot(tmp_path,'other',['a','b'],a)
    with pytest.raises(ValueError,match='identity'):verify_weight_reference(c,a,unrelated)
