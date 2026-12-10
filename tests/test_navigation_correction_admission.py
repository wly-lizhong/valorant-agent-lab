import json
from types import SimpleNamespace
import pytest
from valorant_lab.navigation.correction_admission import correction_identity, verify_correction_admission
from valorant_lab.navigation.data import file_sha


def fixture(tmp_path):
    old = dict(id='old', sha256='a'*64, group_id='old-group', frames=12,
               expert_frames=12, split='train', source='verified_rule_A',
               approved=True, quality={'strict_success':True,'false_arrival':False}, file='old.npz')
    new = {**old, 'id':'actual-new', 'sha256':'b'*64, 'group_id':'new-group',
           'expert_frames':2, 'file':'new.npz', 'raw_sha256':'c'*64,
           'source_context_sha256':'d'*64, 'source_model_sha256':'e'*64}
    base = tmp_path/'base.json'; base.write_text(json.dumps({'episodes':[old]}))
    final = tmp_path/'final.json'
    manifest = {'episodes':[old,new], 'parent_manifest_sha256':file_sha(base)}
    final.write_text(json.dumps(manifest))
    spec = dict(schema='navigation-correction-admission-v1', ancestry=[
        {'path':str(base),'sha256':file_sha(base)}, {'path':str(final),'sha256':file_sha(final)}],
        corrections=[correction_identity(new)], total_episodes=2, retained_episodes=1,
        correction_expert_frames=2)
    return SimpleNamespace(path=final,manifest=manifest,episodes=manifest['episodes']),spec


def verify(tmp_path,data,spec):
    p=tmp_path/'spec.json';p.write_text(json.dumps(spec))
    return verify_correction_admission(data,p,file_sha(p))


def test_accepts_exact_suffix_and_retains_original_identity(tmp_path):
    data,spec=fixture(tmp_path);ids,receipt=verify(tmp_path,data,spec)
    assert ids=={1} and receipt['correction_expert_frames']==2
    assert receipt['retained_episodes']==1


@pytest.mark.parametrize('change',['partition','old-label','unlisted','ancestry','budget'])
def test_rejects_changed_source_and_unlisted_supervision(tmp_path,change):
    data,spec=fixture(tmp_path)
    if change=='partition':data.episodes[-1]['split']='dev'
    if change=='old-label':data.episodes[0]['expert_frames']=11
    if change=='unlisted':spec['corrections'][0]['id']='different'
    if change=='ancestry':data.manifest['parent_manifest_sha256']='0'*64
    if change=='budget':spec['correction_expert_frames']=3
    data.path.write_text(json.dumps(data.manifest))
    spec['ancestry'][-1]['sha256']=file_sha(data.path)
    with pytest.raises(ValueError):verify(tmp_path,data,spec)


def test_admission_cannot_be_changed_after_freezing(tmp_path):
    data,spec=fixture(tmp_path);p=tmp_path/'spec.json';p.write_text(json.dumps(spec));frozen=file_sha(p)
    spec['correction_expert_frames']=3;p.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='identity'):verify_correction_admission(data,p,frozen)
