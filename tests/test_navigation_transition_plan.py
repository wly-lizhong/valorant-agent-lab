import hashlib,json
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.transition_plan import load_plan


def fixture(tmp_path):
    data=SimpleNamespace(episodes=[{'split':'train','frames':40} for _ in range(4)])
    masses={i:(np.ones(40),np.ones(40)*2) for i in range(4)}
    spec=dict(schema='navigation-retention-sequence-plan-v1',batches=[[[0,0,40],[1,0,20],[2,0,10],[3,0,5]]])
    p=tmp_path/'plan.json';p.write_text(json.dumps(spec))
    return data,masses,spec,p


def test_fixed_mass_preserves_frame_contribution_in_unequal_intervals(tmp_path):
    data,masses,spec,p=fixture(tmp_path)
    plan,normalizers,receipt=load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{3},masses,1)
    assert plan==spec['batches'] and normalizers==[[70,140],[5,10]]
    assert receipt['window_counts']==[3,1]


@pytest.mark.parametrize('error',['hash','nontrain','wrong_group','prefix_only','bounds','budget'])
def test_plan_rejects_unapproved_or_misaligned_supervision(tmp_path,error):
    data,masses,spec,p=fixture(tmp_path);budget=1
    if error=='nontrain':data.episodes[0]['split']='dev'
    if error=='wrong_group':spec['batches'][0][0][0]=3
    if error=='prefix_only':masses[3]=(np.zeros(40),np.zeros(40))
    if error=='bounds':spec['batches'][0][0][2]=41
    if error=='budget':budget=2
    p.write_text(json.dumps(spec));sha=hashlib.sha256(p.read_bytes()).hexdigest()
    if error=='hash':sha='0'*64
    with pytest.raises(ValueError):load_plan(p,sha,data,{3},masses,budget)


def coverage_fixture(tmp_path):
    data=SimpleNamespace(episodes=[{'id':str(i),'split':'train','frames':40} for i in range(5)])
    masses={i:(np.ones(40),np.ones(40)*2) for i in range(5)}
    spec=dict(schema='navigation-retention-sequence-plan-v2',coverage_episodes=['0','1','2'],
        batches=[[[0,0,40],[1,0,40],[3,0,10],[4,0,5]],[[2,0,40],[3,0,10],[4,0,5]]])
    path=tmp_path/'coverage.json'
    return data,masses,spec,path


def test_complete_coverage_keeps_fixed_frame_mass_with_variable_batch(tmp_path):
    data,masses,spec,p=coverage_fixture(tmp_path);p.write_text(json.dumps(spec))
    plan,norm,receipt=load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{4},masses,2)
    assert norm==[[70,140],[5,10]] and receipt['coverage_windows']==3
    assert receipt['batch_sizes']==[3,4] and receipt['window_counts']==[5,2]


@pytest.mark.parametrize('error',['missing','duplicated','inexact','new','no_identity','oversize'])
def test_coverage_rejects_silent_holes_and_replacement(tmp_path,error):
    data,masses,spec,p=coverage_fixture(tmp_path)
    if error=='missing':spec['batches'][0].pop(0)
    if error=='duplicated':spec['batches'][1].insert(0,[0,0,40])
    if error=='inexact':spec['batches'][0][0][2]=39
    if error=='new':spec['coverage_episodes'].append('4')
    if error=='no_identity':spec.pop('coverage_episodes')
    if error=='oversize':spec['batches'][0][0:0]=[[3,0,10]]*10
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError):load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{4},masses,2)


def test_two_correction_families_keep_per_frame_not_per_clip_mass(tmp_path):
    data,masses,spec,p=coverage_fixture(tmp_path)
    spec.update(schema='navigation-retention-sequence-plan-v3',new_windows_per_batch=2)
    # Rows 3/4 have unequal lengths. The five-frame clip does not get the same
    # independent weight as the ten-frame clip merely because each is a row.
    p.write_text(json.dumps(spec))
    _,norm,receipt=load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{3,4},masses,2)
    assert norm==[[60,120],[15,30]]
    assert receipt['new_windows_per_batch']==2 and receipt['coverage_windows']==3


@pytest.mark.parametrize('count',[None,0,4,True])
def test_v3_requires_explicit_finite_correction_count(tmp_path,count):
    data,masses,spec,p=coverage_fixture(tmp_path)
    spec.update(schema='navigation-retention-sequence-plan-v3',new_windows_per_batch=count)
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError):load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{3,4},masses,2)


def test_v4_declares_four_unequal_corrections_without_changing_old_formats(tmp_path):
    data,masses,spec,p=coverage_fixture(tmp_path)
    for i in (5,6):
        data.episodes.append({'id':str(i),'split':'train','frames':40})
        masses[i]=(np.ones(40),np.ones(40)*2)
    spec.update(schema='navigation-retention-sequence-plan-v4',new_windows_per_batch=4)
    for batch in spec['batches']:batch.extend([[5,0,13],[6,0,17]])
    p.write_text(json.dumps(spec))
    _,norm,receipt=load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{3,4,5,6},masses,2)
    assert norm==[[60,120],[45,90]] and receipt['new_windows_per_batch']==4
    assert receipt['coverage_windows']==3
    for change in ('old_schema','five','dev','duplicated_old'):
        bad=json.loads(json.dumps(spec))
        if change=='old_schema':bad['schema']='navigation-retention-sequence-plan-v3'
        elif change=='five':bad['new_windows_per_batch']=5
        elif change=='dev':data.episodes[6]['split']='dev'
        else:bad['batches'][1].insert(0,[0,0,40])
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):load_plan(p,hashlib.sha256(p.read_bytes()).hexdigest(),data,{3,4,5,6},masses,2)
        data.episodes[6]['split']='train'
