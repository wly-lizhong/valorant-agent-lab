import pytest
from valorant_lab.navigation.direct_correction import select_premature_cuts,verify_context_region,validate_region_capture


def test_success_is_not_a_reason_to_label_a_long_real_stall_as_acceptable():
    cuts=[('early-divergence',4),('premature-stop',20)]
    result=dict(strict_success=True,longest_no_displacement_seconds=7.65)
    assert select_premature_cuts(cuts,result)==[]
    assert select_premature_cuts(cuts,result,include_long_stall=True)==[('premature-stop',20)]
    result['longest_no_displacement_seconds']=3.
    assert select_premature_cuts(cuts,result,include_long_stall=True)==[]


def test_region_identity_cannot_be_silently_changed_during_replay():
    verify_context_region({},None)
    verify_context_region({'localization_region_sha256':'a'*64},'a'*64)
    with pytest.raises(ValueError):verify_context_region({'localization_region_sha256':'a'*64},None)
    with pytest.raises(ValueError):verify_context_region({'localization_region_sha256':'a'*64},'b'*64)
    with pytest.raises(ValueError):verify_context_region({'localization_region_sha256':'x'},'x')


def test_failure_selection_does_not_create_a_nonexistent_corrective_cut():
    result=dict(strict_success=False,longest_no_displacement_seconds=8.)
    assert select_premature_cuts([('early-divergence',4)],result,include_long_stall=True)==[]


def test_region_collection_requires_explicit_train_policy_context():
    args=dict(has_region=True,has_model=True,collect=True,record_context=True,split='train')
    validate_region_capture(**args)
    for change in ({'split':'dev'},{'split':'validation'},{'has_model':False},{'record_context':False},{'collect':False}):
        with pytest.raises(ValueError):validate_region_capture(**{**args,**change})
    validate_region_capture(has_region=True,has_model=True,collect=False,record_context=False,split='dev')
    validate_region_capture(has_region=False,has_model=False,collect=True,record_context=False,split='train')
