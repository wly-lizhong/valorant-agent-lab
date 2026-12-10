import numpy as np
import pytest
from valorant_lab.navigation.conditioning_audit import constant_shift_intervals


def test_impossible_fixed_shift_has_two_real_witnesses():
    values=np.array([[0.,2.],[3.,1.]])
    result=constant_shift_intervals(values,np.array([0,1]),['first','second'])
    pair=result['pairs'][0]
    assert pair['conflict'] and pair['lower']>2 and pair['upper']<-2
    assert pair['lower_source']=='first' and pair['upper_source']=='second'
    assert result['conflicting_pairs']==1
    assert np.array_equal(values,np.array([[0.,2.],[3.,1.]]))


def test_possible_pair_is_only_necessary_and_invalid_data_rejected():
    result=constant_shift_intervals([[3.,1.],[0.,2.]],np.array([0,1]),['first','second'])
    assert result['all_pairwise_necessary_conditions_hold']
    assert result['pairs'][0]['lower']<0<result['pairs'][0]['upper']
    with pytest.raises(ValueError):constant_shift_intervals([[float('nan'),1]],np.array([0]),['x'])
    with pytest.raises(ValueError):constant_shift_intervals([[0.,1.]],np.array([2]),['x'])
