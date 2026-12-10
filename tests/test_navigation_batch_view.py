from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.batch_view import ValidatedBatchView,FIELDS


class Dataset:
    episodes=[{'id':'x'},{'id':'y'}];path=None;manifest={};direct=True;goal_size=16
    def __init__(self):self.calls=[];self.invalid=False;self.raw={k:np.zeros((18000,),np.float32) for k in FIELDS}
    def episode(self,i):
        self.calls.append(i)
        if self.invalid:raise ValueError('action alignment invalid')
        return dict(self.raw,rgb=np.zeros((1,),np.uint8))


def test_projection_validates_before_cache_and_retains_exact_immutable_values():
    data=Dataset();view=ValidatedBatchView(data,cache_mib=1)
    first=view.episode(0);again=view.episode(0)
    assert data.calls==[0] and first is again and set(first)==set(FIELDS)
    for k in FIELDS:
        assert np.array_equal(first[k],data.raw[k]) and not np.shares_memory(first[k],data.raw[k])
        with pytest.raises(ValueError):first[k][0]=1
    view.episode(1);assert view.cache_bytes<=view.cache_limit
    data.invalid=True
    with pytest.raises(ValueError,match='alignment'):view.episode(2)
    assert 2 not in view.cache


def test_lru_evicts_without_changing_original_or_exceeding_budget():
    data=Dataset();view=ValidatedBatchView(data,cache_mib=1)
    for i in (0,1,2,0):view.episode(i)
    assert data.calls==[0,1,2,0] and view.stats()['peak_bytes']<=1048576
    assert len(view.cache)==2 and all(x.flags.writeable for x in data.raw.values())
    with pytest.raises(ValueError):ValidatedBatchView(data,cache_mib=4097)
