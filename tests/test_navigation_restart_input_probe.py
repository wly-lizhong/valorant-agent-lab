import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('restart_probe',Path(__file__).parents[1]/'scripts/navigation_restart_input_probe.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


@pytest.mark.parametrize('scale',[.5,2.])
def test_public_target_changes_consistently_without_self_or_history(scale):
    g=np.array([.03,.04,.05,.8,.6,1.,2.,1.015,2.02,0.,1.,.9,.8,.5,.05,1.],np.float32)
    before=g.copy();out=module.radial_goal(g,scale)
    assert np.array_equal(g,before)
    assert np.allclose(out[:3],g[:3]*scale)
    assert np.allclose(out[7:9]-out[5:7],scale*(g[7:9]-g[5:7]))
    assert np.array_equal(out[[3,4,5,6,9,10,11,12,13,14,15]],g[[3,4,5,6,9,10,11,12,13,14,15]])


def test_unknown_input_or_intervention_rejected():
    with pytest.raises(ValueError):module.radial_goal(np.zeros(12),2.)
    with pytest.raises(ValueError):module.radial_goal(np.full(16,np.nan),2.)
    with pytest.raises(ValueError):module.radial_goal(np.zeros(16),0.)
