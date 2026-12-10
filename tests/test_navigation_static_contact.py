import importlib.util
from pathlib import Path
import numpy as np


def test_body_corner_step_is_not_centre_ground_or_overhead_roof():
    spec=importlib.util.spec_from_file_location('offline_ground',Path(__file__).parents[1]/'scripts/prepare_navigation_ground_route.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    boxes=np.array([[-17.5,-.3,23,-5,0,24.5],[-28.42,-.5,23.58,-16.58,.5,23.92],
                    [-18,2,23,-16,3,24]])
    assert module.contact_surface_height(boxes,[-16.4,0,23.4])==.5
    assert module.contact_surface_height(boxes,[-16,0,23.4])==0
    assert module.contact_surface_height(boxes,[-16.26,0,23.51])==0
