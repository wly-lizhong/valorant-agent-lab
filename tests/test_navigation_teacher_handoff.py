from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.continuous_teacher import ContinuousTeacher


class Grid:
    def contains(self, point):return True


def inputs():
    region=object();grid=Grid();visible=Grid()
    loc=SimpleNamespace(static_region=region,static_layer='a-ground')
    graph=SimpleNamespace(static=grid,visible_region=visible,layer='a-ground',
        data={'map_art_sha256':'map','version':'lotus-a-shortcuts-v5'})
    goal=SimpleNamespace(layer='a-ground',map_version='map',x=1.,z=2.)
    return loc,graph,goal,region


def test_correction_teacher_preserves_perception_without_changing_path_grid():
    loc,graph,goal,region=inputs()
    teacher=ContinuousTeacher(loc,graph,goal,preserve_localization_region=True)
    assert teacher.localizer.static_region is region
    assert teacher.graph.static is graph.static
    assert teacher.graph.visible_region is graph.visible_region
    assert teacher.localizer.static_layer=='a-ground'
    assert np.array_equal(teacher.graph.nodes['continuous'],[1.,2.])


def test_legacy_teacher_remains_unchanged_and_invalid_override_is_rejected():
    loc,graph,goal,_=inputs();teacher=ContinuousTeacher(loc,graph,goal)
    assert teacher.localizer.static_region is graph.visible_region
    loc.static_region=None
    with pytest.raises(ValueError):ContinuousTeacher(loc,graph,goal,preserve_localization_region=True)
    loc.static_region=object();loc.static_layer='upper'
    with pytest.raises(ValueError):ContinuousTeacher(loc,graph,goal,preserve_localization_region=True)
