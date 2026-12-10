import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from valorant_lab.navigation.localization_region import build_region, load_region
from valorant_lab.navigation.planning import StaticAccessibility


def fixture_data():
    original = dict(schema='static-navigation-free-grid-v1', layer='a-ground',
                    origin=[0., 0.], spacing=.1, width=31, height=31,
                    free_rows=[[[10, 20]] if 10 <= z <= 20 else [] for z in range(31)],
                    body_half_width=.34, localization_allowance=.074, source_collision_sha256='collision')
    boxes = [[0., -.3, 0., 3., 0., 3.], [2.5, 0., 0., 3., 3., 3.]]
    return original, boxes


def test_recognition_can_include_body_reserve_without_changing_traversability():
    original, boxes = fixture_data()
    new = build_region(boxes, original, collision_sha256='collision', original_sha256='old')
    known = StaticAccessibility({**new, 'schema': 'static-navigation-free-grid-v1'})
    old = StaticAccessibility(original)
    assert known.contains([2.2, 1.5]) and not old.contains([2.2, 1.5])
    assert not known.contains([2.5, 1.5])  # actual wall, not body reserve
    assert not known.contains([.2, .2])  # no global expansion to unaudited ground
    assert np.all(known.free[old.free])


def test_new_cells_reject_stacked_surface_and_missing_floor():
    original, boxes = fixture_data()
    boxes.append([2.1, .5, 1., 2.4, 1., 2.])
    new = build_region(boxes, original, collision_sha256='collision', original_sha256='old')
    grid = StaticAccessibility({**new, 'schema': 'static-navigation-free-grid-v1'})
    assert not grid.contains([2.2, 1.5])
    with pytest.raises(ValueError, match='Collision'):
        build_region(boxes, original, collision_sha256='other', original_sha256='old')


def test_loader_checks_identity_and_does_not_modify_goal_grid(tmp_path):
    original, boxes = fixture_data()
    new = build_region(boxes, original, collision_sha256='collision', original_sha256='old')
    path = tmp_path / 'region.json';path.write_text(json.dumps(new))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    old = StaticAccessibility(original)
    graph = SimpleNamespace(layer='a-ground', data={'visible_region': {'sha256': 'old'}}, visible_region=old, static=old)
    loaded = load_region(path, digest, graph=graph)
    assert loaded.contains([2.2, 1.5]) and not graph.static.contains([2.2, 1.5])
    with pytest.raises(ValueError, match='SHA'):
        load_region(path, 'bad', graph=graph)
    graph.data['visible_region']['sha256'] = 'different'
    with pytest.raises(ValueError, match='parent'):
        load_region(path, digest, graph=graph)


def test_new_margin_requires_causal_same_episode_ground_history():
    from valorant_lab.navigation.localization_region import TrackedGroundRegion
    original,boxes=fixture_data()
    boxes.append([2.1, 3., 1., 2.4, 3.1, 2.])
    new=build_region(boxes,original,collision_sha256='collision',original_sha256='old')
    known=StaticAccessibility({**new,'schema':'static-navigation-free-grid-v1'})
    region=TrackedGroundRegion(known,StaticAccessibility(original))
    def obs(frame,episode='a',jump=0):
        return SimpleNamespace(episode_id=episode,frame_id=frame,capture_time=1.+frame*.05,dt=.05,previous_action=(1,0,0,4,4,jump,0,0))
    assert not region.recognizes([2.2,1.5],obs(0),confidence_valid=True)
    assert region.recognizes([2.,1.5],obs(0),confidence_valid=True)
    assert region.recognizes([2.2,1.5],obs(1),confidence_valid=True)
    assert not region.recognizes([2.2,1.5],obs(2,'b'),confidence_valid=True)
    assert region.recognizes([2.,1.5],obs(2),confidence_valid=True)
    assert not region.recognizes([2.2,1.5],obs(3,jump=1),confidence_valid=True)
    assert not region.recognizes([2.2,1.5],obs(4),confidence_valid=True)


def test_layer_transition_latches_unknown_even_inside_old_mask():
    from valorant_lab.navigation.localization_region import TrackedGroundRegion
    original, _ = fixture_data()
    grid = StaticAccessibility(original)
    cap = dict(schema='navigation-static-layer-capabilities-v1', layer='a-ground',
               unsupported_regions=[dict(id='rope', kind='automatic_layer_transition',
                   center=[1.5,1.5],radius=.2,uncertainty_margin=.1)])
    region=TrackedGroundRegion(grid,grid,capabilities=cap)
    def obs(frame, episode='a'):
        return SimpleNamespace(episode_id=episode,frame_id=frame,capture_time=frame*.05,
                               dt=.05,previous_action=(0,0,0,4,4,0,0,0))
    assert region.recognizes([1.,1.],obs(0),confidence_valid=True)
    assert not region.recognizes([1.5,1.5],obs(1),confidence_valid=True)
    assert region.last_rejection_reason == 'unsupported_static_layer_transition'
    assert not region.recognizes([1.,1.],obs(2),confidence_valid=True)
    assert region.last_rejection_reason == 'unsupported_layer_transition_requires_reset'
    assert region.recognizes([1.,1.],obs(0,'b'),confidence_valid=True)


def test_capability_version_and_embedded_identity(tmp_path):
    from valorant_lab.navigation.localization_region import with_layer_capabilities
    original, boxes = fixture_data()
    cap = dict(schema='navigation-static-layer-capabilities-v1',layer='a-ground',
               unsupported_regions=[dict(id='rope',kind='automatic_layer_transition',
                   center=[1.5,1.5],radius=.2,uncertainty_margin=.1)])
    new=with_layer_capabilities(build_region(boxes,original,collision_sha256='collision',original_sha256='old'),cap)
    path=tmp_path/'region.json';path.write_text(json.dumps(new))
    grid=StaticAccessibility(original)
    graph=SimpleNamespace(layer='a-ground',data={'visible_region':{'sha256':'old'}},visible_region=grid)
    assert load_region(path,hashlib.sha256(path.read_bytes()).hexdigest(),graph=graph).exclusions
    new['static_capabilities']['unsupported_regions'][0]['radius']=.3
    path.write_text(json.dumps(new))
    with pytest.raises(ValueError,match='identity'):
        load_region(path,hashlib.sha256(path.read_bytes()).hexdigest(),graph=graph)


def test_unknown_interaction_schema_is_not_silently_accepted():
    from valorant_lab.navigation.localization_region import with_layer_capabilities
    original,boxes=fixture_data()
    region=build_region(boxes,original,collision_sha256='collision',original_sha256='old')
    with pytest.raises(ValueError,match='schema'):
        with_layer_capabilities(region,dict(schema='different',layer='a-ground'))
