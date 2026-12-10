import copy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.navigation.observation import NOOP,lockstep_execution,public_from_response
from valorant_lab.navigation.planning import StaticAccessibility,CorridorGraph
from valorant_lab.navigation.scoring import NavigationScore
from test_navigation_contract import response


def test_nearby_points_across_wall_are_not_connected():
    grid=StaticAccessibility({'schema':'static-navigation-free-grid-v1','origin':[0,0],
        'spacing':.1,'width':5,'height':3,'free_rows':[[[0,1],[3,4]]]*3})
    assert grid.contains([.1,.1]) and grid.contains([.3,.1])
    assert not grid.segment_clear([.1,.1],[.3,.1])
    assert grid.segment_clear([0,0],[.1,.2])


def test_unique_ground_rejects_unwalkable_height_transition():
    data={'schema':'static-navigation-free-grid-v1','origin':[0,0],
        'spacing':.2,'width':4,'height':2,'free_rows':[[[0,3]]]*2,
        'surface_heights':[[0,-.3,-.6,-.9]]*2}
    grid=StaticAccessibility(data)
    assert grid.segment_clear([0,0],[.6,0])
    data['surface_heights']=[[0,0,-1,-1]]*2
    assert not StaticAccessibility(data).segment_clear([0,0],[.6,0])


def test_v2_graph_conservative_path_and_unverified_gate():
    root=Path(__file__).resolve().parents[1]
    from valorant_lab.navigation.localization import PoseEstimate
    p=PoseEstimate(-17.8,30.5,0,'a-ground',1,1,True,'',0,10)
    graph=CorridorGraph(root/'configs/navigation_graph_lotus_a_v2.json',engineering=True)
    points,_=graph.route(p,'a_entry')
    assert all(graph.static.segment_clear(a,b) for a,b in zip(points,points[1:]))
    with pytest.raises(ValueError):graph.route(replace(p,x=-18.8,z=30),'a_entry')


def test_factual_lockstep_window_no_missing_or_mixed_actions():
    before=response();before['nav_execution']={'to_tick':0}
    after=copy.deepcopy(before);after['nav_execution']={'schema':'navigation-lockstep-execution-v1',
        'episode_id':'e','physics_hz':60,'from_tick':0,'to_tick':3,
        'ticks':[{'tick':i,'action':list(NOOP),'begin_wall':i,'end_wall':i+.01} for i in range(3)]}
    assert lockstep_execution(after,before,NOOP)==NOOP
    after['nav_execution']['ticks'][1]['action'][0]=1
    with pytest.raises(ValueError):lockstep_execution(after,before,NOOP)
    after['nav_execution']['ticks'].pop()
    with pytest.raises(ValueError):lockstep_execution(after,before,NOOP)


def test_observation_gap_does_not_invent_stationarity():
    score=NavigationScore([0,0,0])
    info={'position':[0,0,0],'yaw':0,'speed':0,'simulation_time':0}
    for i in range(8):info['simulation_time']+=.05;score.add(info,NOOP,'parking')
    score.add(info,NOOP,'parking',.2)
    assert score.stationary==0 and not score.result(True,'arrived')['strict_success']
    for i in range(10):info['simulation_time']+=.05;score.add(info,NOOP,'parking')
    assert score.result(True,'arrived')['strict_success']


def test_public_previous_action_does_not_silently_round():
    with pytest.raises(ValueError):public_from_response(response(),[.2,*NOOP[1:]])


def test_unqualified_runtime_graph_requires_engineering(tmp_path):
    import json
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'configs/navigation_graph_lotus_a_v1.json').read_text(encoding='utf-8'))
    data['runtime_qualified']=False
    path=tmp_path/'candidate.json';path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='real-time qualification'):CorridorGraph(path)
    assert CorridorGraph(path,engineering=True).targets()


def test_short_entry_bridge_preserves_wall_and_length_bound():
    g=CorridorGraph.__new__(CorridorGraph);g.data={'version':'lotus-a-corridors-v3'}
    def grid(spans):return StaticAccessibility({'schema':'static-navigation-free-grid-v1','origin':[0,0],
        'spacing':.1,'width':8,'height':3,'free_rows':[spans]*3})
    g.static=grid([[2,7]]);g.visible_region=grid([[1,7]])
    assert g.attachment_clear(np.array([.1,.1]),np.array([.2,.1]))
    assert not g.attachment_clear(np.array([.1,.1]),np.array([.5,.1]))
    g.visible_region=grid([[0,1],[3,7]])
    assert not g.attachment_clear(np.array([.1,.1]),np.array([.3,.1]))
    g.data['version']='lotus-a-corridors-v2'
    assert not g.attachment_clear(np.array([.1,.1]),np.array([.2,.1]))
