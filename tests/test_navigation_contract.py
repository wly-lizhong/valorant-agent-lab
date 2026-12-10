import base64
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from valorant_lab.navigation.observation import *
from valorant_lab.navigation.localization import PoseEstimate
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.controller import goal_features,VisualFollower

ROOT=Path(__file__).resolve().parents[1]


def response():
    return dict(rgb=base64.b64encode(bytes(150*280*3)).decode(),width=280,height=150,
        nav=dict(version=VERSION,hud=HUD,roi=list(ROI),width=224,height=224,
            episode_id='e',frame_id=0,capture_time=10.,rgb=base64.b64encode(bytes(224*224*3)).decode()))


def test_truth_cannot_enter_public_observation_or_actor():
    r=response();a=public_from_response(r)
    r.update(info={'position':[99,1,200],'yaw':180,'enemy':[1,2,3]},view={'eye':[2,3,4]})
    b=public_from_response(r)
    assert set(a.__slots__)=={'rgb','minimap','episode_id','frame_id','capture_time','previous_action','dt','hud','execution_actions','execution_version'}
    for key in a.__slots__:
        assert np.array_equal(getattr(a,key),getattr(b,key))
    pose=PoseEstimate(-18,30.5,0,'a-ground',1,1,True,'',0,10)
    class Locator:
        def locate(self,obs):return pose,{}
    g=CorridorGraph(ROOT/'configs/navigation_graph_lotus_a_v1.json',engineering=True)
    first=VisualFollower(Locator(),g);second=VisualFollower(Locator(),g)
    first.set_goal('a_entry');second.set_goal('a_entry')
    assert first.decide(a)[0]==second.decide(b)[0]


def test_same_pose_different_goal_changes_geometry_and_route():
    g=CorridorGraph(ROOT/'configs/navigation_graph_lotus_a_v1.json',engineering=True)
    pose=PoseEstimate(-13,21,0,'a-ground',1,1,True,'',0,10)
    a,_=g.route(pose,'a_root');b,_=g.route(pose,'a_entry')
    assert not np.array_equal(a[-1],b[-1])
    assert not np.array_equal(goal_features(pose,a[-1],a[-1],5,1,False),goal_features(pose,b[-1],b[-1],5,1,False))


def test_unverified_edges_and_across_wall_attach_rejected(tmp_path):
    import json
    path=ROOT/'configs/navigation_graph_lotus_a_v1.json'
    graph=json.loads(path.read_text(encoding='utf-8'))
    for edge in graph['edges']:edge['verified']=False
    path=tmp_path/'unverified.json';path.write_text(json.dumps(graph),encoding='utf-8')
    pose=PoseEstimate(-18,30.5,0,'a-ground',1,1,True,'',0,10)
    with pytest.raises(ValueError):CorridorGraph(path).route(pose,'a_entry')
    with pytest.raises(ValueError):CorridorGraph(path,engineering=True).route(replace(pose,x=-20,z=21),'a_entry')
    with pytest.raises(ValueError):CorridorGraph(path,engineering=True).route(replace(pose,layer='upstairs'),'a_entry')


def test_observation_identity_and_forbidden_actions():
    r=response();r['nav']['hud']='rotating'
    with pytest.raises(ValueError):public_from_response(r)
    o=public_from_response(response());order=ObservationOrder();order.accept(o)
    with pytest.raises(ValueError):order.accept(o)
    for i in (4,5,6,7):
        a=list(NOOP);a[i]=1
        with pytest.raises(ValueError):navigation_action(a)
    with pytest.raises(ValueError):navigation_action([.9,*NOOP[1:]])


def test_goal_cancel_releases_and_invalidates():
    g=CorridorGraph(ROOT/'configs/navigation_graph_lotus_a_v1.json',engineering=True)
    a=VisualFollower(None,g);a.set_goal('a_root');old=a.generation
    assert a.cancel()==NOOP and a.generation>old and not a.path
    assert a.decide(public_from_response(response()))[0]==NOOP


def test_east_is_positive_yaw_in_actual_movement_protocol():
    pose=PoseEstimate(-18,30.5,90,'a-ground',1,1,True,'',0,10)
    f=goal_features(pose,[-17,30.5],[-17,30.5],1,1,False)
    assert abs(f[0]-.1)<1e-6 and abs(f[1])<1e-6 and abs(f[3])<1e-6
    pose=replace(pose,yaw=0)
    f=goal_features(pose,[-17,30.5],[-17,30.5],1,1,False)
    assert abs(f[1]-.1)<1e-6 and abs(f[3]-1)<1e-6
