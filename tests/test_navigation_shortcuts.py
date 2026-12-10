import hashlib,json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.localization import PoseEstimate
from valorant_lab.navigation.compatibility import CompatibilitySession
from valorant_lab.navigation.observation import NOOP


def graph(tmp_path,*,version='lotus-a-shortcuts-v5',bidirectional=True):
    # Two coincident surveyed corridors. Nearest-only chooses a remote endpoint
    # even though another legal attachment reaches the requested local target.
    data=dict(schema='static-navigation-free-grid-v1',origin=[-1,-1],spacing=1,
              width=24,height=4,free_rows=[[[0,23]]]*4)
    raw=json.dumps(data).encode();(tmp_path/'grid.json').write_bytes(raw)
    nodes={k:dict(point=[x,0,0],target=True) for k,x in [('root',0),('far',20),('local',7)]}
    value=dict(version=version,layer='a-ground',nodes=nodes,
        static_accessibility=dict(file='grid.json',sha256=hashlib.sha256(raw).hexdigest()),
        edges=[dict(a='root',b='far',bidirectional=bidirectional,attach_radius=1.,verified=True),
               dict(a='root',b='local',bidirectional=bidirectional,attach_radius=1.,verified=True)])
    p=tmp_path/'graph.json';p.write_text(json.dumps(value));return CorridorGraph(p)


def pose():return PoseEstimate(6,0,0,'a-ground',1,1,True,'',0,0)


def length(points):return sum(np.linalg.norm(b-a) for a,b in zip(points,points[1:]))


def test_all_safe_attachments_choose_route_cost_without_legacy_change(tmp_path):
    new=graph(tmp_path);points,names=new.route(pose(),'local')
    assert length(points)==pytest.approx(1) and 'root' not in names
    old=graph(tmp_path,version='lotus-a-corridors-v3')
    assert length(old.route(pose(),'local')[0])==pytest.approx(13)


def test_shortcut_attachment_keeps_direction_layer_and_clearance(tmp_path):
    g=graph(tmp_path,bidirectional=False)
    with pytest.raises(ValueError,match='directed'):g.route(pose(),'root')
    with pytest.raises(ValueError,match='localization'):g.route(replace(pose(),layer='upstairs'),'local')
    with pytest.raises(ValueError,match='Outside'):g.route(replace(pose(),z=4),'local')
    for e in g.data['edges']:e['verified']=False
    with pytest.raises(ValueError,match='Outside'):g.route(pose(),'local')


def test_arrived_goal_handover_does_not_reset_or_discard_actual_observation():
    p=CompatibilitySession.__new__(CompatibilitySession)
    p.closed=False;p.paused=False;p.controls=[];p.legs=[];p.samples=1200;p.leg_samples=1200
    p.response={'frame':'actual-current-frame'};p.previous=(1,0,0,4,4,0,0,0)
    calls=[]
    p.actor=SimpleNamespace(set_goal=lambda g:calls.append(('goal',g)))
    def step(action,state):
        assert action==NOOP;calls.append(('executed',state));p.previous=NOOP
        p.response={'frame':'actual-post-release-frame'};return {'to_tick':3603}
    p._step=step;p._settle_leg=lambda reason:calls.append(('settle',reason));p._score=lambda:None
    p.control('goal','a_site')
    assert calls==[('executed','handover_goal'),('settle','goal_changed'),('goal','a_site')]
    assert p.leg_samples==0 and p.samples==1200
    assert p.response['frame']=='actual-post-release-frame'


def test_leg_timeout_stops_without_throwing_away_session():
    p=CompatibilitySession.__new__(CompatibilitySession);p.closed=p.paused=False
    p.leg_samples=1200;p.samples=1500;p.actor=SimpleNamespace(state='following',reason='')
    facts=[];p._step=lambda action,state:facts.append((action,state))
    assert p.advance()=='failed' and facts==[(NOOP,'leg_timeout')]
    assert not p.closed and p.samples==1500


def test_preview_budget_is_separate_from_training_physics():
    root=Path(__file__).resolve().parents[1]
    original=json.loads((root/'configs/navigation_lotus_v1.json').read_text())
    preview=json.loads((root/'configs/navigation_preview_v1.json').read_text())
    assert original['max_steps']==1200 and preview['max_steps']==24000
    for key in original:
        if key not in ('id','max_steps'):assert preview[key]==original[key]


def test_qualified_six_goal_graph_does_not_route_nearby_goals_via_root():
    import itertools
    root=Path(__file__).resolve().parents[1]
    g=CorridorGraph(root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    for start,goal in itertools.permutations(g.targets(),2):
        points,names=g.route(replace(pose(),x=g.nodes[start][0],z=g.nodes[start][1]),goal)
        if 'a_root' not in (start,goal):assert 'a_root' not in names
        if {start,goal}=={'a_site','a_tree'}:assert length(points)<20
