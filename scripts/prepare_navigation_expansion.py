"""Offline conservative ground-surface expansion; zero automatic approval.

Raw geometry may prepare paths, but only real traversal can mark edges verified.
No floor/door reconstruction, collider modification or live truth input.
"""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import time

import numpy as np

from valorant_lab.navigation.planning import StaticAccessibility


def main():
    p=argparse.ArgumentParser()
    for n in ('collision','root','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    boxes=np.asarray(json.loads(a.collision.read_text())['boxes'],float)
    origin=np.array([-31.,-12.]);spacing=.1;width,height=441,481
    half=.34;inflation=half+.074+.12+spacing/2
    supports=np.zeros((height,width),bool);blocked=supports.copy();floor_blocked=supports.copy()
    def paint(grid,box,margin):
        low=np.ceil((box[[0,2]]-margin-origin)/spacing).astype(int)
        high=np.floor((box[[3,5]]+margin-origin)/spacing).astype(int)
        left,top=np.maximum(low,0);right,bottom=np.minimum(high,[width-1,height-1])
        if left<=right and top<=bottom:grid[top:bottom+1,left:right+1]=True
    for box in boxes[(boxes[:,4]>=-.05)&(boxes[:,4]<=.2)]:paint(supports,box,0)
    for box in boxes[(boxes[:,4]>.2)&(boxes[:,1]<2.)]:
        paint(blocked,box,inflation)
        paint(floor_blocked,box,half+.074+spacing/2)
    # Require complete footprint support. Conservative rounding, not a sampled
    # centre that can hang over holes or bridge disconnected floor patches.
    import cv2
    radius=int(np.ceil((half+spacing/2)/spacing))
    support=cv2.erode(supports.astype(np.uint8),np.ones((radius*2+1,radius*2+1),np.uint8),
                  borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    safe=support&~blocked
    floor_safe=support&~floor_blocked
    def spans(grid):
        rows=[]
        for row in grid:
            row_spans=[];start=None
            for i,ok in enumerate([*row,False]):
                if ok and start is None:start=i
                if not ok and start is not None:row_spans.append([start,i-1]);start=None
            rows.append(row_spans)
        return rows
    rows=spans(safe)
    data={'schema':'static-navigation-free-grid-v1','layer':'a-ground','origin':origin.tolist(),
          'spacing':spacing,'width':width,'height':height,'free_rows':rows,
          'source_collision_sha256':hashlib.sha256(a.collision.read_bytes()).hexdigest(),
          'body_half_width':half,'localization_allowance':.074,'control_allowance':.12,
          'cell_guard':spacing/2,'excluded_obstacle_height_above_m':.2,
          'scope':'A zero-height support only; no inferred B/C floor, doors or steps',
          'free_cells':int(safe.sum())}
    grid_path=a.output/'navigation_static_lotus_a_expansion_v1.json'
    grid_path.write_text(json.dumps(data,separators=(',',':')))
    floor_path=a.output/'navigation_visible_lotus_a_ground_v1.json'
    floor_data={**data,'free_rows':spans(floor_safe),'free_cells':int(floor_safe.sum()),
                'control_allowance':0.,'scope':'Known zero-height floor with body/localization margin; planning separately adds 0.12m control margin'}
    floor_path.write_text(json.dumps(floor_data,separators=(',',':')))
    grid=StaticAccessibility(data)
    def index(point):return tuple(np.rint((np.asarray(point)-origin)/spacing).astype(int)[::-1])
    def point(index):return origin+np.array(index)[::-1]*spacing
    def path(start,end):
        start,end=index(start),index(end);front=[(0.,start)];cost={start:0.};parents={}
        while front:
            _,node=heapq.heappop(front)
            if node==end:break
            for dz,dx in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)]:
                z,x=node[0]+dz,node[1]+dx;nxt=(z,x)
                if not(0<=z<height and 0<=x<width) or not safe[z,x]:continue
                if dx and dz and not(safe[node[0],x] and safe[z,node[1]]):continue
                value=cost[node]+np.hypot(dx,dz)
                if value<cost.get(nxt,float('inf')):
                    cost[nxt]=value;parents[nxt]=node
                    heapq.heappush(front,(value+np.hypot(z-end[0],x-end[1]),nxt))
            if time.monotonic()-began>120:raise TimeoutError('Static preparation budget')
        if end not in cost:return None
        nodes=[end]
        while nodes[-1]!=start:nodes.append(parents[nodes[-1]])
        nodes.reverse();points=[point(n) for n in nodes];simple=[np.asarray(start_point)]
        at=0
        while at<len(points)-1:
            far=len(points)-1
            while far>at+1 and not grid.segment_clear(simple[-1],points[far]):far-=1
            if not grid.segment_clear(simple[-1],points[far]):return None
            simple.append(points[far]);at=far
        return simple
    previous=json.loads((a.root/'configs/navigation_graph_lotus_a_v2.json').read_text())
    start_point=np.array(previous['nodes']['a_root']['point'])[[0,2]]
    candidates={k:(v['name'],np.array(v['point'])[[0,2]]) for k,v in previous['nodes'].items() if v.get('target')}
    candidates.update(a_site=('A 包点前侧',np.array([.5,2.])),a_tree=('A 树屋西侧地面',np.array([0.,15.])))
    nodes={};edges=[];audit=[];coord_ids={}
    def add_node(p,key=None,name=None,target=False):
        coord=tuple(np.round(p,4))
        if coord in coord_ids:
            old=coord_ids[coord]
            if target:nodes[old].update(target=True,name=name)
            return old
        key=key or f'corridor_{len(nodes):02d}';coord_ids[coord]=key
        nodes[key]={'name':name or '已知通路中点','point':[float(p[0]),0.,float(p[1])],'target':target}
        return key
    add_node(start_point,'a_root',candidates['a_root'][0],True)
    free=np.argwhere(safe)
    for key,(name,wanted) in candidates.items():
        if key=='a_root':continue
        chosen=wanted
        if not grid.contains(chosen):
            distance=np.linalg.norm((origin+free[:,::-1]*spacing)-wanted,axis=1)
            if distance.min()>2:
                audit.append({'target':key,'status':'no_clear_ground_within_2m'});continue
            chosen=point(tuple(free[distance.argmin()]))
        route=path(start_point,chosen)
        if route is None:audit.append({'target':key,'status':'not_connected_on_flat_ground'});continue
        goal_id=add_node(route[-1],key,name,True)
        sequence=[add_node(v) if i<len(route)-1 else goal_id for i,v in enumerate(route)]
        for left,right in zip(sequence,sequence[1:]):
            if left==right:continue
            pair=frozenset((left,right))
            if any(frozenset((e['a'],e['b']))==pair for e in edges):continue
            edges.append({'a':left,'b':right,'bidirectional':True,'attach_radius':1.4,'verified':False})
        audit.append({'target':key,'status':'static_candidate_only','point':nodes[goal_id]['point'],'segments':len(sequence)-1})
    graph={k:v for k,v in previous.items() if k not in ['nodes','edges','static_accessibility','evidence']}
    graph.update(version='lotus-a-corridors-v3',status='unverified_static_candidates',nodes=nodes,edges=edges,
        static_accessibility={'file':grid_path.name,'sha256':hashlib.sha256(grid_path.read_bytes()).hexdigest()},
        visible_region={'file':floor_path.name,'sha256':hashlib.sha256(floor_path.read_bytes()).hexdigest()},
        evidence={'kind':'offline_only_not_keyboard_verified'})
    (a.output/'navigation_graph_lotus_a_v3.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2))
    goals=[k for k,v in nodes.items() if v['target']];pairs=[]
    for k in goals[1:]:pairs.extend([('a_root',k),(k,'a_root')])
    if len(goals)>2:pairs.extend([(goals[-2],goals[-1]),(goals[-1],goals[-2])])
    tasks=[{'id':f'expand-{i:02d}','start':nodes[s]['point'],'yaw':(i*137.507+89)%360-180,
            'goal':g,'seed':626920+i,'split':'dev','family':'expansion-engineering','max_sim_seconds':30}
           for i,(s,g) in enumerate(pairs[:12])]
    (a.output/'navigation_expansion_12.json').write_text(json.dumps({'schema':'navigation-panel-v1','split':'dev','tasks':tasks},indent=2))
    result={'status':'complete','wall_seconds':time.monotonic()-began,'targets':audit,'targets_count':len(goals),
            'edges':len(edges),'engine_approved':False,'C_scope_blocked':True,
            'C_reason':'source collision X minimum -68 vs C map anchors around -98; no artificial floor added'}
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
