"""Add all-pairs static candidates; never approve an untraversed shortcut.

Offline use of the existing conservative, same-floor grid. It is not a live
position source. Historical graph and static clearances are left unchanged.
"""
import argparse,copy,hashlib,heapq,itertools,json,time
from pathlib import Path
import numpy as np
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.localization import PoseEstimate


def shortest_ground_path(grid,start,end,deadline):
    def cell(p):return tuple(np.rint((np.asarray(p)-grid.origin)/grid.spacing).astype(int)[::-1])
    def point(c):return grid.origin+np.array(c[::-1])*grid.spacing
    source,goal=cell(start),cell(end)
    if not grid.contains(start) or not grid.contains(end):raise ValueError('Unsupported target')
    frontier=[(0.,0.,source)];costs={source:0.};parents={};height,width=grid.free.shape
    directions=((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))
    while frontier:
        _,cost,node=heapq.heappop(frontier)
        if cost!=costs[node]:continue
        if node==goal:break
        if time.monotonic()>deadline:raise TimeoutError('Static candidate preparation bound')
        z,x=node
        for dz,dx in directions:
            nz,nx=z+dz,x+dx;nxt=(nz,nx)
            if not(0<=nz<height and 0<=nx<width) or not grid.free[nz,nx]:continue
            if dz and dx and not(grid.free[z,nx] and grid.free[nz,x]):continue
            distance=cost+(2**.5 if dz and dx else 1.)
            if distance<costs.get(nxt,float('inf')):
                costs[nxt]=distance;parents[nxt]=node
                heapq.heappush(frontier,(distance+np.hypot(nz-goal[0],nx-goal[1]),distance,nxt))
    if goal not in costs:raise ValueError('No conservative same-floor route')
    cells=[goal]
    while cells[-1]!=source:cells.append(parents[cells[-1]])
    cells.reverse();points=[np.asarray(start),*(point(c) for c in cells[1:-1]),np.asarray(end)]
    route=[points[0]];at=0
    while at<len(points)-1:
        far=len(points)-1
        while far>at and not grid.segment_clear(route[-1],points[far]):far-=1
        if far==at:raise ValueError('Cannot simplify without leaving safe cells')
        if np.linalg.norm(route[-1]-points[far])>.03:route.append(points[far])
        at=far
    return route


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);deadline=time.monotonic()+120
    original=a.root/'configs/navigation_graph_lotus_a_v3.json';old=CorridorGraph(original)
    graph=copy.deepcopy(old.data);graph.update(version='lotus-a-shortcuts-v5',runtime_qualified=False,
        status='static_candidate_not_keyboard_approved',evidence={'parent_sha256':hashlib.sha256(original.read_bytes()).hexdigest()})
    ids={tuple(np.round(np.asarray(v['point'])[[0,2]],4)):k for k,v in graph['nodes'].items()}
    pairs=[];new_edges=[]
    for left,right in itertools.combinations(old.targets(),2):
        route=shortest_ground_path(old.static,old.nodes[left],old.nodes[right],deadline);names=[]
        for pt in route:
            key=tuple(np.round(pt,4))
            if key not in ids:
                ids[key]=f'shortcut_{len(ids):02d}'
                graph['nodes'][ids[key]]=dict(name='已核查通路转角',point=[float(pt[0]),0.,float(pt[1])],target=False)
            names.append(ids[key])
        for l,r in zip(names,names[1:]):
            if any({e['a'],e['b']}=={l,r} for e in graph['edges']):continue
            graph['edges'].append(dict(a=l,b=r,bidirectional=True,attach_radius=1.4,verified=False))
            new_edges.append([l,r])
        pose=PoseEstimate(*old.nodes[left],0,old.layer,1,1,True,'',0,0)
        old_points,old_names=old.route(pose,right)
        length=lambda points:sum(float(np.linalg.norm(x-y)) for x,y in zip(points,points[1:]))
        pairs.append(dict(start=left,goal=right,old_names=old_names,old_metres=length(old_points),candidate_metres=length(route),candidate_names=names))
    target=a.output/'navigation_graph_lotus_a_shortcuts_v5.json'
    for kind in ('static_accessibility','visible_region'):
        entry=graph[kind];(a.output/entry['file']).write_bytes((original.parent/entry['file']).read_bytes())
    target.write_text(json.dumps(graph,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tasks=[]
    for start,goal in itertools.permutations(old.targets(),2):
        tasks.append(dict(id=f'pair-{start}-to-{goal}',split='dev',start=graph['nodes'][start]['point'],goal=goal,
            yaw=(len(tasks)*137.507+89)%360-180,seed=627300+len(tasks),family='goal-pair-engineering',max_sim_seconds=45))
    (a.output/'pairs30.json').write_text(json.dumps(dict(schema='navigation-panel-v1',tasks=tasks),indent=2))
    report=dict(status='prepared_not_approved',old_edges=len(old.data['edges']),new_edges=new_edges,pairs=pairs,learning_updates=0)
    (a.output/'preparation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
