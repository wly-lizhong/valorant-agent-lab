"""Offline teacher/control baseline only. Never imported by the learned actor.

Continuous start/goal planning uses the existing conservative static grid.
No named endpoint is a mandatory intermediate destination. Successful real
keyboard execution and quality review are still required before BC admission.
"""
import heapq
import time
import numpy as np
from .controller import VisualFollower


def grid_route(grid, start, end, deadline):
    def cell(p):return tuple(np.rint((np.asarray(p)-grid.origin)/grid.spacing).astype(int)[::-1])
    def point(c):return grid.origin+np.array(c[::-1])*grid.spacing
    if not grid.contains(start) or not grid.contains(end):raise ValueError('Unsupported continuous start/goal')
    source, goal = cell(start), cell(end)
    queue=[(0.,0.,source)]; costs={source:0.}; parents={}; height,width=grid.free.shape
    directions=((0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1))
    while queue:
        _,cost,node=heapq.heappop(queue)
        if cost!=costs[node]:continue
        if node==goal:break
        if time.monotonic()>deadline:raise TimeoutError('Bounded teacher planning exceeded')
        z,x=node
        for dz,dx in directions:
            nz,nx=z+dz,x+dx;nxt=(nz,nx)
            if not(0<=nz<height and 0<=nx<width) or not grid.free[nz,nx]:continue
            if dz and dx and not(grid.free[z,nx] and grid.free[nz,x]):continue
            if grid.heights is not None and abs(grid.heights[nz,nx]-grid.heights[z,x])>.35:continue
            new=cost+(2**.5 if dz and dx else 1.)
            if new<costs.get(nxt,float('inf')):
                costs[nxt]=new;parents[nxt]=node
                heapq.heappush(queue,(new+np.hypot(nz-goal[0],nx-goal[1]),new,nxt))
    if goal not in costs:raise ValueError('No static supported route')
    cells=[goal]
    while cells[-1]!=source:cells.append(parents[cells[-1]])
    cells.reverse();points=[np.asarray(start),*(point(c) for c in cells[1:-1]),np.asarray(end)]
    route=[points[0]];at=0
    while at<len(points)-1:
        far=len(points)-1
        while far>at and not grid.segment_clear(route[-1],points[far]):far-=1
        if far==at:raise ValueError('Unsafe teacher simplification')
        if np.linalg.norm(route[-1]-points[far])>.03:route.append(points[far])
        at=far
    return route


class ContinuousTeacherGraph:
    def __init__(self, surveyed, goal):
        self.static=surveyed.static;self.visible_region=surveyed.visible_region
        self.layer=surveyed.layer;self.data=dict(surveyed.data)
        # Reuse v3 localization margins and turn semantics without routing its nodes.
        self.data['version']='lotus-a-corridors-v3'
        self.goal=None;self.nodes={};self.set_goal(goal)

    def set_goal(self, goal):
        if goal.layer!=self.layer or goal.map_version!=self.data['map_art_sha256']:
            raise ValueError('Unsupported teacher goal map/layer')
        if not self.static.contains([goal.x,goal.z]):raise ValueError('Goal not on conservative supported floor')
        self.goal=goal;self.nodes={'continuous':np.array([goal.x,goal.z])}
        self.data['nodes']={'continuous':dict(point=[goal.x,0.,goal.z],target=True)}

    def targets(self):return self.data['nodes']
    def attachment_clear(self,a,b):return self.static.segment_clear(a,b)
    def route(self,pose,target):
        if not pose.valid or pose.layer!=self.layer or target!='continuous':raise ValueError('Invalid teacher localization/goal')
        points=grid_route(self.static,[pose.x,pose.z],self.nodes['continuous'],time.monotonic()+4.)
        return points,['continuous-current-pose',*['static-corner']*(len(points)-2),'continuous-goal']


class ContinuousTeacher(VisualFollower):
    def __init__(self, localizer, graph, goal, *, preserve_localization_region=False):
        # Correction replay already established a versioned perception region
        # and its observed floor continuity. Do not replace it with a routing
        # margin at handoff. This does not widen the teacher traversability grid.
        region,layer=localizer.static_region,localizer.static_layer
        if preserve_localization_region and (region is None or layer!=graph.layer):
            raise ValueError('A matching established localization region is required')
        super().__init__(localizer,ContinuousTeacherGraph(graph,goal),shared_recovery=False)
        if preserve_localization_region:
            self.localizer.static_region=region;self.localizer.static_layer=layer
        self.set_goal('continuous')

    def change_goal(self, goal):
        self.graph.set_goal(goal);self.set_goal('continuous')
