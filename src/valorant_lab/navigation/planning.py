"""A* on explicitly surveyed corridor edges; no global nearest-edge teleport."""
import heapq
import json
import hashlib
from pathlib import Path
import numpy as np


def project_segment(p,a,b):
    v=b-a;t=float(np.clip(np.dot(p-a,v)/max(float(v@v),1e-12),0,1))
    q=a+t*v
    return q,float(np.linalg.norm(p-q)),t


class CorridorGraph:
    def __init__(self,path,*,engineering=False):
        self.data=json.loads(Path(path).read_text(encoding='utf-8'));self.engineering=engineering
        if self.data.get('runtime_qualified') is False and not engineering:
            raise ValueError('This corridor has not passed real-time qualification; engineering use only')
        if self.data['version'] not in ('lotus-a-corridors-v1','lotus-a-corridors-v2','lotus-a-corridors-v3','lotus-ab-ground-v4','lotus-a-shortcuts-v5'):raise ValueError('Unknown graph version')
        self.nodes={k:np.array(v['point'],float)[[0,2]] for k,v in self.data['nodes'].items()}
        self.layer=self.data['layer']
        self.static=None
        self.visible_region=None
        if self.data['version'] in ('lotus-a-corridors-v2','lotus-a-corridors-v3','lotus-ab-ground-v4','lotus-a-shortcuts-v5'):
            entry=self.data['static_accessibility'];root=Path(path).resolve().parent
            filename=(root/entry['file']).resolve()
            if not filename.is_relative_to(root):raise ValueError('Static map path escapes config directory')
            raw=filename.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Static accessibility identity mismatch')
            self.static=StaticAccessibility(json.loads(raw))
            for edge in self.data['edges']:
                if not self.static.segment_clear(self.nodes[edge['a']],self.nodes[edge['b']]):
                    raise ValueError('Corridor crosses unsupported static map cells')
            if 'visible_region' in self.data:
                entry=self.data['visible_region'];filename=(root/entry['file']).resolve()
                if not filename.is_relative_to(root):raise ValueError('Floor map path escapes config directory')
                raw=filename.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Floor map identity mismatch')
                self.visible_region=StaticAccessibility(json.loads(raw))

    def targets(self):
        return {k:v for k,v in self.data['nodes'].items() if v.get('target')}

    def attachment_clear(self,p,q):
        if self.static is None or self.static.segment_clear(p,q):return True
        # v3 can admit a short entry from known safe ground into the reserved
        # path centre. Both body + localization margins remain compulsory;
        # only the extra path-following margin is not required before entry.
        return bool(self.data['version'] in ('lotus-a-corridors-v3','lotus-ab-ground-v4','lotus-a-shortcuts-v5') and self.visible_region is not None
                    and np.linalg.norm(np.asarray(p)-q)<=.2
                    and self.visible_region.segment_clear(p,q))

    def route(self,pose,target):
        if not pose.valid or pose.layer!=self.layer:raise ValueError('Invalid/unsupported visual localization')
        if target not in self.targets():raise ValueError('Unknown destination')
        p=np.array([pose.x,pose.z]);edges=[e for e in self.data['edges'] if e['verified'] or self.engineering]
        adjacent={k:[] for k in self.nodes};candidates=[]
        for e in edges:
            a,b=e['a'],e['b'];dist=float(np.linalg.norm(self.nodes[a]-self.nodes[b]))
            adjacent[a].append((b,dist))
            if e['bidirectional']:adjacent[b].append((a,dist))
            q,d,t=project_segment(p,self.nodes[a],self.nodes[b])
            # Staying within a surveyed corridor is required, not simply selecting
            # whichever graph edge is nearest across a wall or another floor.
            if d<=e['attach_radius'] and self.attachment_clear(p,q):
                candidates.append((d,a,b,q,e))
        if not candidates:raise ValueError('Outside surveyed corridor: refuse across-wall attachment')
        # At a junction several separately surveyed corridors may overlap.
        # Choosing just the nearest one can force a needless trip to its far
        # endpoint. v5 chooses the full route cost over ALL safe attachments.
        # Keep historical v1-v4 routing unchanged for frozen comparisons.
        selected=candidates if self.data['version']=='lotus-a-shortcuts-v5' else [min(candidates,key=lambda x:x[0])]
        nodes={**self.nodes,'@start':p};adjacent['@start']=[]
        for i,(_,a,b,q,e) in enumerate(selected):
            name=f'@projection{i}' if len(selected)>1 else '@projection'
            nodes[name]=q;adjacent['@start'].append((name,float(np.linalg.norm(p-q))))
            adjacent[name]=[(b,float(np.linalg.norm(q-nodes[b])))]
            if e['bidirectional']:adjacent[name].append((a,float(np.linalg.norm(q-nodes[a]))))
        costs={'@start':0.};parent={};heap=[(0.,'@start')]
        while heap:
            _,at=heapq.heappop(heap)
            if at==target:break
            for nxt,w in adjacent[at]:
                cost=costs[at]+w
                if cost<costs.get(nxt,float('inf')):
                    costs[nxt]=cost;parent[nxt]=at;heapq.heappush(heap,(cost+float(np.linalg.norm(nodes[nxt]-nodes[target])),nxt))
        if target not in costs:raise ValueError('No verified directed path')
        names=[target]
        while names[-1]!='@start':names.append(parent[names[-1]])
        names.reverse();points=[]
        for name in names:
            if not points or np.linalg.norm(points[-1]-nodes[name])>.03:points.append(nodes[name])
        return points,names


class StaticAccessibility:
    """Known static-map centre access; no live engine state enters this class."""
    def __init__(self,data):
        if data['schema']!='static-navigation-free-grid-v1':raise ValueError('Unknown static grid')
        self.origin=np.asarray(data['origin'],float);self.spacing=float(data['spacing'])
        self.free=np.zeros((data['height'],data['width']),bool)
        self.heights=np.asarray(data['surface_heights'],float) if 'surface_heights' in data else None
        if self.heights is not None and self.heights.shape!=self.free.shape:raise ValueError('Static surface shape mismatch')
        for z,spans in enumerate(data['free_rows']):
            for left,right in spans:self.free[z,left:right+1]=True

    def contains(self,p):
        x,z=np.rint((np.asarray(p)-self.origin)/self.spacing).astype(int)
        return bool(0<=z<self.free.shape[0] and 0<=x<self.free.shape[1] and self.free[z,x])

    def segment_clear(self,a,b):
        a=np.asarray(a);b=np.asarray(b)
        # <= quarter-cell steps cannot hop over a one-cell obstruction.
        n=max(2,int(np.ceil(np.linalg.norm(a-b)/(self.spacing/4)))+1)
        points=[a+t*(b-a) for t in np.linspace(0,1,n)]
        if not all(self.contains(p) for p in points):return False
        if self.heights is not None:
            cells=np.rint((np.asarray(points)-self.origin)/self.spacing).astype(int)
            height=self.heights[cells[:,1],cells[:,0]]
            if not np.isfinite(height).all() or (np.abs(np.diff(height))>.350001).any():return False
        return True
