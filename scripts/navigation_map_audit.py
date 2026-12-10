"""Offline map preparation ONLY. Never imported by runtime policy/planner.

Collision clearances are conservative box-footprint checks, complemented by
actual keyboard traversal. Does not turn untraversed edges into verified edges.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np


def audit(graph_path,collision_path,output):
    graph=json.loads(graph_path.read_text(encoding='utf-8'))
    boxes=np.asarray(json.loads(collision_path.read_text(encoding='utf-8'))['boxes'],float)
    # The actual engine steps onto solids <= .7m. They are terrain/support, not
    # impassable walls. Still enumerate their heights; do not call them flat.
    wall=boxes[(boxes[:,4]>.7)&(boxes[:,1]<1.8)]
    low_steps=boxes[(boxes[:,4]>.05)&(boxes[:,4]<=.7)]
    floor=boxes[(boxes[:,4]<=.05)&(boxes[:,4]>=-.05)]
    rows=[]
    for edge in graph['edges']:
        a=np.asarray(graph['nodes'][edge['a']]['point'])[[0,2]];b=np.asarray(graph['nodes'][edge['b']]['point'])[[0,2]]
        distances=[];support=[];heights=[]
        for t in np.linspace(0,1,int(np.ceil(np.linalg.norm(a-b)/.05))+1):
            p=a+t*(b-a)
            # L-infinity distance to rectangle, then subtract .34m player half-width.
            dx=np.maximum(np.maximum(wall[:,0]-p[0],p[0]-wall[:,3]),0)
            dz=np.maximum(np.maximum(wall[:,2]-p[1],p[1]-wall[:,5]),0)
            distances.append(float(np.maximum(dx,dz).min()-.34))
            support.append(bool(np.any((floor[:,0]<=p[0])&(floor[:,3]>=p[0])&(floor[:,2]<=p[1])&(floor[:,5]>=p[1]))))
            touched=low_steps[(low_steps[:,0]-.34<=p[0])&(low_steps[:,3]+.34>=p[0])&(low_steps[:,2]-.34<=p[1])&(low_steps[:,5]+.34>=p[1])]
            heights.extend(touched[:,4].tolist())
        rows.append({'edge':[edge['a'],edge['b']],'samples':len(distances),'min_body_clearance_m':min(distances),
            'center_floor_supported':all(support),'attach_radius':edge['attach_radius'],
            'low_step_heights_m':sorted(set(heights)),
            'localization_max_m':.074,'remaining_after_attach_and_location_m':min(distances)-edge['attach_radius']-.074})
    result={'kind':'offline_static_geometry_audit','collision_sha256':hashlib.sha256(collision_path.read_bytes()).hexdigest(),
        'graph_sha256':hashlib.sha256(graph_path.read_bytes()).hexdigest(),'player_half_width_m':.34,'player_height_m':1.8,
        'sample_spacing_m':.05,'rows':rows,'note':'Static raw collision boxes; <=.7m steppable terrain separate from walls; actual traversal and visible floor ambiguity remain independent gates.'}
    output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('graph','collision','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();audit(a.graph,a.collision,a.output)
