"""Offline map preparation, deliberately separate from live observations.

Exports a conservative ground-level centre-accessibility grid, not a runtime
truth service. Low obstacles above 20cm are excluded in this first flat-region
scope even though the engine can step onto some of them.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def export(collision, output):
    boxes=np.asarray(json.loads(collision.read_text(encoding='utf-8'))['boxes'],float)
    origin=(-21.,10.); spacing=.1; width,height=101,231
    half=.34; localization=.074; control=.12; cell_guard=spacing/2
    inflation=half+localization+control+cell_guard
    obstacles=boxes[(boxes[:,4]>.2)&(boxes[:,1]<2.0)]
    supports=boxes[(boxes[:,4]>=-.05)&(boxes[:,4]<=.2)]
    rows=[];free_count=0
    for iz in range(height):
        z=origin[1]+iz*spacing;free=[]
        for ix in range(width):
            x=origin[0]+ix*spacing
            blocked=np.any((obstacles[:,0]-inflation<=x)&(obstacles[:,3]+inflation>=x)&
                           (obstacles[:,2]-inflation<=z)&(obstacles[:,5]+inflation>=z))
            if blocked:free.append(False);continue
            supported=True
            for dx in (-half-cell_guard,0,half+cell_guard):
                for dz in (-half-cell_guard,0,half+cell_guard):
                    supported &= bool(np.any((supports[:,0]<=x+dx)&(supports[:,3]>=x+dx)&
                                              (supports[:,2]<=z+dz)&(supports[:,5]>=z+dz)))
            free.append(supported)
        spans=[];start=None
        for ix,ok in enumerate([*free,False]):
            if ok and start is None:start=ix
            if not ok and start is not None:spans.append([start,ix-1]);start=None
        rows.append(spans);free_count+=sum(free)
    result={'schema':'static-navigation-free-grid-v1','layer':'a-ground','origin':origin,
            'spacing':spacing,'width':width,'height':height,'free_rows':rows,
            'source_collision_sha256':hashlib.sha256(collision.read_bytes()).hexdigest(),
            'body_half_width':half,'localization_allowance':localization,'control_allowance':control,
            'cell_guard':cell_guard,'excluded_obstacle_height_above_m':.2,
            'free_cells':free_count,'scope':'A ground only; 0.5m ledges excluded, no other floors/doors/jumps'}
    output.write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
    print(json.dumps({'bytes':output.stat().st_size,'free_cells':free_count,
                      'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collision',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();export(a.collision,a.output)
