"""Offline A/B ground connectivity audit. Never approves a route or changes maps.

Conservative unique floor support, body/head clearance and bounded step changes.
Ambiguous stacked floors are rejected, not selected from live player height.
"""
import argparse,heapq,json,time,hashlib
from pathlib import Path
import numpy as np
import cv2


def main():
    p=argparse.ArgumentParser()
    for n in ('collision','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    boxes=np.asarray(json.loads(a.collision.read_text())['boxes'],np.float32)
    origin=np.array([-66.,-17.]);spacing=.2;shape=(391,406)
    high=np.full(shape,-np.inf,np.float32);low=np.full(shape,np.inf,np.float32)
    def area(b,margin=0):
        left,top=np.maximum(np.ceil((b[[0,2]]-margin-origin)/spacing).astype(int),0)
        right,bottom=np.minimum(np.floor((b[[3,5]]+margin-origin)/spacing).astype(int),[shape[1]-1,shape[0]-1])
        return (slice(top,bottom+1),slice(left,right+1)) if left<=right and top<=bottom else None
    for b in boxes[(boxes[:,4]>=-3.1)&(boxes[:,4]<=1.3)]:
        s=area(b)
        if s is not None:high[s]=np.maximum(high[s],b[4]);low[s]=np.minimum(low[s],b[4])
    finite=np.isfinite(high);ambiguous=finite&(high-low>1.8)
    # Full footprint support, excluding large local drops and stacked surfaces.
    radius=3;kernel=np.ones((radius*2+1,)*2,np.uint8)
    supported=cv2.erode((finite&~ambiguous).astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    heights=np.where(finite,high,-99).astype(np.float32)
    spread=cv2.dilate(heights,kernel)-cv2.erode(heights,kernel)
    free=supported&(spread<=.7);clearance=.34+.074+.12+spacing/2
    # Allow measured upstream step height; a head-height wall still blocks.
    for b in boxes:
        s=area(b,clearance)
        if s is not None:free[s]&=~((b[4]>heights[s]+.7)&(b[1]<heights[s]+1.8))
        if time.monotonic()-start>150:raise TimeoutError('Static survey budget')
    def cell(xz):return tuple(np.rint((np.array(xz)-origin)/spacing).astype(int)[::-1])
    def position(c):return [float(origin[0]+c[1]*spacing),float(heights[c]),float(origin[1]+c[0]*spacing)]
    available=np.argwhere(free)
    def nearest(xz):
        distances=np.linalg.norm(origin+available[:,::-1]*spacing-np.array(xz),axis=1)
        i=int(distances.argmin());return tuple(available[i]),float(distances[i])
    source,distance=nearest([-17.8,30.5]);assert distance<1
    cost={source:0.};parents={};queue=[(0.,source)]
    while queue:
        d,cur=heapq.heappop(queue)
        if d!=cost[cur]:continue
        for dz,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)):
            nxt=(cur[0]+dz,cur[1]+dx)
            if not (0<=nxt[0]<shape[0] and 0<=nxt[1]<shape[1]) or not free[nxt]:continue
            if dz and dx and not(free[cur[0],nxt[1]] and free[nxt[0],cur[1]]):continue
            rise=abs(float(heights[cur]-heights[nxt]))
            if rise>.35:continue
            value=d+float(np.hypot(dx,dz))*spacing+rise
            if value<cost.get(nxt,float('inf')):cost[nxt]=value;parents[nxt]=cur;heapq.heappush(queue,(value,nxt))
        if time.monotonic()-start>150:raise TimeoutError('Ground connectivity budget')
    results=[]
    for name,xz in [('b_main',[-56.05172,28.58668]),('b_site',[-48.89117,13.67467]),('a_site',[1.6,2.1])]:
        c,d=nearest(xz);row={'target':name,'candidate':position(c),'anchor_offset_metres':d,'reachable':c in cost,'engine_approved':False}
        if c in cost:
            chain=[c]
            while chain[-1]!=source:chain.append(parents[chain[-1]])
            chain.reverse();row['cost']=cost[c];row['path']=[position(v) for v in chain]
        results.append(row)
    np.savez_compressed(a.output/'static-survey.npz',free=free,heights=heights,ambiguous=ambiguous,origin=origin,spacing=spacing)
    result={'status':'complete','source_collision_sha256':hashlib.sha256(a.collision.read_bytes()).hexdigest(),
      'free_cells':int(free.sum()),'a_reachable_cells':len(cost),'ambiguous_cells':int(ambiguous.sum()),
      'results':results,'seconds':time.monotonic()-start,'max_seconds':150,'learning_updates':0,
      'qualification':False,'scope':'conservative offline unique-ground audit, no live truth controller'}
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'results':[{k:v for k,v in row.items() if k!='path'} for row in results]}))


if __name__=='__main__':main()
