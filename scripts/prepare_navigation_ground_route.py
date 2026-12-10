"""Turn a conservative static survey into UNAPPROVED A/B corridor candidates.

Offline geometry only. A static surface lookup is not live player height and
cannot resolve overlapping floors. Those cells stay excluded. Actual keyboard
traversal, including both directions on steps, is required before approval.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from valorant_lab.navigation.planning import StaticAccessibility


def contact_surface_height(boxes,point,half_width=.29,max_step=.7):
    """OFFLINE setup/diagnostic label for the existing AABB body footprint.

    Source Collision.Ground uses PlayerRadius-.05 = .29, whereas horizontal
    collision/clearance uses .34. Do not conflate these two footprints.
    A centre-only terrain sample misses a step touched by the support corner.
    This function is never called by localization or a runtime controller.
    """
    x,y,z=point;boxes=np.asarray(boxes)
    mask=((boxes[:,0]<x+half_width)&(boxes[:,3]>x-half_width)
          &(boxes[:,2]<z+half_width)&(boxes[:,5]>z-half_width)
          &(boxes[:,4]>=y-.350001)&(boxes[:,4]<=y+max_step+.000001))
    if not mask.any():raise ValueError('No static support under the body footprint')
    return float(boxes[mask,4].max())


def main():
    p=argparse.ArgumentParser()
    for name in ('survey','root','collision'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();report=json.loads((a.survey/'result.json').read_text())
    assert report['status']=='complete' and not report['qualification']
    row=next(x for x in report['results'] if x['target']=='b_main');assert row['reachable']
    with np.load(a.survey/'static-survey.npz',allow_pickle=False) as f:
        free=f['free'];heights=f['heights'];origin=f['origin'];spacing=float(f['spacing']);ambiguous=f['ambiguous']
        assert not (free&f['ambiguous']).any()
    spans=[]
    for line in free:
        changes=np.diff(np.r_[False,line,False].astype(int));spans.append([[int(l),int(r-1)] for l,r in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))])
    static={'schema':'static-navigation-free-grid-v1','origin':origin.tolist(),'spacing':spacing,
        'height':free.shape[0],'width':free.shape[1],'free_rows':spans,
        'surface_heights':np.round(heights,3).tolist(),'source_collision_sha256':report['source_collision_sha256'],
        'scope':'offline unique ground only; stacked floors excluded; no runtime height input'}
    target=a.root/'configs/navigation_static_lotus_ab_v1.json';target.write_text(json.dumps(static,separators=(',',':')))
    # Localization validity is body + localization + raster safety, not the
    # EXTRA reserved tracking margin used by centre-line planning. Rejecting
    # that safe margin as an unknown floor would freeze a real movable player.
    import cv2
    raw=a.collision.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=report['source_collision_sha256']:raise ValueError('Collision identity differs')
    kernel=np.ones((7,7),np.uint8)
    visible=cv2.erode(((heights>-90)&~ambiguous).astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    visible&=(cv2.dilate(heights,kernel)-cv2.erode(heights,kernel))<=.7
    margin=.34+.074+spacing/2
    for box in np.asarray(json.loads(raw)['boxes'],np.float32):
        l,t=np.maximum(np.ceil((box[[0,2]]-margin-origin)/spacing).astype(int),0)
        r,b=np.minimum(np.floor((box[[3,5]]+margin-origin)/spacing).astype(int),[free.shape[1]-1,free.shape[0]-1])
        if l<=r and t<=b:
            sl=np.s_[t:b+1,l:r+1];visible[sl]&=~((box[4]>heights[sl]+.7)&(box[1]<heights[sl]+1.8))
    visible_rows=[]
    for line in visible:
        changes=np.diff(np.r_[False,line,False].astype(int));visible_rows.append([[int(l),int(r-1)] for l,r in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))])
    vp=a.root/'configs/navigation_visible_lotus_ab_v1.json'
    vp.write_text(json.dumps({**static,'free_rows':visible_rows},separators=(',',':')))
    grid=StaticAccessibility(static);path=np.asarray(row['path']);chosen=[0];i=0
    while i<len(path)-1:
        possible=[j for j in range(i+1,len(path)) if np.linalg.norm(path[j,[0,2]]-path[i,[0,2]])<=6
                  and grid.segment_clear(path[i,[0,2]],path[j,[0,2]])]
        if not possible:raise ValueError('Survey itself has an untraversable static transition')
        i=max(possible);chosen.append(i)
    graph=json.loads((a.root/'configs/navigation_graph_lotus_a_v3.json').read_text())
    graph.update(version='lotus-ab-ground-v4',layer='lotus-unique-ground',status='engineering_unqualified',nodes={},edges=[])
    graph.pop('qualification',None)
    # A new corridor has no inherited operation evidence. The A-only template's
    # qualification cannot certify the different A-to-B edges.
    graph.pop('evidence',None)
    graph['runtime_qualified']=False
    graph['visible_region']={'file':vp.name,'sha256':hashlib.sha256(vp.read_bytes()).hexdigest()}
    graph['static_accessibility']={'file':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    names=[]
    for k,index in enumerate(chosen):
        name='a_root' if k==0 else 'b_main' if k==len(chosen)-1 else 'ab_'+str(k)
        names.append(name);graph['nodes'][name]={'name':'A 根部' if k==0 else 'B 主道' if k==len(chosen)-1 else name,
            'point':path[index].tolist(),'target':k in (0,len(chosen)-1)}
    for left,right in zip(names,names[1:]):
        graph['edges'].append({'a':left,'b':right,'bidirectional':True,'attach_radius':.8,'verified':False,
            'evidence':'static candidate only; actual controls not yet qualified'})
    graph['scope']='A to B main unique-ground engineering candidate; not B site or C; not arbitrary-floor localization'
    gp=a.root/'configs/navigation_graph_lotus_ab_v4.json';gp.write_text(json.dumps(graph,indent=2,ensure_ascii=False))
    tasks=[]
    for goal in ('a_root','b_main'):
        start=graph['nodes']['b_main' if goal=='a_root' else 'a_root']['point']
        for k,yaw in enumerate([0,93,-91,173]):
            tasks.append({'id':f'ab-engineering-{goal}-{k}','split':'dev','seed':627000+len(tasks),
                'start':start,'yaw':yaw,'goal':goal,'max_sim_seconds':60,'family':'cross-region'})
    panel=a.root/'configs/navigation_ab_engineering8.json';panel.write_text(json.dumps({'schema':'navigation-tasks-v1','tasks':tasks},indent=2))
    print(json.dumps({'nodes':len(names),'edges':len(graph['edges']),'graph_sha256':hashlib.sha256(gp.read_bytes()).hexdigest(),'tasks':len(tasks),'approved':False}))


if __name__=='__main__':main()
