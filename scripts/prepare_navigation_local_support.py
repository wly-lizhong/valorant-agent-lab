"""Freeze compact support from current approved correction histories only."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('audit','representations','manifest','parent','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--radius-rule',choices=('nearest-center-v1','cluster-cover-v2'),default='nearest-center-v1')
    a=p.parse_args()
    import numpy as np
    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.local_residual import LocalStateActionResidual,VERSION,support_digest,initialize_candidate,support_radius
    from valorant_lab.navigation.parking import PARKING_LOGIT
    from valorant_lab.navigation.reference_retention import base_digest,decode
    torch.set_num_threads(4)
    audit=json.loads(a.audit.read_text())
    if (file_sha(a.representations)!=audit['cache_sha256'] or file_sha(a.manifest)!=audit['manifest_sha256']
            or file_sha(a.parent)!=audit['parent_sha256'] or audit['learning_updates']!=0):
        raise ValueError('Frozen approved histories required')
    manifest=json.loads(a.manifest.read_text())
    if any(e['split']!='train' for e in manifest['episodes']):raise ValueError('TRAIN only support')
    with np.load(a.representations,allow_pickle=False) as z:v={k:z[k] for k in z.files}
    parent=load_direct_policy(a.parent,audit['parent_sha256'],'cpu').requires_grad_(False).eval()
    if base_digest(parent)!=audit['base_sha256']:raise ValueError('Wrong fixed representation')
    ids=[i for i,e in enumerate(manifest['episodes']) if e['id'].startswith(('correction-r56collection-','correction-r84-'))]
    if len(ids)!=4:raise ValueError('Exactly the four currently approved correction trajectories')
    with torch.inference_mode():parked=(parent.parking(torch.tensor(v['goals'][:,2]*25))>=PARKING_LOGIT).numpy()
    eligible=np.isin(v['episode'],ids)&(v['presentations']>0)&~parked
    z=torch.tensor(v['fusion']);labels=torch.tensor(v['label']).long();emb=[];heads=[];stats=[]
    for j in range(4):
        with torch.inference_mode():raw=torch.cat([z,*emb],-1).numpy();emb.append(parent.condition[j](labels[:,j]))
        scale=raw.std(0).clip(.05);normal=raw/scale;centers=[];radii=[];center_rows=[];components=[]
        for episode in ids:
            q=np.flatnonzero(eligible&(v['episode']==episode));points=normal[q]
            if not len(q):raise ValueError('Correction trajectory has no executed active training labels')
            chosen=[0];dist=((points-points[0])**2).mean(1)
            for _ in range(min(16,len(q))-1):
                k=int(dist.argmax())
                if dist[k]<1e-10:break
                chosen.append(k);dist=np.minimum(dist,((points-points[k])**2).mean(1))
            c=points[chosen];dist=np.sqrt(((points[:,None]-c[None])**2).mean(-1));assignment=dist.argmin(1)
            for k,index in enumerate(chosen):
                within=dist[assignment==k,k].max(initial=0.)
                other=np.sqrt(((c-c[k])**2).mean(1));other[k]=np.inf
                neighbour=float(other.min()) if len(c)>1 else 0.
                radius=support_radius(float(within),neighbour,a.radius_rule)
                centers.append(c[k]);radii.append(radius);center_rows.append(int(q[index]))
                components.append(dict(cluster_radius=float(within),next_center=neighbour,radius=radius))
        centers=np.asarray(centers,np.float32);radii=np.asarray(radii,np.float32)
        r=np.sqrt(((normal[:,None]-centers[None])**2).mean(-1))/radii
        basis=np.maximum(1-r,0)**4*(4*r+1);covered=basis.max(1)>1e-6
        old=~np.isin(v['episode'],ids)&~parked
        stats.append(dict(head=j,centers=len(centers),active_correction_frames=int(eligible.sum()),
            correction_covered=float(covered[eligible].mean()),old_active_covered=float(covered[old].mean()),
            radii_min=float(radii.min()),radii_max=float(radii.max()),
            center_rows=center_rows,radius_components=components))
        heads.append(dict(centers=centers.tolist(),radii=radii.tolist(),scale=scale.tolist()))
    module=LocalStateActionResidual([len(h['centers']) for h in heads])
    with torch.no_grad():
        for h,values in zip(module.heads,heads):
            for name in ('centers','radii','scale'):getattr(h,name).copy_(torch.tensor(values[name]))
    support=dict(version=VERSION,split='train',parent_sha256=audit['parent_sha256'],
        manifest_sha256=audit['manifest_sha256'],base_sha256=audit['base_sha256'],
        representations_sha256=audit['cache_sha256'],plan_sha256=audit['plan_sha256'],
        runtime_expert_access=False,buffer_sha256=support_digest(module),heads=heads,
        radius_rule=a.radius_rule,construction='farthest 16/trajectory; RMS standardized features; frozen versioned radius rule; Wendland C2',
        support_source_ids=[manifest['episodes'][i]['id'] for i in ids],statistics=stats)
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/'support.json';path.write_text(json.dumps(support))
    model,transfer=initialize_candidate(parent,627321,path,file_sha(path),
        parent_sha=audit['parent_sha256'],manifest_sha=audit['manifest_sha256'])
    with torch.inference_mode():
        p_logits,p_actions=decode(parent,z[:64]);q_logits,q_actions=decode(model,z[:64])
        if not torch.equal(p_actions,q_actions) or any(not torch.equal(x,y) for x,y in zip(p_logits,q_logits)):
            raise ValueError('Initial local adapter changes parent')
    gate=all(s['correction_covered']>=.95 and s['old_active_covered']<=.5 for s in stats)
    (a.output/'result.json').write_text(json.dumps(dict(status='complete',gate=gate,statistics=stats,
        support_sha256=file_sha(path),transfer=transfer,zero_output_parity=True,learning_updates=0,
        note='Support selection is not action supervision removal; all approved expert labels remain in BC'),indent=2))


if __name__=='__main__':main()
