"""Offline coverage distances; nearest public geometry is not identical vision."""
import argparse,json,math,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--conditions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh coverage audit required')
    from valorant_lab.navigation.data import file_sha
    start=time.monotonic();m=json.loads(a.manifest.read_text());features=[];actions=[];groups=[];episode_ids=[]
    if any(e['split']!='train' for e in m['episodes']):raise ValueError('Train-only label inventory')
    for e in m['episodes']:
        path=(a.manifest.parent/e['file']).resolve()
        if not path.is_relative_to(a.manifest.parent.resolve()) or file_sha(path)!=e['sha256']:raise ValueError('Train identity mismatch')
        with np.load(path,allow_pickle=False) as f:
            mask=f['expert']&f['valid']
            if (f['expert']&(f['phase']!=2)).any():raise ValueError('Nonexpert context mislabeled')
            features.append(f['goals'][mask]);actions.append(f['actions'][mask])
            groups.extend([e['group_id']]*int(mask.sum()));episode_ids.extend([e['id']]*int(mask.sum()))
    f=np.concatenate(features);act=np.concatenate(actions);rows=[]
    for name in ('dev-001','dev-002','dev-005','dev-010','dev-013'):
        source=a.conditions/name/'conditions.json';v=json.loads(source.read_text())
        query=next(x for x in v['probe'] if 'first_noop' in x['triggers']);q=np.array(query['public_features'])
        position=np.linalg.norm((f[:,5:7]-q[5:7])*50,axis=1)
        goal=np.linalg.norm((f[:,7:9]-q[7:9])*50,axis=1)
        heading=np.arctan2(f[:,9],f[:,10])-math.atan2(q[9],q[10]);heading=np.abs((heading+math.pi)%(2*math.pi)-math.pi)*180/math.pi
        score=position**2+goal**2+(heading/15)**2;nearest=np.argsort(score)[:5]
        r=dict(id=name,frame=query['frame'],public_features=q.tolist(),source_sha256=file_sha(source),
            diagnostic_only=True,train_eligible=False,neighborhoods=[],nearest=[])
        for metres,degrees in ((1.,15.),(3.,30.)):
            idx=np.flatnonzero((position<=metres)&(goal<=metres)&(heading<=degrees))
            r['neighborhoods'].append(dict(self_and_goal_max_metres=metres,heading_max_degrees=degrees,
                expert_frames=len(idx),source_groups=len({groups[i] for i in idx}),episodes=len({episode_ids[i] for i in idx}),
                forward_counts=np.bincount(act[idx,0],minlength=3).tolist(),yaw_counts=np.bincount(act[idx,3],minlength=9).tolist()))
        for i in nearest:r['nearest'].append(dict(episode=episode_ids[i],group=groups[i],self_error_metres=float(position[i]),
            target_error_metres=float(goal[i]),heading_error_degrees=float(heading[i]),action=act[i].tolist()))
        rows.append(r)
    a.output.mkdir();result=dict(status='complete',manifest_sha256=file_sha(a.manifest),train_frames=len(f),
        rows=rows,learning_updates=0,elapsed_seconds=time.monotonic()-start,
        limitation='public geometry only; thresholds diagnostic, not perception/causal-memory equivalence or admission gates')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
