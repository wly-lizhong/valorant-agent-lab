"""Audit a finite, TRAIN-only sequence plan and its fixed frame denominators."""
import hashlib,json
from collections import Counter
import numpy as np


def load_plan(path,expected_sha,data,new_ids,masses,max_updates):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:raise ValueError('Frozen sequence plan identity differs')
    spec=json.loads(raw)
    schema=spec.get('schema')
    if schema not in ('navigation-retention-sequence-plan-v1','navigation-retention-sequence-plan-v2','navigation-retention-sequence-plan-v3','navigation-retention-sequence-plan-v4'):
        raise ValueError('Unknown sequence plan')
    new_per_batch=spec.get('new_windows_per_batch') if schema.endswith(('-v3','-v4')) else 1
    if type(new_per_batch) is not int or not 1<=new_per_batch<=(4 if schema.endswith('-v4') else 3):
        raise ValueError('Explicit bounded correction window count required')
    coverage_ids=set()
    if schema.endswith(('-v2','-v3','-v4')):
        declared=spec.get('coverage_episodes',[])
        known={e['id']:i for i,e in enumerate(data.episodes)}
        if not declared or len(set(declared))!=len(declared) or not set(declared)<=known.keys():
            raise ValueError('Explicit unique retained coverage identity required')
        coverage_ids={known[eid] for eid in declared}
        if coverage_ids&new_ids:raise ValueError('New labels cannot substitute retained coverage')
    plan=spec['batches']
    if len(plan)!=max_updates:raise ValueError('Plan length must equal the registered update limit')
    totals=np.zeros((2,2),np.float64);counts=[0,0];covered=Counter()
    for batch in plan:
        if schema.endswith('-v1') and len(batch)!=4:
            raise ValueError('Exactly three retained and one new sequence required')
        if schema.endswith(('-v2','-v3','-v4')) and not new_per_batch+1<=len(batch)<=12:
            raise ValueError('Bounded retained rows and declared correction rows required')
        for row,item in enumerate(batch):
            if len(item)!=3 or any(type(x) is not int for x in item):raise ValueError('Integer sequence coordinates required')
            i,lo,hi=item
            if not 0<=i<len(data.episodes) or data.episodes[i]['split']!='train':raise ValueError('Plan references non-training episode')
            if not 0<=lo<hi<=data.episodes[i]['frames'] or hi-lo>40:raise ValueError('Invalid sequence interval')
            group=int(i in new_ids)
            if group!=int(row>=len(batch)-new_per_batch):raise ValueError('Plan violates retained/new supervision groups')
            mass,ymass=masses[i]
            if not np.isfinite(mass[lo:hi]).all() or mass[lo:hi].sum()<=0:raise ValueError('Empty/nonfinite expert interval')
            totals[group]+=[float(mass[lo:hi].sum()),float(ymass[lo:hi].sum())];counts[group]+=1
            if i in coverage_ids:covered[i,lo,hi]+=1
    if coverage_ids:
        expected=Counter((i,lo,min(lo+40,e['frames']))
            for i,e in enumerate(data.episodes) if i in coverage_ids
            for lo in range(0,e['frames'],40) if masses[i][0][lo:lo+40].sum()>0)
        if covered!=expected:raise ValueError('Retained coverage must contain each supervised window exactly once')
    normalizers=totals/len(plan)
    if not np.isfinite(normalizers).all() or (normalizers<=0).any():raise ValueError('Invalid fixed supervision mass')
    return plan,normalizers.tolist(),dict(schema=spec['schema'],file_sha256=expected_sha,
        updates=len(plan),window_counts=counts,weighted_masses=totals.tolist(),
        coverage_episodes=len(coverage_ids),coverage_windows=sum(covered.values()),
        new_windows_per_batch=new_per_batch,
        batch_sizes=sorted(set(map(len,plan))),
        normalization='total actual weighted expert frames in frozen plan / planned updates; no per-clip renormalization',
        rationale=spec.get('rationale'))
