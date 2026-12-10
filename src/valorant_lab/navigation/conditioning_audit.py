"""Necessary conditions for constant logit shifts; diagnostic, no policy."""
import numpy as np


def constant_shift_intervals(logits,labels,identities,margin=1e-4):
    values=np.asarray(logits,dtype=np.float64);labels=np.asarray(labels)
    if (values.ndim!=2 or len(values)==0 or labels.shape!=(len(values),) or
            len(identities)!=len(values) or not np.isfinite(values).all() or
            labels.dtype.kind not in 'iu' or np.any(labels<0) or np.any(labels>=values.shape[1]) or
            not 0<margin<=.01):raise ValueError('Finite aligned classification audit required')
    pairs=[];classes=sorted(set(labels.tolist()))
    for offset,u in enumerate(classes):
        for v in classes[offset+1:]:
            left=np.flatnonzero(labels==u);right=np.flatnonzero(labels==v)
            difference=values[:,v]-values[:,u]
            li=int(left[np.argmax(difference[left])]);ri=int(right[np.argmin(difference[right])])
            lower=float(difference[li]+margin);upper=float(difference[ri]-margin)
            pairs.append(dict(classes=[int(u),int(v)],meaning='shift_u minus shift_v',
                lower=lower,upper=upper,conflict=bool(lower>upper),
                lower_source=identities[li],upper_source=identities[ri]))
    return dict(pairs=pairs,conflicting_pairs=sum(p['conflict'] for p in pairs),
        all_pairwise_necessary_conditions_hold=not any(p['conflict'] for p in pairs),
        limitation='Passing is not sufficient for the shared 8D embedding or generalization; a conflict disproves exact fit by any constant class shift.')
