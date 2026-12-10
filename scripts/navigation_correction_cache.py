"""Extend a verified frozen RGB cache through explicit correction ancestry."""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('root','manifest','parent','cache','cache-source','admission','output'):
        p.add_argument('--'+n,type=Path,required=True)
    for n in ('parent-sha','admission-sha'):p.add_argument('--'+n,required=True)
    p.add_argument('--seconds',type=int,default=240)
    a=p.parse_args()
    if a.output.exists() or not 1<=a.seconds<=300:raise ValueError('Fresh bounded cache output required')
    import torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import extend_features,atomic_json
    if not torch.cuda.is_available():raise RuntimeError('Cloud CUDA required')
    torch.set_num_threads(4);start=time.monotonic();data=NavigationDataset(a.manifest,cache_mib=0)
    _,receipt=verify_correction_admission(data,a.admission,a.admission_sha)
    spec=json.loads(a.admission.read_text());cache=a.cache;source=a.cache_source
    cached=json.loads((cache/'identity.json').read_text())['manifest_sha256']
    matches=[i for i,r in enumerate(spec['ancestry']) if r['sha256']==cached]
    if len(matches)!=1 or matches[0]>=len(spec['ancestry'])-1:
        raise ValueError('Cache must identify a strict ancestor')
    model=load_direct_policy(a.parent,a.parent_sha,'cuda');model.requires_grad_(False)
    a.output.mkdir();stages=[]
    old=NavigationDataset(Path(spec['ancestry'][matches[0]]['path']),cache_mib=0)
    for i,link in enumerate(spec['ancestry'][matches[0]+1:],start=matches[0]+1):
        current=NavigationDataset(Path(link['path']),cache_mib=0);out=a.output/('step-'+str(i))
        features=extend_features(model,current,cache,old,source,a.root,out,'cuda',start+a.seconds)
        identity=json.loads((out/'identity.json').read_text());del features
        stages.append(dict(manifest_sha256=link['sha256'],reused_rows=identity['reused_rows'],
                           rows=len(identity['rows']),identity_sha256=file_sha(out/'identity.json')))
        old=current;cache=out;source=a.root
    if file_sha(a.parent)!=a.parent_sha:raise ValueError('Read-only parent changed')
    atomic_json(a.output/'result.json',dict(status='complete',cache=str(cache),
        cache_identity_sha256=file_sha(cache/'identity.json'),admission=receipt,
        stages=stages,seconds=time.monotonic()-start,optimizer_updates=0))


if __name__=='__main__':main()
