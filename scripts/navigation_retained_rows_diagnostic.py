"""Fixed zero-update parameter selection; no runtime mixing or expert labels."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('parent','adapted','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('parent-sha','adapted-sha','source-sha'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh diagnostic output required')
    import torch
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.policy import sha256
    from valorant_lab.navigation.travel import restore_retained_forward_rows,frozen_digest
    torch.set_num_threads(4);start=time.monotonic()
    parent=load_direct_policy(a.parent,a.parent_sha,'cpu')
    adapted=load_direct_policy(a.adapted,a.adapted_sha,'cpu')
    model,selection=restore_retained_forward_rows(parent,adapted)
    saved=torch.load(a.adapted,map_location='cpu',weights_only=True)
    provenance=dict(**selection,parent_sha256=a.parent_sha,adapted_sha256=a.adapted_sha,
        source_sha256=a.source_sha,adapted_training_receipt=saved['travel_training'])
    receipt=dict(version=saved['travel_training']['version'],mode='all-expert',
        frozen_parameters_unchanged=True,frozen_sha256=frozen_digest(model),
        parking_parent_verified=True,parent_sha256=a.parent_sha,source_sha256=a.source_sha,
        backward_initialization=saved['travel_training']['backward_initialization'],
        updates=0,raw_expert_presentations=0,diagnostic_derivation=provenance)
    saved.update(model=model.state_dict(),travel_training=receipt,
        diagnostic_only=True,parameter_selection=provenance)
    a.output.mkdir();cp=a.output/'checkpoint-retained-rows-v10.pt';torch.save(saved,cp)
    identity=sha256(cp);loaded=load_direct_policy(cp,identity,'cpu')
    if any(not torch.equal(value,loaded.state_dict()[name]) for name,value in model.state_dict().items()):
        raise ValueError('Diagnostic checkpoint round trip changed parameters')
    if sha256(a.parent)!=a.parent_sha or sha256(a.adapted)!=a.adapted_sha:
        raise ValueError('Source checkpoint changed')
    result=dict(status='complete',optimizer_updates=0,checkpoint=cp.name,checkpoint_sha256=identity,
        receipt=receipt,elapsed_seconds=time.monotonic()-start,not_a_promotion=True)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='receipt'}))


if __name__=='__main__':main()
