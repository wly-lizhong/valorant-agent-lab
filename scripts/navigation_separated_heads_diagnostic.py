"""Build one frozen diagnostic from two already trained, matched sources."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('locomotion','downstream','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('locomotion-sha','downstream-sha','source-sha'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output required')
    import torch
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.head_selection import combine_locomotion_and_downstream
    from valorant_lab.navigation.policy import sha256
    from valorant_lab.navigation.travel import frozen_digest
    torch.set_num_threads(4);start=time.monotonic()
    left=load_direct_policy(a.locomotion,a.locomotion_sha,'cpu')
    right=load_direct_policy(a.downstream,a.downstream_sha,'cpu')
    old_left=torch.load(a.locomotion,map_location='cpu',weights_only=True)
    old_right=torch.load(a.downstream,map_location='cpu',weights_only=True)
    for key in ('data_sha256','parent_sha256','observation','hud','input_channels'):
        if old_left[key]!=old_right[key]:raise ValueError('Source provenance mismatch: '+key)
    for key in ('manifest_sha256','parent_sha256','batch_plan_sha256','backward_initialization'):
        if old_left['travel_training'][key]!=old_right['travel_training'][key]:
            raise ValueError('Training ancestry mismatch: '+key)
    model,selection=combine_locomotion_and_downstream(left,right)
    provenance=dict(**selection,locomotion_sha256=a.locomotion_sha,downstream_sha256=a.downstream_sha,
        source_sha256=a.source_sha,source_receipts=dict(locomotion=old_left['travel_training'],downstream=old_right['travel_training']))
    receipt=dict(version=old_right['travel_training']['version'],mode='all-expert',
        frozen_parameters_unchanged=True,frozen_sha256=frozen_digest(model),parking_parent_verified=True,
        parent_sha256=old_right['parent_sha256'],manifest_sha256=old_right['data_sha256'],
        source_sha256=a.source_sha,backward_initialization=old_right['travel_training']['backward_initialization'],
        updates=0,raw_expert_presentations=0,diagnostic_derivation=provenance)
    # Deliberately do not inherit either optimizer or pretend its steps occurred
    # in this derived model. v10 is the unchanged architecture/action contract.
    saved={k:old_right[k] for k in ('observation','hud','input_channels','seed','data_sha256','parent_sha256')}
    saved.update(schema=model.schema,architecture=model.architecture,model=model.state_dict(),
        updates=0,travel_training=receipt,diagnostic_only=True,parameter_selection=provenance)
    a.output.mkdir();cp=a.output/'checkpoint-separated-heads-v10.pt';torch.save(saved,cp)
    identity=sha256(cp);loaded=load_direct_policy(cp,identity,'cpu')
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
    assert sha256(a.locomotion)==a.locomotion_sha and sha256(a.downstream)==a.downstream_sha
    result=dict(status='complete',optimizer_updates=0,checkpoint=cp.name,checkpoint_sha256=identity,
        receipt=receipt,elapsed_seconds=time.monotonic()-start,not_a_promotion=True)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='receipt'}))


if __name__=='__main__':main()
