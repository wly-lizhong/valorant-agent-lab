"""Freeze one half-delta candidate. No optimizer, runtime blending or rules."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('parent','adapted','output'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('parent-sha','adapted-sha','source-sha'):p.add_argument('--'+n,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output required')
    import torch
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.travel import interpolate_candidate,frozen_digest,VERSION
    from valorant_lab.navigation.observation import VERSION as OBS,HUD
    from valorant_lab.navigation.data import file_sha
    torch.set_num_threads(4)
    parent=load_direct_policy(a.parent,a.parent_sha,'cpu')
    adapted=load_direct_policy(a.adapted,a.adapted_sha,'cpu')
    lineage=torch.load(a.adapted,map_location='cpu',weights_only=True)
    if lineage.get('parent_sha256')!=a.parent_sha or not isinstance(lineage.get('updates'),int):
        raise ValueError('Adapted model must identify this exact direct parent and update count')
    inherited_updates=lineage['updates'];del lineage
    model=interpolate_candidate(parent,adapted,.5)
    receipt=dict(mode='all-expert',version=VERSION,frozen_parameters_unchanged=True,
        frozen_sha256=frozen_digest(model),parking_parent_verified=True,
        parent_sha256=a.parent_sha,source_sha256=a.source_sha,optimizer_updates=0)
    provenance=dict(schema='navigation-parameter-interpolation-v1',alpha=.5,
        parent_sha256=a.parent_sha,adapted_sha256=a.adapted_sha,optimizer_updates=0,
        inherited_adapted_updates=inherited_updates,selection='one preregistered half-delta; no sweep',
        limitation='parameter diagnostic; no causal attribution to training data')
    a.output.mkdir()
    checkpoint=a.output/'checkpoint-half-delta-v7.pt'
    torch.save(dict(schema=model.schema,architecture=model.architecture,
        model={k:v.cpu() for k,v in model.state_dict().items()},input_channels=model.input_channels,
        observation=OBS,hud=HUD,seed=627321,updates=0,travel_training=receipt,
        interpolation=provenance),checkpoint)
    saved_sha=file_sha(checkpoint);loaded=load_direct_policy(checkpoint,saved_sha,'cpu')
    assert all(torch.equal(v.cpu(),loaded.state_dict()[k]) for k,v in model.state_dict().items())
    assert file_sha(a.parent)==a.parent_sha and file_sha(a.adapted)==a.adapted_sha
    (a.output/'result.json').write_text(json.dumps(dict(status='complete',checkpoint=checkpoint.name,
        checkpoint_sha256=saved_sha,provenance=provenance,roundtrip_exact=True,sources_unchanged=True),indent=2))


if __name__=='__main__':main()
