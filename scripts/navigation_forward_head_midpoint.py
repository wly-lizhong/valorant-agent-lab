"""Freeze the exact alpha=0.5 forward-head midpoint of two verified identical-steering v16 siblings."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('model-a', 'model-b', 'parent', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('model-a-sha', 'model-b-sha', 'parent-sha', 'source-sha'):
        p.add_argument('--' + n, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Fresh output directory required')

    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.forward_head_continuation import FORWARD_PREFIX, interpolate_forward_siblings
    from valorant_lab.navigation.observation import HUD, VERSION as OBS

    torch.set_num_threads(4)
    if file_sha(a.parent) != a.parent_sha:
        raise ValueError('Parent checkpoint SHA mismatch')
    ma = load_direct_policy(a.model_a, a.model_a_sha, 'cpu')
    mb = load_direct_policy(a.model_b, a.model_b_sha, 'cpu')
    sv_a = torch.load(a.model_a, map_location='cpu', weights_only=True)
    sv_b = torch.load(a.model_b, map_location='cpu', weights_only=True)

    mid, travel_receipt, sub = interpolate_forward_siblings(
        ma, sv_a, a.model_a_sha, mb, sv_b, a.model_b_sha,
        parent_sha=a.parent_sha, source_sha=a.source_sha,
    )

    a.output.mkdir(parents=True, exist_ok=False)
    ckpt = a.output / 'checkpoint-forward-midpoint-v16.pt'
    torch.save(
        dict(
            schema=mid.schema,
            architecture=mid.architecture,
            model={k: v.cpu() for k, v in mid.state_dict().items()},
            input_channels=mid.input_channels,
            observation=OBS,
            hud=HUD,
            seed=sv_a['seed'],
            updates=0,
            parent_sha256=a.parent_sha,
            travel_training=travel_receipt,
            forward_head_midpoint=sub,
        ),
        ckpt,
    )
    saved_sha = file_sha(ckpt)
    loaded = load_direct_policy(ckpt, saved_sha, 'cpu')
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in mid.state_dict().items())
    for k, v in loaded.state_dict().items():
        if k.startswith(FORWARD_PREFIX):
            expected = torch.lerp(ma.state_dict()[k].cpu(), mb.state_dict()[k].cpu(), 0.5)
            assert torch.equal(v, expected)
        else:
            assert torch.equal(v, ma.state_dict()[k].cpu()) and torch.equal(v, mb.state_dict()[k].cpu())
    assert file_sha(a.model_a) == a.model_a_sha and file_sha(a.model_b) == a.model_b_sha and file_sha(a.parent) == a.parent_sha
    (a.output / 'result.json').write_text(
        json.dumps(
            dict(
                status='complete',
                checkpoint=ckpt.name,
                checkpoint_sha256=saved_sha,
                optimizer_updates=0,
                midpoint=sub,
                roundtrip_exact=True,
                sources_unchanged=True,
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
