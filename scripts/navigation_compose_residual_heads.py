"""Compose one standalone v16 checkpoint from verified sibling forward and steering heads."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('steering', 'forward', 'parent', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('steering-sha', 'forward-sha', 'parent-sha', 'source-sha'):
        p.add_argument('--' + n, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Fresh output directory required')

    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.residual_head_composition import compose_headwise_residual

    torch.set_num_threads(4)
    if file_sha(a.parent) != a.parent_sha:
        raise ValueError('Parent checkpoint SHA mismatch')
    steering_model = load_direct_policy(a.steering, a.steering_sha, 'cpu')
    forward_model = load_direct_policy(a.forward, a.forward_sha, 'cpu')
    steering_saved = torch.load(a.steering, map_location='cpu', weights_only=True)
    forward_saved = torch.load(a.forward, map_location='cpu', weights_only=True)

    composed, travel_receipt, composition = compose_headwise_residual(
        steering_model,
        steering_saved,
        a.steering_sha,
        forward_model,
        forward_saved,
        a.forward_sha,
        parent_sha=a.parent_sha,
        source_sha=a.source_sha,
    )

    a.output.mkdir(parents=True, exist_ok=False)
    checkpoint = a.output / 'checkpoint-composed-v16.pt'
    torch.save(
        dict(
            schema=composed.schema,
            architecture=composed.architecture,
            model={k: v.cpu() for k, v in composed.state_dict().items()},
            input_channels=composed.input_channels,
            observation=OBS,
            hud=HUD,
            seed=steering_saved['seed'],
            updates=0,
            parent_sha256=a.parent_sha,
            travel_training=travel_receipt,
            residual_head_composition=composition,
        ),
        checkpoint,
    )
    saved_sha = file_sha(checkpoint)
    loaded = load_direct_policy(checkpoint, saved_sha, 'cpu')
    assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k, v in composed.state_dict().items())
    assert all(
        torch.equal(loaded.state_dict()[k], forward_model.state_dict()[k].cpu())
        for k in loaded.state_dict()
        if k.startswith('state_action_residual.heads.0.')
    )
    assert all(
        torch.equal(loaded.state_dict()[k], steering_model.state_dict()[k].cpu())
        for k in loaded.state_dict()
        if any(k.startswith(f'state_action_residual.heads.{h}.') for h in (1, 2, 3))
    )
    assert file_sha(a.steering) == a.steering_sha and file_sha(a.forward) == a.forward_sha and file_sha(a.parent) == a.parent_sha
    (a.output / 'result.json').write_text(
        json.dumps(
            dict(
                status='complete',
                checkpoint=checkpoint.name,
                checkpoint_sha256=saved_sha,
                optimizer_updates=0,
                composition=composition,
                roundtrip_exact=True,
                sources_unchanged=True,
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
