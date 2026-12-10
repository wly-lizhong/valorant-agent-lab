"""Export and verify zero-update v19 policy with autoregressive non-cruise steering residual."""
import argparse
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('root-v12', 'parent-v17', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('root-v12-sha', 'parent-v17-sha', 'source-sha', 'manifest-sha'):
        p.add_argument('--' + n, required=True)
    a = p.parse_args()

    if a.output.exists():
        raise ValueError('Isolated fresh output required')

    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.non_cruise_steering import export_v19_from_v17
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.training import atomic_json

    if file_sha(a.root_v12) != a.root_v12_sha or file_sha(a.parent_v17) != a.parent_v17_sha:
        raise ValueError('Frozen input checkpoint SHA mismatch')

    start = time.monotonic()
    a.output.mkdir(parents=True, exist_ok=False)
    try:
        v12_model = load_direct_policy(a.root_v12, a.root_v12_sha, 'cpu')
        v17_model = load_direct_policy(a.parent_v17, a.parent_v17_sha, 'cpu')
        v17_saved = torch.load(a.parent_v17, map_location='cpu', weights_only=True)

        v19_model, travel_receipt, sub_receipt = export_v19_from_v17(
            v17_model, v17_saved, a.parent_v17_sha,
            root_v12_model=v12_model, root_v12_sha=a.root_v12_sha, source_sha=a.source_sha,
        )

        ckpt_name = 'checkpoint-non-cruise-v19.pt'
        ckpt_path = a.output / ckpt_name
        torch.save(
            dict(
                schema=v19_model.schema,
                architecture=v19_model.architecture,
                model={k: v.detach().cpu() for k, v in v19_model.state_dict().items()},
                input_channels=v19_model.input_channels,
                observation=OBS,
                hud=HUD,
                seed=v17_saved['seed'],
                updates=0,
                parent_sha256=a.root_v12_sha,
                parent_v17_sha256=a.parent_v17_sha,
                data_sha256=a.manifest_sha,
                travel_training=travel_receipt,
            ),
            ckpt_path,
        )
        saved_sha = file_sha(ckpt_path)
        loaded = load_direct_policy(ckpt_path, saved_sha, 'cpu')
        assert all(torch.equal(v.detach().cpu(), loaded.state_dict()[k]) for k, v in v17_model.state_dict().items())

        atomic_json(a.output / 'result.json', dict(
            status='complete',
            checkpoint=ckpt_name,
            checkpoint_sha256=saved_sha,
            optimizer_updates=0,
            receipt=travel_receipt,
            sub_receipt=sub_receipt,
            elapsed_seconds=time.monotonic() - start,
        ))
    except BaseException:
        (a.output / 'first-error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
