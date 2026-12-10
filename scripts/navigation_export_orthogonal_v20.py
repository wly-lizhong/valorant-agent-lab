"""Zero-update provenance-verified orthogonal export of R107 Head-0 ForwardGoalResidual + R115 Head-3 SmoothYawGoalResidual."""
import argparse
import copy
import json
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for n in ('root-v12', 'parent-v16', 'forward-v17', 'yaw-v20', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('root-v12-sha', 'parent-v16-sha', 'forward-v17-sha', 'yaw-v20-sha', 'source-sha'):
        p.add_argument('--' + n, required=True)
    a = p.parse_args()

    if a.output.exists():
        raise ValueError('Isolated fresh export output required')

    import torch
    from valorant_lab.navigation.data import file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.goal_forward_yaw_residual import (
        COMPOSED_VERSION,
        compose_orthogonal_v20,
        validate_goal_forward_yaw_receipt,
    )
    from valorant_lab.navigation.observation import HUD, VERSION as OBS
    from valorant_lab.navigation.state_action_residual import VERSION as STATE_RESIDUAL_VERSION
    from valorant_lab.navigation.training import atomic_json

    if (file_sha(a.root_v12) != a.root_v12_sha or
            file_sha(a.parent_v16) != a.parent_v16_sha or
            file_sha(a.forward_v17) != a.forward_v17_sha or
            file_sha(a.yaw_v20) != a.yaw_v20_sha):
        raise ValueError('Frozen donor checkpoint SHA mismatch')

    start = time.monotonic()
    a.output.mkdir(parents=True, exist_ok=False)
    save = lambda n, v: atomic_json(a.output / n, v)

    try:
        _ = load_direct_policy(a.root_v12, a.root_v12_sha, 'cpu')
        v16_model = load_direct_policy(a.parent_v16, a.parent_v16_sha, 'cpu')
        v17_model = load_direct_policy(a.forward_v17, a.forward_v17_sha, 'cpu')
        v20_model = load_direct_policy(a.yaw_v20, a.yaw_v20_sha, 'cpu')
        v16_saved = torch.load(a.parent_v16, map_location='cpu', weights_only=True)
        v17_saved = torch.load(a.forward_v17, map_location='cpu', weights_only=True)
        v20_saved = torch.load(a.yaw_v20, map_location='cpu', weights_only=True)

        model, sub_receipt = compose_orthogonal_v20(
            v17_model, v17_saved, a.forward_v17_sha,
            v20_model, v20_saved, a.yaw_v20_sha,
            parent_v16_model=v16_model, parent_v16_sha=a.parent_v16_sha,
            root_v12_sha=a.root_v12_sha,
        )

        # Verify exact headwise parity on synthetic inputs before saving
        torch.manual_seed(627321)
        b_sz, t_sz = 2, 4
        rgb = torch.randint(0, 256, (b_sz, t_sz, 3, 160, 320), dtype=torch.uint8)
        mm = torch.randint(0, 256, (b_sz, t_sz, 3, 224, 224), dtype=torch.uint8)
        goals = torch.randn(b_sz, t_sz, 16)
        goals[..., 2] = torch.tensor([0.55, 0.72, 1.15, 5.50])[None] / 25.0
        prev = torch.zeros((b_sz, t_sz, 8), dtype=torch.long)
        prev[..., 3] = 4
        dt = torch.full((b_sz, t_sz, 1), 0.05)
        valid = torch.ones((b_sz, t_sz), dtype=torch.bool)
        labels = torch.tensor([1, 0, 1, 4, 4, 0, 0, 0]).expand(b_sz, t_sz, 8)

        with torch.no_grad():
            x_enc = torch.stack([model.encode(rgb[:, i]) for i in range(t_sz)], dim=1)
            model.train(); v17_model.train(); v20_model.train()
            o_comp = model(x_enc, mm, goals, prev, dt, valid=valid, labels=labels, encoded=True, travel_training=True)
            o_v17 = v17_model(x_enc, mm, goals, prev, dt, valid=valid, labels=labels, encoded=True, travel_training=True)
            o_v20 = v20_model(x_enc, mm, goals, prev, dt, valid=valid, labels=labels, encoded=True, travel_training=True)
        for h in (0, 1, 2):
            if not torch.equal(o_comp.logits[h], o_v17.logits[h]):
                raise ValueError(f'Composed head {h} diverged from R107 forward donor')
        for h in (1, 2, 3):
            if not torch.equal(o_comp.logits[h], o_v20.logits[h]):
                raise ValueError(f'Composed head {h} diverged from R115 yaw donor')
        model.eval()
        save('mechanism.json', dict(
            exact_head012_r107_parity=True,
            exact_head123_r115_parity=True,
            shared_frozen_r101_v16_verified=True,
            optimizer_updates=0,
        ))

        tr_v16 = v16_saved['travel_training']
        travel_receipt = dict(
            mode='nonterminal-expert',
            version=tr_v16['version'],
            supervised_recipe=COMPOSED_VERSION,
            updates=0,
            optimizer_updates=0,
            frozen_parameters_unchanged=True,
            frozen_sha256=sub_receipt['frozen_sha256'],
            parking_parent_verified=True,
            all_parent_tensors_unchanged=True,
            state_action_residual=STATE_RESIDUAL_VERSION,
            backward_initialization=copy.deepcopy(tr_v16['backward_initialization']),
            backward_residual=tr_v16['backward_residual'],
            parent_sha256=a.root_v12_sha,
            source_sha256=a.source_sha,
            goal_forward_yaw_training=sub_receipt,
        )
        validate_goal_forward_yaw_receipt(model, travel_receipt, sub_receipt)

        ckpt_name = 'checkpoint-orthogonal-r107fwd-r115yaw-v20.pt'
        ckpt_path = a.output / ckpt_name
        torch.save(
            dict(
                schema=model.schema,
                architecture=model.architecture,
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                input_channels=model.input_channels,
                observation=OBS,
                hud=HUD,
                seed=v20_saved['seed'],
                updates=0,
                parent_sha256=a.root_v12_sha,
                parent_v16_sha256=a.parent_v16_sha,
                forward_source_v17_sha256=a.forward_v17_sha,
                yaw_source_v20_sha256=a.yaw_v20_sha,
                travel_training=travel_receipt,
            ),
            ckpt_path,
        )
        saved_sha = file_sha(ckpt_path)
        loaded = load_direct_policy(ckpt_path, saved_sha, 'cpu')
        assert all(torch.equal(v.detach().cpu(), loaded.state_dict()[k]) for k, v in model.state_dict().items())

        save('result.json', dict(
            status='complete',
            checkpoint=ckpt_name,
            checkpoint_sha256=saved_sha,
            updates=0,
            optimizer_updates=0,
            receipt=travel_receipt,
            elapsed_seconds=time.monotonic() - start,
        ))
    except BaseException:
        (a.output / 'first-error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
