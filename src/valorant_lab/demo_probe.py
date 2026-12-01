"""Read-only per-demonstration checks, with an explicitly diagnostic rehearsal ablation.

Only recorded RGB histories enter the policy. Labels, seeds and scenario names
are used to group the report, never as policy inputs or generated corrections.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
from .bc_diagnostics import comparison_report, episode_fingerprint, require_legacy_diagnostic_episodes
from .dataset import load_episodes, write_json, sha256
from .scenario import action_sizes, load_scenario, noop, require_contract


def behavior_metrics(target, probabilities, config):
    result = comparison_report(target, probabilities, action_sizes(config), int(noop(config)[3]))
    predicted = np.column_stack([p.argmax(1) for p in probabilities])
    groups = {}
    for head, name in ((3, 'yaw'), (4, 'pitch')):
        bins = np.asarray(config[name + '_bins'])
        wanted, emitted = np.sign(bins[target[:, head]]), np.sign(bins[predicted[:, head]])
        for sign, label in ((-1, 'negative'), (1, 'positive')):
            mask = wanted == sign
            groups[name + '_' + label] = {'samples': int(mask.sum()),
                'correct_direction': int((emitted[mask] == sign).sum()),
                'mean_correct_direction_probability': float(probabilities[head][mask][:, np.sign(bins) == sign].sum(1).mean()) if mask.any() else None}
    moving = np.any(target[:, :2] != 0, axis=1)
    groups['movement'] = {'samples': int(moving.sum()),
        'correct_axes': int(np.all(predicted[moving, :2] == target[moving, :2], axis=1).sum())}
    fires = np.flatnonzero(target[:, 6])
    mask = moving & (np.arange(len(target)) > fires[-1]) if len(fires) else np.zeros(len(target), bool)
    groups['movement_after_last_demonstrated_fire'] = {'samples': int(mask.sum()),
        'correct_axes': int(np.all(predicted[mask, :2] == target[mask, :2], axis=1).sum()),
        'note': 'Label-defined offline phase; not evidence of a kill or online continuation.'}
    result['behaviors'] = groups
    return result


def inspect(model, dataset, episodes, config, batch_size):
    require_legacy_diagnostic_episodes(episodes)
    import torch
    rows, offset = [], 0
    was_training = model.policy.training
    model.policy.set_training_mode(False)
    try:
        with torch.no_grad():
            for path, meta in episodes:
                probabilities = [[] for _ in range(8)]
                actions = []
                for start in range(offset, offset + meta['steps'], batch_size):
                    indices = np.arange(start, min(start + batch_size, offset + meta['steps']))
                    images, target = dataset.batch(indices)
                    distribution = model.policy.get_distribution(images.to(model.device))
                    actions.append(target.cpu().numpy())
                    for head, categorical in enumerate(distribution.distribution):
                        probabilities[head].append(categorical.probs.cpu().numpy())
                rows.append({'episode_id': meta['episode_id'], 'seed': meta['engine_seed'],
                    'split': meta['split'], 'scenario': meta['scenario']['id'],
                    **behavior_metrics(np.concatenate(actions), [np.concatenate(p) for p in probabilities], config)})
                offset += meta['steps']
    finally:
        model.policy.set_training_mode(was_training)
    return rows


def run(args):
    import torch
    from stable_baselines3 import PPO
    from .bc_data import CachedDemonstrations
    from .learning import OfflineSpaces, initialize_ppo_from_bc, metadata, save_model
    from .online_learning import RehearsalPPO
    if (not 1 <= args.batch_size <= 512 or not 1 <= args.cpu_threads <= 16
            or args.rehearsal_updates not in (0, 128, 512) or not 0 <= args.seed < 100000):
        raise ValueError('Use bounded batches/threads, train seeds and 0/128/512 diagnostic updates')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Preserve previous evidence; choose a fresh output directory')
    config = load_scenario(args.scenario)
    meta = require_contract(args.model, config)
    episodes = [e for e in load_episodes(args.data, config) if e[1]['split'] == 'train']
    require_legacy_diagnostic_episodes(episodes)
    if not episodes:
        raise ValueError('Accepted training demonstrations are required')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    dataset = CachedDemonstrations(episodes, 'cpu')
    model = PPO.load(args.model, device=args.device)
    result = {'schema': 'valorant-demo-probe-v1', 'model_sha256': sha256(Path(args.model)),
        'model_metadata_sha256': sha256(Path(args.model).with_suffix('.json')),
        'data': episode_fingerprint(episodes), 'split': 'train', 'final_test_used': False,
        'before': inspect(model, dataset, episodes, config, args.batch_size),
        'source': {name: sha256(Path(__file__).with_name(name)) for name in
            ('demo_probe.py', 'bc_diagnostics.py', 'bc_data.py', 'online_learning.py', 'learning.py')},
        'note': 'Training-set association only, not generalization or gameplay success.'}
    write_json(output / 'report.json', result)
    if args.rehearsal_updates:
        del model
        model = initialize_ppo_from_bc(OfflineSpaces(config), args.model, algorithm_class=RehearsalPPO,
            n_steps=2, batch_size=2, learning_rate=1e-5, seed=args.seed, device=args.device, verbose=0)
        model.configure_rehearsal(episodes, config, updates=16, batch_size=256, seed=args.seed)
        for _ in range(args.rehearsal_updates // 16):
            model._rehearse()
        result['after_rehearsal_only'] = inspect(model, dataset, episodes, config, args.batch_size)
        result['ablation'] = {'updates': args.rehearsal_updates, 'batch_size': 256,
            'learning_rate': 1e-5, 'seed': args.seed, 'ppo_updates': 0,
            'note': 'Fresh optimizer, same rehearsal sampler/objective; no online experience. Not a bitwise causal replay of alternating PPO.'}
        save_model(model, output / 'diagnostic-only.zip', metadata(config, 'rehearsal_diagnostic',
            diagnostic_only=True, test_only=True, parent_sha256=result['model_sha256']))
    result['elapsed_seconds'] = time.monotonic() - started
    write_json(output / 'report.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True); p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--scenario', default='configs/lotus_shooting.json')
    p.add_argument('--device', default='cuda'); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--cpu-threads', type=int, default=2); p.add_argument('--seed', type=int, default=7042)
    p.add_argument('--rehearsal-updates', type=int, default=0)
    args = p.parse_args()
    result = run(args)
    print({'output': args.output, 'episodes': len(result['before']), 'seconds': result['elapsed_seconds']})


if __name__ == '__main__':
    main()
