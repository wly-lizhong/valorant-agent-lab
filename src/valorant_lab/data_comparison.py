"""Run a bounded, sequential comparison of two fixed demonstration datasets.

No LLM calls, search, automatic promotion or automatic retry. An explicit resume
retains the original deadline and the per-stage attempt limits.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import signal
import time
from .env import ROOT
from .experiments import atomic_json, output_lock, read_json, value_hash
from .ppo_experiments import PPOComparison, validate_manifest, deadline_timestamp


def fixed_manifest(manifest, now):
    result = {**manifest}
    limit = now + manifest['limits']['total_seconds']
    if manifest.get('deadline_utc'):
        limit = min(limit, deadline_timestamp(manifest['deadline_utc']))
    result['deadline_utc'] = datetime.fromtimestamp(limit, timezone.utc).isoformat()
    return result


def run(args):
    output = Path(args.output).resolve()
    manifest = validate_manifest(read_json(args.manifest))
    if len(manifest['candidates']) != 1:
        raise ValueError('Data comparison requires one shared recipe, not a curriculum search')
    datasets = {'old-data-control': args.control_data, 'plus-eight': args.new_data}
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        path = output / 'batch-state.json'
        if path.exists():
            if not args.resume:
                raise ValueError('Existing batch retained; inspect before explicit --resume')
            state = read_json(path)
            if state['input_manifest_sha256'] != value_hash(manifest):
                raise ValueError('Changed batch configuration')
            frozen = state['manifest']
        else:
            if args.resume or any(p.name != 'runner.lock' for p in output.iterdir()):
                raise ValueError('New batch requires an empty output directory')
            frozen = fixed_manifest(manifest, time.time())
            state = {'schema': 'valorant-data-comparison-v1', 'status': 'pending',
                'input_manifest_sha256': value_hash(manifest), 'manifest': frozen,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'current': None,
                'identities': {}, 'completed': [], 'final_test_used': False}
        runners = {name: PPOComparison(ROOT, data, args.parent, output / name, frozen,
            device=args.device, resume=(output / name / 'state.json').exists(),
            gpu_display=args.gpu_display) for name, data in datasets.items()}
        identities = {name: runner.identity() for name, runner in runners.items()}
        if state['identities'] and state['identities'] != identities:
            raise ValueError('Source/data/parent/runtime changed across batch resume')
        if state['status'] == 'completed':
            for runner in runners.values():
                runner.run()  # Completed child runs verify their registered artifacts, without launching.
            return state
        state['identities'] = identities
        state.update(status='running', error=None)
        atomic_json(path, state)
        try:
            for name, runner in runners.items():
                if time.time() >= deadline_timestamp(frozen['deadline_utc']):
                    raise RuntimeError('Batch absolute deadline reached; no launch')
                if runner.identity() != identities[name]:
                    raise ValueError('Frozen experiment inputs changed before launch')
                state['current'] = name; atomic_json(path, state)
                runner.run()
                if name not in state['completed']:
                    state['completed'].append(name)
                atomic_json(path, state)
            state.update(status='completed', current=None)
        except BaseException as exc:
            state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         error=type(exc).__name__ + ': ' + str(exc))
            raise
        finally:
            state['checked_utc'] = datetime.now(timezone.utc).isoformat()
            atomic_json(path, state)
            atomic_json(output / 'summary.json', {'status': state['status'], 'error': state.get('error'),
                'deadline_utc': frozen['deadline_utc'], 'final_test_used': False,
                'arms': {name: read_json(r.output/'summary.json') for name,r in runners.items()
                         if (r.output/'summary.json').exists()}})
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True); p.add_argument('--parent', required=True)
    p.add_argument('--control-data', required=True); p.add_argument('--new-data', required=True)
    p.add_argument('--output', required=True); p.add_argument('--device', default='cuda')
    p.add_argument('--gpu-display', action='store_true'); p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    def terminate(*_):
        raise KeyboardInterrupt('Batch termination requested')
    signal.signal(signal.SIGTERM, terminate)
    run(args)


if __name__ == '__main__':
    main()
