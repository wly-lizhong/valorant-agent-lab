"""Audited, bounded source-plan adaptation. Training runs on the isolated server."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('--dataset', type=Path, required=True)
    audit.add_argument('--output', type=Path, required=True)
    train = sub.add_parser('train')
    train.add_argument('--dataset', type=Path, required=True)
    train.add_argument('--reference', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--config', type=Path, required=True)
    train.add_argument('--device', default='cuda')
    train.add_argument('--initial-checkpoint', type=Path)
    train.add_argument('--initial-checkpoint-sha256')
    train.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    from valorant_lab.dataset import write_json
    from valorant_lab.sequence.plan_training import PlanDataset, PlanTrainConfig
    if args.command == 'audit':
        if args.output.exists():
            raise FileExistsError('Preserve the previous audit')
        result = PlanDataset(args.dataset).identity
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(json.dumps({'identity': result['sha256'], 'output': str(args.output)}, ensure_ascii=False))
        return
    config = PlanTrainConfig(**json.loads(args.config.read_text(encoding='utf-8-sig')))
    config.validate()
    if args._worker:
        from valorant_lab.sequence.plan_training import train as run
        result = run(args.dataset, args.reference, args.output, config, device=args.device,
                     initial_checkpoint=args.initial_checkpoint,
                     initial_checkpoint_sha256=args.initial_checkpoint_sha256)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.output.exists():
        raise FileExistsError('Preserve previous candidate; use a fresh output directory')
    from valorant_lab.resources import process_environment
    env = process_environment(server=True)
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    # No shell and no automatic retries. This watchdog includes imports/admission,
    # updates, validation and saving; interruption leaves the previous checkpoint.
    began = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--_worker'], env=env)
    try:
        code = child.wait(timeout=config.max_seconds)
    except subprocess.TimeoutExpired:
        child.kill(); child.wait()
        record = dict(status='hard_timeout', elapsed_seconds=time.monotonic()-began,
                      updates='see_last_completed_checkpoint', timeout_seconds=config.max_seconds,
                      automatic_restart=False)
        if args.output.is_dir():
            if not (args.output/'first-error.json').exists():
                write_json(args.output/'first-error.json', record)
            write_json(args.output/'watchdog.json', record)
            write_json(args.output/'status.json', record)
            lock=args.output/'RUNNING.lock'
            if lock.is_file() and lock.read_text(encoding='utf-8').strip()==str(child.pid):
                lock.unlink()  # Child has exited; only its own lock is released.
        print(json.dumps(record), file=sys.stderr)
        raise SystemExit(124)
    except BaseException:
        child.kill(); child.wait()
        raise
    raise SystemExit(code)


if __name__ == '__main__':
    main()
