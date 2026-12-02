"""Replay immutable technical clips through the v2 representation, no model."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--clip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--delay-ms', type=int, choices=[0, 25], default=0,
                        help='25ms condition advances two complete physics ticks (33.33ms)')
    args = parser.parse_args()
    if os.name == 'nt':
        raise ValueError('Run technical replay on the isolated GPU server; Windows is for human recording')
    from valorant_lab.cloud import gpu_display
    from valorant_lab.plan_replay import replay_plan
    from valorant_lab.resources import process_environment
    os.environ.update(process_environment(server=True))
    with gpu_display() as graphics:
        os.environ.update(graphics); os.environ['VALORANT_LAB_GPU_REQUIRED'] = '1'
        result = replay_plan(args.clip, args.output, root=args.root, delay_ms=args.delay_ms)
    print(json.dumps(result, ensure_ascii=False))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
