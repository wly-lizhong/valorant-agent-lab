"""Bounded dev comparison: explicit parent (or zero-head source) vs one candidate."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--candidate-sha256',required=True)
    parser.add_argument('--baseline-checkpoint',type=Path)
    parser.add_argument('--baseline-checkpoint-sha256')
    parser.add_argument('--gate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--allow-offline-only',action='store_true',
                        help='Explicitly allow lockstep comparison after a timing-only gate failure; integrity and identities remain required')
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    from valorant_lab.sequence.plan_evaluation import compare,default_plan,validate_plan
    plan=validate_plan(json.loads(args.plan.read_text(encoding='utf-8-sig')) if args.plan else default_plan())
    if args._worker:
        from valorant_lab.cloud import gpu_display
        with gpu_display() as env:
            os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            result=compare(root=args.root,reference=args.reference,candidate=args.candidate,
                           candidate_sha256=args.candidate_sha256,gate=args.gate,output=args.output,
                           plan=plan,device=args.device,allow_offline_only=args.allow_offline_only,
                           baseline_checkpoint=args.baseline_checkpoint,
                           baseline_checkpoint_sha256=args.baseline_checkpoint_sha256)
        print(json.dumps({'status':result['status'],'episodes':len(result['episodes']),'output':str(args.output)}))
        return
    if args.output.exists():raise FileExistsError('Use a new comparison output; preserve previous results')
    from valorant_lab.resources import process_environment
    from valorant_lab.experiments import run_process,atomic_json
    log=args.output.with_name(args.output.name+'.log')
    if log.exists():raise FileExistsError('Preserve previous evaluation log')
    log.parent.mkdir(parents=True,exist_ok=True)
    env=process_environment(server=True);env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--_worker']
    # Own process group: timeout also stops only its game descendants, not any
    # existing shared display or unrelated training process.
    result=run_process(command,cwd=Path.cwd(),env=env,log_path=log,timeout=plan['max_seconds'])
    if args.output.is_dir():
        atomic_json(args.output/'process.json',result)
        if result['timed_out']:
            path=args.output/'summary.json'
            summary=json.loads(path.read_text()) if path.is_file() else {'episodes':[]}
            summary.update(status='hard_timeout',process=result)
            atomic_json(path,summary)
    print(json.dumps({'process':result,'log':str(log),'output':str(args.output)},ensure_ascii=False))
    if result['timed_out']:raise SystemExit(124)
    raise SystemExit(result['returncode'])


if __name__=='__main__':main()
