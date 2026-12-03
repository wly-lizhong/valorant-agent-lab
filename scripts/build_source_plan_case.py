"""Server-only, bounded model failure collection. Zero learning updates."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def require_source_root(root):
    actual=Path(__file__).resolve().parents[1]
    if Path(root).resolve()!=actual:
        raise ValueError('Declared root must match the executed script source tree')
    return actual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','dataset','export','checkpoint','source-identity','engineering-gate','run-dir','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--checkpoint-sha256',required=True)
    parser.add_argument('--trial',required=True)
    parser.add_argument('--windows',type=int,required=True)
    parser.add_argument('--max-seconds',type=int,default=120)
    parser.add_argument('--title',required=True)
    parser.add_argument('--instructions',required=True)
    parser.add_argument('--reason',required=True)
    parser.add_argument('--allow-offline-only',action='store_true')
    parser.add_argument('--timing-probe-parent',type=Path,help='Explicit diagnostic-only B007 payload, never a promoted checkpoint')
    parser.add_argument('--parent-sha256')
    args=parser.parse_args()
    args.root=require_source_root(args.root)
    if not 4<=args.windows<=240 or not 1<=args.max_seconds<=240:parser.error('Invalid bounded collection limits')
    from valorant_lab.dataset import sha256,write_json
    from valorant_lab.source_capture import read_json
    from valorant_lab.native_source import source_identity
    from valorant_lab.resources import process_environment
    from valorant_lab.sequence.plan_training import PlanDataset
    from valorant_lab.sequence.plan_evaluation import require_engineering_gate,engineering_identity
    os.environ.update(process_environment(server=True))
    import torch
    from valorant_lab.sequence.plan_model import load_plan,PlanBatch,CHECKPOINT_SCHEMA
    from valorant_lab.sequence.plan_takeover import collect_model_case
    from valorant_lab.plan_takeover import publish_model_case
    from valorant_lab.plan_rpc import PlanEnv
    from valorant_lab.cloud import gpu_display
    started=time.monotonic();args.run_dir.mkdir(parents=True,exist_ok=False)
    report=dict(status='starting',learning_updates=0,partition='train',clock='lockstep',automatic_promotion=False)
    try:
        frozen=read_json(args.source_identity)
        for name,wanted in frozen['files'].items():
            path=(args.root/name).resolve()
            if not path.is_relative_to(args.root.resolve()) or sha256(path)!=wanted:
                raise ValueError('Frozen source differs: '+name)
        if sha256(args.checkpoint)!=args.checkpoint_sha256:raise ValueError('Selected checkpoint hash differs')
        data=PlanDataset(args.dataset)
        selected=[c for c in data.clips['train'] if c['meta']['trial']==args.trial]
        if len(selected)!=1:raise ValueError('Exactly one approved train origin required')
        clip=selected[0];request=read_json(clip['directory']/'request.json')
        torch.set_num_threads(4);torch.manual_seed(12042);torch.use_deterministic_algorithms(True)
        parent=args.timing_probe_parent
        if parent and (not args.parent_sha256 or sha256(parent)!=args.parent_sha256):
            raise ValueError('Diagnostic probe parent identity differs')
        model,receipt=load_plan(args.export,parent or args.checkpoint,device='cuda')
        schema=CHECKPOINT_SCHEMA
        if parent:
            payload=torch.load(args.checkpoint,map_location='cuda',weights_only=True)
            if (payload.get('schema')!='source-plan-timing-probe-v1'
                    or payload.get('production_eligible') is not False or payload.get('parent_sha256')!=args.parent_sha256):
                raise ValueError('Unsupported diagnostic-only timing probe identity')
            model.load_state_dict(payload['model'],strict=True);model.eval();schema=payload['schema']
        identity=engineering_identity(args.root)
        admission=require_engineering_gate(read_json(args.engineering_gate),receipt['artifacts'],identity,
                                            allow_offline_only=args.allow_offline_only)
        provenance=dict(checkpoint_sha256=args.checkpoint_sha256,parent_sha256=args.parent_sha256 if parent else None,
                         model_schema=schema,source_sha256=frozen['source_zip_sha256'],
                         runtime_sha256=identity['runtime_sha256'],dataset_sha256=data.identity['sha256'],
                         origin_clip_id=clip['meta']['clip_id'],origin_capture_sha256=sha256(clip['directory']/'capture.json'),
                         origin_request=request,origin_request_sha256=sha256(clip['directory']/'request.json'),
                         execution_source_identity=source_identity(args.root),partition='train',
                         policy_input='rgb_and_transport_only',expert_override=False)
        write_json(args.run_dir/'frozen.json',dict(provenance=provenance,windows=args.windows,max_seconds=args.max_seconds,
                                                   admission=admission,learning_updates=0))
        write_json(args.run_dir/'scenario.json',request['scenario'])
        with gpu_display() as display:
            os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
            with PlanEnv(args.run_dir/'scenario.json',root=args.root,realtime=False) as env:
                case=collect_model_case(env,PlanBatch(model),args.run_dir/'private-cases',provenance=provenance,windows=args.windows,
                                        title=args.title,instructions=args.instructions,failure_reason=args.reason,
                                        max_seconds=args.max_seconds)
        def verify_inputs():
            for name,wanted in frozen['files'].items():
                if sha256(args.root/name)!=wanted:raise ValueError('Source changed during collection')
            if sha256(args.checkpoint)!=args.checkpoint_sha256:raise ValueError('Checkpoint changed during collection')
            if parent and sha256(parent)!=args.parent_sha256:raise ValueError('Parent changed during collection')
        case=publish_model_case(case,args.output,verify_inputs=verify_inputs)
        report.update(status='completed',case_id=case.parent.name,case_sha256=sha256(case),windows=args.windows,
                       checkpoint_sha256=args.checkpoint_sha256)
    except BaseException as error:
        report.update(status='failed',first_error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds']=time.monotonic()-started;write_json(args.run_dir/'result.json',report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
