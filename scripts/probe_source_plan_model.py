"""Frozen source weights + zero auxiliary heads: bounded numerical compatibility."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--steps',type=int,default=3)
    args=parser.parse_args()
    if os.name=='nt':raise ValueError('Run model loading on the isolated server')
    if not 1<=args.steps<=8:raise ValueError('Bounded probe only')
    if args.output.exists():raise FileExistsError('Preserve previous probe evidence')
    import numpy as np
    import torch
    from valorant_lab.dataset import write_json
    from valorant_lab.sequence.plan_model import load_plan
    from valorant_lab.sequence.source_plan import PlanDecoder
    from valorant_lab.sequence.source_runtime import SourceDecoder
    began=time.monotonic();model,receipt=load_plan(args.reference,device=args.device)
    model.eval();rng=np.random.default_rng(12042)
    base_state=new_state=None;max_output=max_state=0.;exact_actions=True;zero_aux=True
    old=SourceDecoder('network_only',12042);new=PlanDecoder(12042)
    with torch.inference_mode():
        for i in range(args.steps):
            image=torch.from_numpy(rng.integers(0,256,(1,3,150,280),dtype=np.uint8)).to(args.device)
            base,base_state,_=model.source(image,base_state)
            pred,new_state=model(image,new_state)
            max_output=max(max_output,float((base-pred['original']).abs().max()))
            max_state=max(max_state,*(float((a-b).abs().max()) for a,b in zip(base_state,new_state)))
            zero_aux=zero_aux and not bool(pred['residual'].any()) and not bool(pred['key_offsets'].any())
            a=old.decode(base[0].cpu().numpy()).command(epoch=1,episode='probe',observation=i,decision=i)
            b=new.decode(pred['original'][0].cpu().numpy(),pred['residual'][0].cpu().numpy(),
                         pred['key_offsets'][0].cpu().numpy(),dict(epoch=1,episode='probe',observation=i))
            exact_actions=exact_actions and a['yaw']==b['yaw'] and a['pitch']==b['pitch']
            exact_actions=exact_actions and all(k==a['keys'] for k,valid in zip(b['keys'],b['valid']) if valid)
    if str(args.device).startswith('cuda'):torch.cuda.synchronize()
    result=dict(schema='source-plan-model-probe-v2',source_artifacts=receipt['artifacts'],steps=args.steps,
                max_output_absolute_error=max_output,max_state_absolute_error=max_state,
                auxiliary_outputs_zero=zero_aux,zero_heads_same_decoded_actions=bool(exact_actions),
                passed=max_output==0 and max_state==0 and zero_aux and bool(exact_actions),
                elapsed_seconds=time.monotonic()-began,learning_updates=0,
                timing_compatibility_claimed=False,gameplay_ability_evaluated=False)
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
