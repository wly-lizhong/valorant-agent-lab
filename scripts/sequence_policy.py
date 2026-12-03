"""Independent sequence learner CLI. Recorder and shards do not import Torch."""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("shards"); a.add_argument("--raw",type=Path,action="append",required=True)
    a.add_argument("--output",type=Path,required=True); a.add_argument("--selection",type=Path)
    a=sub.add_parser("parity"); a.add_argument("--reference",type=Path,required=True)
    a.add_argument("--device",default="cpu")
    a=sub.add_parser("features"); a.add_argument("--dataset",type=Path,required=True)
    a.add_argument("--reference",type=Path,required=True); a.add_argument("--output",type=Path,required=True)
    a.add_argument("--initialization",choices=["imagenet","csgo"],required=True)
    a.add_argument("--split",choices=["train","validation"],default="train"); a.add_argument("--device",default="cpu")
    a.add_argument("--batch-size",type=int,default=16)
    a.add_argument("--parent-checkpoint",type=Path);a.add_argument("--parent-sha256")
    a=sub.add_parser("train"); a.add_argument("--dataset",type=Path,required=True)
    a.add_argument("--reference",type=Path,required=True); a.add_argument("--output",type=Path,required=True)
    a.add_argument("--config",type=Path,required=True); a.add_argument("--device",default="cpu")
    a.add_argument("--features",type=Path); a.add_argument("--validation-features",type=Path)
    a.add_argument("--resume",type=Path)
    a.add_argument("--parent-checkpoint",type=Path)
    a.add_argument("--parent-sha256",help="Required exact parent SHA; starts a fresh optimizer/budget")
    a.add_argument("--objective-dataset",type=Path,help="Optional frozen train-only counts for matched A/B losses")
    a.add_argument("--objective-sha256")
    a=sub.add_parser("offline"); a.add_argument("--dataset",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True); a.add_argument("--features",type=Path)
    a.add_argument("--device",default="cpu"); a.add_argument("--split",choices=["train","validation"],default="train")
    g=a.add_mutually_exclusive_group(required=True); g.add_argument("--model",type=Path)
    g.add_argument("--initialization",choices=["imagenet","csgo"]); a.add_argument("--reference",type=Path)
    a.add_argument("--seed",type=int,default=12042)
    a=sub.add_parser("diagnose"); a.add_argument("--model",type=Path,required=True)
    a.add_argument("--dataset",type=Path,required=True); a.add_argument("--features",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True); a.add_argument("--device",default="cpu")
    a.add_argument("--max-frames",type=int,default=4096); a.add_argument("--max-seconds",type=int,default=300)
    a=sub.add_parser("evaluate"); a.add_argument("--backend",choices=["sequence","tf-source","torch-source"],required=True)
    a.add_argument("--model",dest="model_path",type=Path,required=True); a.add_argument("--scenario",type=Path,required=True)
    a.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]); a.add_argument("--output",type=Path,required=True)
    a.add_argument("--split",choices=["train","validation","dev"],default="dev"); a.add_argument("--seed",type=int,default=144)
    a.add_argument("--episodes",type=int,default=1); a.add_argument("--max-steps",type=int,default=1200)
    a.add_argument("--max-seconds",type=int,default=1800); a.add_argument("--device",default="cpu")
    a.add_argument("--video-stride",type=int,default=0); a.add_argument("--video-max-frames",type=int,default=300)
    args=p.parse_args()
    if args.command=="shards":
        from valorant_lab.sequence.data import build_shards
        ids=json.loads(args.selection.read_text(encoding="utf-8"))["episode_ids"] if args.selection else None
        result=build_shards(args.raw,args.output,allow_episode_ids=ids)
        print(json.dumps({"identity":result["identity_sha256"],"episodes":len(result["episodes"])})); return
    if args.command=="parity":
        from valorant_lab.sequence.initialization import verify_torch_parity
        result=verify_torch_parity(args.reference,args.reference/"torch-parity.json",device=args.device)
    elif args.command=="features":
        from valorant_lab.sequence.data import SequenceDataset
        from valorant_lab.sequence.initialization import initialized_policy
        from valorant_lab.sequence.cache import build_features
        data=SequenceDataset(args.dataset,split=args.split)
        if args.parent_checkpoint is not None or args.parent_sha256 is not None:
            if args.parent_checkpoint is None or args.parent_sha256 is None:
                raise ValueError("Parent checkpoint and SHA must be provided together")
            from valorant_lab.sequence.training import initialize_parent,TrainConfig
            model,_=initialize_parent(args.parent_checkpoint,args.parent_sha256,TrainConfig(initialization=args.initialization))
        else:model,_=initialized_policy(args.reference,args.initialization)
        result=build_features(data,model,args.output,batch_size=args.batch_size,device=args.device)
    elif args.command=="train":
        from valorant_lab.sequence.training import train,TrainConfig
        config=TrainConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        result=train(args.dataset,args.reference,args.output,config,device=args.device,features=args.features,
                     validation_features=args.validation_features,resume=args.resume,
                     parent_checkpoint=args.parent_checkpoint,parent_sha256=args.parent_sha256,
                     objective_dataset=args.objective_dataset,objective_sha256=args.objective_sha256)
    elif args.command=="offline":
        from valorant_lab.sequence.training import load_policy,offline_evaluate
        from valorant_lab.sequence.initialization import initialized_policy
        from valorant_lab.sequence.data import SequenceDataset
        from valorant_lab.sequence.cache import FeatureCache
        from valorant_lab.dataset import write_json
        if args.output.exists(): raise FileExistsError("Preserve previous offline report")
        model,_=load_policy(args.model,args.device) if args.model else initialized_policy(args.reference,args.initialization,seed=args.seed)
        model=model.to(args.device).eval(); data=SequenceDataset(args.dataset,split=args.split)
        cache=FeatureCache(args.features,data,model) if args.features else None
        result=offline_evaluate(model,data,device=args.device,cache=cache)
        result.update(split=args.split,dataset=data.manifest["identity_sha256"])
        write_json(args.output,result)
    elif args.command=="diagnose":
        from valorant_lab.sequence.diagnostics import diagnose
        result=diagnose(args.model,args.dataset,args.features,args.output,device=args.device,
                        max_frames=args.max_frames,max_seconds=args.max_seconds)
    else:
        from valorant_lab.sequence.evaluation import evaluate
        values=vars(args).copy(); values.pop("command"); result=evaluate(**values)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
