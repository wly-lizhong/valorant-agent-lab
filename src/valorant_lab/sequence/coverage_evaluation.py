"""Bounded physical preflight and paired lockstep coverage evaluation.

Uses existing environments and batched sequence inference. Diagnostics never
feed the policy. Automatic failure prefixes are context, not expert data.
"""
from __future__ import annotations
import argparse, concurrent.futures as futures, contextlib, json, os, re, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
from ..dataset import sha256, split_seed, write_json
from ..env import ValorantEnv
from ..scenario import contract, digest, validate_scenario
from .contract import NOOP, require_sequence_contract
from .coverage_runtime import verify_runtime
from .coverage_metrics import rollout_metrics

def _call(env, command, **kwargs):
    response=env.client.call(command,**kwargs)
    return env._observation(response),response

def _view(response):
    return response["diagnostic"]["view"] if response.get("diagnostic") else response.get("view",{})

def run_panel(panel, *, root, output, model_path=None, model_sha256=None,
              workers=4, max_seconds=1800, preflight_only=False, corrections=False,
              expected_runtime=None):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError("Preserve prior panel results")
    if not 1<=workers<=4 or not 1<=max_seconds<=7200:raise ValueError("Bounded panel required")
    rows=panel["cases"]
    if not 1<=len(rows)<=96 or len({r["id"] for r in rows})!=len(rows):raise ValueError("Unique finite cases required")
    for row in rows:
        if not isinstance(row["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", row["id"]):
            raise ValueError("Unsafe panel case ID")
        if row["split"] not in ("train","validation","dev"):raise ValueError("Final test remains sealed")
        if corrections and row["split"]!="train":raise ValueError("Only train failures can become corrections")
        validate_scenario(row["scenario"])
        c=contract(row["scenario"])
        require_sequence_contract(c)
        if row["scenario"]["max_steps"]>1200:raise ValueError("At most60simulation seconds per case")
        split_seed(row["split"],row["seed"])
    if not preflight_only and (not model_sha256 or sha256(Path(model_path))!=model_sha256):
        raise ValueError("Retained model identity mismatch")
    runtime=verify_runtime(root,expected_runtime) if not preflight_only else None
    output.mkdir(parents=True)
    started=time.monotonic();deadline=started+max_seconds
    report=dict(schema="b003-coverage-evaluation-v1",status="running",panel_sha256=digest(panel),
                model_sha256=model_sha256,learning_updates=0,preflight_only=preflight_only,
                planned_cases=len(rows),workers=workers,episodes=[],clock="lockstep",
                hidden_info_in_policy=False,realtime_certified=False,max_seconds=max_seconds)
    if runtime is not None:
        write_json(output/"runtime-identity.json",runtime)
        report.update(runtime_sha256=digest(runtime),runtime_verified_at_end=False)
    write_json(output/"frozen-panel.json",panel)
    def save():
        report["seconds"]=time.monotonic()-started
        write_json(output/"summary.json",report)
    model=None
    try:
        if not preflight_only:
            import torch
            from .training import load_policy
            from .diagnostic_batch import BatchedSequenceActor
            torch.set_num_threads(4)
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            model,checkpoint=load_policy(model_path,"cuda")
            report["parent_updates"]=checkpoint["progress"]["updates"]
        for first in range(0,len(rows),workers):
            if time.monotonic()>=deadline:raise TimeoutError("Panel wall budget exhausted")
            group=rows[first:first+workers]
            with contextlib.ExitStack() as stack, futures.ThreadPoolExecutor(max_workers=workers) as pool:
                active={}
                actor=None if preflight_only else BatchedSequenceActor(model)
                for slot,row in enumerate(group):
                    directory=output/row["id"];directory.mkdir()
                    path=directory/"scenario.json";write_json(path,row["scenario"])
                    env=stack.enter_context(ValorantEnv(path,root=root,timeout=30,startup_timeout=90))
                    frame,response=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
                    initial=response["info"]
                    Image.fromarray(frame).save(directory/"start.png")
                    write_json(directory/"start-state.json",{"info":initial,"view":_view(response)})
                    if preflight_only:
                        before=np.array(initial["position"])
                        for _ in range(3):frame,response=_call(env,"step",action=list(NOOP))
                        settled=response["info"]
                        action=list(NOOP);action[0]=1
                        for _ in range(5):frame,response=_call(env,"step",action=action)
                        moved=float(np.linalg.norm(np.array(response["info"]["position"])-np.array(settled["position"])))
                        # A blocked forward heading may be intentional; verify a
                        # side exit independently, without labeling it an expert.
                        if moved<.05:
                            action=list(NOOP);action[1]=2
                            for _ in range(5):frame,response=_call(env,"step",action=action)
                            moved=float(np.linalg.norm(np.array(response["info"]["position"])-np.array(settled["position"])))
                        frame,replayed=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
                        targets=_view(replayed).get("targets",[])
                        require_visible=row["category"] in ("aim_offset","turn_back","kill_continue")
                        visible=any(t.get("head_line_of_sight") and t.get("head_in_viewport") and not t.get("behind_camera") for t in targets)
                        valid=bool(settled.get("grounded") and moved>=.05 and (visible or not require_visible))
                        report["episodes"].append(dict(id=row["id"],category=row["category"],split=row["split"],
                            valid=valid,grounded=settled.get("grounded"),movable_distance=moved,
                            reset_position_delta=float(np.linalg.norm(np.array(replayed["info"]["position"])-before)),
                            visible_target=visible,visibility_required=require_visible,
                            reachable_goal="not established by this short probe",expert_labels_created=0))
                        save();continue
                    actor.reset(slot)
                    active[slot]=dict(row=row,env=env,dir=directory,frame=frame,initial=initial,
                        trace=[],frames={0:frame.copy()} if corrections else None,
                        video=[Image.fromarray(frame)],latency=[],stream=stack.enter_context((directory/"trace.jsonl").open("w")),
                        started=time.monotonic())
                if preflight_only:continue
                for step in range(max(r["scenario"]["max_steps"] for r in group)):
                    if not active:break
                    if time.monotonic()>=deadline:raise TimeoutError("Panel wall budget exhausted")
                    slots=list(active);at=time.perf_counter()
                    actions,_=actor.act(slots,[active[s]["frame"] for s in slots])
                    latency=(time.perf_counter()-at)*1000
                    jobs=[pool.submit(_call,active[s]["env"],"step",action=a.tolist()) for s,a in zip(slots,actions)]
                    for slot,action,job in zip(slots,actions,jobs):
                        item=active[slot];frame,response=job.result();info=response["info"]
                        actor.acknowledge(slot,info["action_applied"])
                        row={"observation_frame":step,"requested_action":action.tolist(),"info":info}
                        item["trace"].append(row);item["stream"].write(json.dumps(row)+"\n")
                        item["latency"].append(latency);item["frame"]=frame
                        if corrections:item["frames"][step+1]=frame.copy()
                        if (step+1)%8==0 and len(item["video"])<151:item["video"].append(Image.fromarray(frame))
                        terminal=response["terminated"] or response["truncated"]
                        if terminal or step+1>=item["row"]["scenario"]["max_steps"]:
                            metrics=rollout_metrics(item["initial"],item["trace"])
                            entry=dict(id=item["row"]["id"],category=item["row"]["category"],split=item["row"]["split"],
                                **metrics,completed_episode=bool(terminal),final=info,
                                inference_batch_p95_ms=float(np.percentile(item["latency"],95)),
                                inference_batch_p99_ms=float(np.percentile(item["latency"],99)),
                                wall_seconds=time.monotonic()-item["started"],engine_metadata=dict(item["env"].engine_metadata))
                            if corrections and terminal and not info["is_success"]:
                                from ..takeover import create_takeover_case
                                try:
                                    case=create_takeover_case(output/"corrections",item["row"]["scenario"],
                                        split_seed("train",item["row"]["seed"]),item["trace"],item["frames"],
                                        initial_state=item["initial"],split="train",model_hash=model_sha256)
                                    entry["correction_case"]=str(case.relative_to(output))
                                except ValueError as error:
                                    entry["correction_unavailable"]=str(error)
                            Image.fromarray(frame).save(item["dir"]/"final.png")
                            item["video"][0].save(item["dir"]/"rollout.webp",save_all=True,append_images=item["video"][1:],
                                                 duration=400,loop=0,quality=75)
                            report["episodes"].append(entry)
                            del active[slot];save()
                    if step%40==0:
                        write_json(output/"progress.json",{"completed":len(report["episodes"]),"active_step":step,
                            "updated_unix":time.time(),"panel_sha256":report["panel_sha256"]})
        if runtime is not None:
            verify_runtime(root,runtime)
            if sha256(Path(model_path))!=model_sha256:raise ValueError("Model changed during evaluation")
            report["runtime_verified_at_end"]=True
        report["status"]="completed"
        report["strict_successes"]=sum(e.get("strict_success",False) for e in report["episodes"])
        report["valid_prechecks"]=sum(e.get("valid",False) for e in report["episodes"])
        report["evaluation_episodes_per_hour"]=len(report["episodes"])*3600/max(time.monotonic()-started,1e-6)
        save()
        if preflight_only and report["valid_prechecks"]!=len(rows):
            raise ValueError("Some scenes failed physical preflight; do not release them for recording")
        return report
    except BaseException as error:
        report.update(status="failed",first_error=repr(error),first_traceback=traceback.format_exc())
        save();raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--model",type=Path)
    p.add_argument("--model-sha256");p.add_argument("--workers",type=int,default=4)
    p.add_argument("--max-seconds",type=int,default=1800)
    p.add_argument("--preflight-only",action="store_true");p.add_argument("--corrections",action="store_true")
    p.add_argument("--expected-runtime",type=Path,help="Shared frozen runtime JSON for baseline and candidates")
    args=p.parse_args()
    from ..cloud import gpu_display
    with gpu_display() as environment:
        os.environ.update(environment);os.environ["VALORANT_LAB_GPU_REQUIRED"]="1"
        result=run_panel(json.loads(args.panel.read_text()),root=args.root,output=args.output,
            model_path=args.model,model_sha256=args.model_sha256,workers=args.workers,
            max_seconds=args.max_seconds,preflight_only=args.preflight_only,corrections=args.corrections,
            expected_runtime=json.loads(args.expected_runtime.read_text(encoding="utf-8")) if args.expected_runtime else None)
    print(json.dumps({k:result[k] for k in ("status","planned_cases","seconds","strict_successes")}))
if __name__=="__main__":main()

