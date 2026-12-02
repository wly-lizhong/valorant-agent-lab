"""Finite, single-owner source/BC/evaluation comparison. No LLM or old controller.

Frozen plan keys: root, output, reference, source_reference, tf_python, raw (list),
selection, device, max_seconds (<=7200), source_steps (<=240).
Each candidate <=64updates/4096expert frames and four complete game probes.
comparison="objective" instead compares plain/balanced_events on a frozen reused
dataset/cache, <=256updates/16384presentations each and eight probes each.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from valorant_lab.dataset import write_json, sha256


def run(plan, *, display=False):
    root=Path(plan["root"]); out=Path(plan["output"])
    comparison=plan.get("comparison","initialization")
    if comparison not in ("initialization","objective"):raise ValueError("Unknown comparison")
    objective=comparison=="objective"
    names=("plain","balanced_events") if objective else ("imagenet","csgo")
    paths={name:root/("configs/sequence_onsets_"+name+".json" if objective else "configs/sequence_bc_"+name+"_smoke.json") for name in names}
    required=[root/"dependencies.lock.json",root/"scripts/sequence_policy.py",
              root/"configs/lotus_shooting.json",root/"configs/lotus_route.json"]
    if any(not p.is_file() for p in required):
        raise FileNotFoundError("Incomplete isolated source: include dependencies.lock.json, CLI and scenarios")
    configs={name:json.loads(path.read_text(encoding="utf-8")) for name,path in paths.items()}
    for name,c in configs.items():
        if (c.get("initialization")!=("csgo" if objective else name)
                or not 1<=c.get("max_updates",0)<=(256 if objective else 64)
                or not 1<=c.get("max_expert_frames",0)<=(16384 if objective else 4096) or not 1<=c.get("max_seconds",0)<=1800
                or (objective and c.get("objective")!=name)):
            raise ValueError("Smoke comparison candidate exceeds frozen finite budget")
    changed_field="objective" if objective else "initialization"
    if {k:v for k,v in configs[names[0]].items() if k!=changed_field}!={k:v for k,v in configs[names[1]].items() if k!=changed_field}:
        raise ValueError("A/B comparison may change only "+changed_field)
    if out.exists(): raise FileExistsError("Comparison is immutable; do not silently resume or repeat")
    if not 1 <= plan["max_seconds"] <= 7200 or not 1 <= plan.get("source_steps",240) <= 240:
        raise ValueError("Invalid comparison budget")
    out.mkdir(parents=True)
    start=time.time(); deadline=start+plan["max_seconds"]
    frozen={"plan":plan,"started_at":start,"deadline":deadline,"attempts":1,
            "dependency_lock_sha256":sha256(root/"dependencies.lock.json"),
            "source":{str(p.relative_to(root)):sha256(p) for folder in ("src","scripts","configs")
                      for p in sorted((root/folder).rglob("*")) if p.suffix in (".py",".json")},
            "selection_sha256":sha256(Path(plan["selection"])), "source_assists":False}
    write_json(out/"frozen.json",frozen)
    lock=out/"RUNNING.lock"; lock.write_text(str(os.getpid()))
    stages=[]; monitor=None
    def stage(name,command,env,timeout=1800):
        if (sha256(root/"dependencies.lock.json")!=frozen["dependency_lock_sha256"]
                or any(sha256(root/path)!=expected for path,expected in frozen["source"].items())):
            raise ValueError("Frozen source/config changed during the comparison")
        remaining=int(deadline-time.time())
        if remaining<=0: raise TimeoutError("Comparison absolute deadline reached")
        command=list(map(str,command)); begin=time.time()
        write_json(out/"status.json",{"stage":name,"status":"running","deadline":deadline,"completed_stages":len(stages)})
        with (out/(name+".log")).open("wb") as log:
            proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            timed_out=False
            try: code=proc.wait(timeout=min(timeout,remaining))
            except BaseException as interrupted:
                timed_out=isinstance(interrupted,subprocess.TimeoutExpired)
                if os.name=="posix":
                    import signal
                    os.killpg(proc.pid,signal.SIGTERM)
                else: proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name=="posix": os.killpg(proc.pid,signal.SIGKILL)
                    else: proc.kill()
                    proc.wait(timeout=10)
                code=proc.returncode
                if not timed_out: raise
        receipt={"name":name,"command":command,"exit_code":code,"timeout":timed_out,"seconds":time.time()-begin}
        stages.append(receipt); write_json(out/(name+".exit.json"),receipt)
        if code or timed_out: raise RuntimeError("Stage failed: "+name)
    try:
        if plan.get("device")=="cuda":
            monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits","-l","2"],stdout=(out/"gpu.csv").open("w"),stderr=subprocess.DEVNULL)
        if display:
            from valorant_lab.cloud import gpu_display
            context=gpu_display()
        else: context=nullcontext(os.environ.copy())
        with context as env:
            env={**env,"PYTHONPATH":str(root/"src"),"PYTHONUTF8":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"}
            cli=root/"scripts/sequence_policy.py"; reference=Path(plan["reference"])
            if not objective:
                stage("source-tf",[plan["tf_python"],cli,"evaluate","--backend","tf-source","--model",plan["source_reference"],
                    "--scenario",root/"configs/lotus_shooting.json","--root",root,"--output",out/"source-tf",
                    "--split","train","--seed","50","--episodes","1","--max-steps",str(plan.get("source_steps",240))],env)
            # The fixed-input parity was produced before this immutable comparison.
            parity=json.loads((reference/"torch-parity.json").read_text(encoding="utf-8"))
            if not parity["passed"]: raise ValueError("Cannot train without conversion parity")
            dataset=Path(plan["dataset"]) if objective else out/"data"
            if objective:
                from valorant_lab.sequence.data import SequenceDataset
                data=SequenceDataset(dataset)
                selected=json.loads(Path(plan["selection"]).read_text(encoding="utf-8"))["episode_ids"]
                if (data.manifest["identity_sha256"]!=plan["dataset_identity"]
                        or set(selected)!={e["id"] for e in data.episodes}):raise ValueError("Reused dataset identity mismatch")
            else:
                stage("shards",[sys.executable,cli,"shards",*[x for r in plan["raw"] for x in ("--raw",r)],
                                "--selection",plan["selection"],"--output",dataset],env)
            candidates={}
            for condition in names:
                initialization=configs[condition]["initialization"]
                cache=Path(plan["features"]) if objective else out/(condition+"-features")
                trained=out/(condition+"-bc")
                if not objective:
                    stage(condition+"-features",[sys.executable,cli,"features","--dataset",dataset,"--reference",reference,
                        "--initialization",initialization,"--output",cache,"--device",plan["device"]],env)
                stage(condition+"-offline-before",[sys.executable,cli,"offline","--dataset",dataset,"--reference",reference,
                    "--initialization",initialization,"--features",cache,"--output",out/(condition+"-offline-before.json"),
                    "--device",plan["device"],"--seed",str(configs[condition].get("seed",12042))],env)
                stage(condition+"-train",[sys.executable,cli,"train","--dataset",dataset,"--reference",reference,
                    "--features",cache,"--config",paths[condition],
                    "--output",trained,"--device",plan["device"]],env)
                done=json.loads((trained/"done.json").read_text(encoding="utf-8"))
                if done["status"]!="completed" or done["ppo_updates"]!=0:
                    raise ValueError("Candidate did not reach its bounded training completion")
                checkpoint=trained/done["checkpoint"]["file"]
                if sha256(checkpoint)!=done["checkpoint"]["sha256"]: raise ValueError("Changed checkpoint")
                stage(condition+"-offline-after",[sys.executable,cli,"offline","--dataset",dataset,"--model",checkpoint,
                    "--features",cache,"--output",out/(condition+"-offline-after.json"),"--device",plan["device"]],env)
                reports=[]
                probes=(("train","route",42),("train","shooting",50),("dev","route",144),("dev","shooting",144))
                if objective:probes+=(("train","capture_right",517),("train","recovery",514),("dev","capture_right",144),("dev","recovery",144))
                for split,course,seed in probes:
                    name=condition+"-"+split+"-"+course
                    stage(name,[sys.executable,cli,"evaluate","--backend","sequence","--model",checkpoint,
                        "--scenario",root/("configs/lotus_"+course+".json"),"--root",root,"--output",out/name,
                        "--split",split,"--seed",str(seed),"--episodes","1","--device",plan["device"],
                        "--video-stride","8","--video-max-frames","160"],env)
                    reports.append(json.loads((out/name/"summary.json").read_text(encoding="utf-8")))
                candidates[condition]={"training":done,"reports":reports,
                    "offline_before":json.loads((out/(condition+"-offline-before.json")).read_text(encoding="utf-8")),
                    "offline_after":json.loads((out/(condition+"-offline-after.json")).read_text(encoding="utf-8"))}
            a,b=[candidates[x]["training"] for x in names]
            if (a["expert_frames"],a["updates"]) != (b["expert_frames"],b["updates"]):
                raise ValueError("A/B did not consume the same sample/update budget")
            result={"status":"completed","candidates":candidates,"stages":stages,"seconds":time.time()-start,
                    "source":json.loads((out/"source-tf/summary.json").read_text(encoding="utf-8")) if not objective else None,
                    "comparison":comparison,
                    "adopted":None,"final_test_used":False,"not_realtime_certification":True}
            write_json(out/"summary.json",result); write_json(out/"status.json",{"status":"completed","deadline":deadline})
            return result
    except BaseException as error:
        write_json(out/"first-error.json",{"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc(),"stages":stages})
        write_json(out/"status.json",{"status":"failed","deadline":deadline,"completed_stages":len(stages)})
        raise
    finally:
        if monitor is not None:
            monitor.terminate(); monitor.wait(timeout=10)
        lock.unlink()


if __name__=="__main__":
    import signal
    def stop(signum, frame): raise KeyboardInterrupt("Bounded runner interrupted")
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True); parser.add_argument("--gpu-display",action="store_true")
    args=parser.parse_args(); result=run(json.loads(args.plan.read_text(encoding="utf-8")),display=args.gpu_display)
    print(json.dumps({"status":result["status"],"seconds":result["seconds"]}))
