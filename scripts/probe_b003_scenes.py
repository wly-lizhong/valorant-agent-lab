"""Finite scene feasibility QA. Privileged controller, NEVER a model or expert.

This checks that real physics can complete the unchanged goal/target rule. It
does not produce episode.json, action labels, or a learned-policy success score.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import threading
import traceback
import numpy as np
from PIL import Image
from valorant_lab.cloud import gpu_display
from valorant_lab.dataset import split_seed, write_json
from valorant_lab.env import ValorantEnv
from valorant_lab.scenario import digest
from valorant_lab.sequence.coverage_evaluation import _call, _view


def probe(row, root, output, deadline, cancel):
    if cancel.is_set():raise RuntimeError("Stopped after another scene's first error")
    directory=output/row["id"]; directory.mkdir()
    config=row["scenario"]; path=directory/"scenario.json";write_json(path,config)
    result=dict(id=row["id"],split=row["split"],category=row["category"],
                scenario_sha256=digest(config),seed=row["seed"],source="script_test",
                train_eligible=False,expert_labels_created=0)
    with ValorantEnv(path,root=root,timeout=30,startup_timeout=90) as env:
        frame,response=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
        original=response["info"];info=original
        Image.fromarray(frame).save(directory/"start.png")
        write_json(directory/"start-state.json",response)
        visible=lambda r:any(t.get("head_line_of_sight") and t.get("head_in_viewport")
                             and not t.get("behind_camera") for t in _view(r).get("targets",[]))
        result["start_visible"]=visible(response)
        result["start_grounded"]=info["grounded"]
        waypoint=config.get("teacher_waypoint_start",0)
        video=[Image.fromarray(frame)]; trace=[]
        for step in range(config["max_steps"]):
            if cancel.is_set():raise RuntimeError("Stopped after another scene's first error")
            if time.monotonic()>=deadline:raise TimeoutError("Scene QA budget exhausted")
            action=env.noop.copy()
            targets=[t for t in _view(response).get("targets",[]) if t.get("exists") and not t.get("dead")
                     and t.get("head_line_of_sight") and not t.get("behind_camera")]
            if targets:
                target=targets[0]
                yaw_error=target["yaw_error"];pitch_error=target["pitch_error"]
                action[6]=int(abs(yaw_error)<1.2 and abs(pitch_error)<1.2 and info["speed"]<.1)
            else:
                points=config["waypoints"]
                while waypoint<len(points)-1 and np.linalg.norm(np.array(points[waypoint])[::2]-np.array(info["position"])[::2])<.6:
                    waypoint+=1
                delta=np.array(points[waypoint])-np.array(info["position"])
                desired=np.degrees(np.arctan2(delta[0],-delta[2]))
                yaw_error=(desired-info["view_yaw"]+180)%360-180
                pitch_error=-info["view_pitch"]
                action[0]=int(abs(yaw_error)<20)
            action[3]=np.argmin(abs(np.array(config["yaw_bins"])-yaw_error))
            action[4]=np.argmin(abs(np.array(config["pitch_bins"])-pitch_error))
            action[7]=int(info["ammo"]==0 and info["reserve"]>0)
            frame,response=_call(env,"step",action=action.tolist(),diagnostic=True)
            info=response["info"]
            trace.append(dict(step=step,action=action.tolist(),info=info))
            if step%8==0:video.append(Image.fromarray(frame))
            if response["terminated"] or response["truncated"]:break
        result.update(reachable=info["is_success"] and info["termination_reason"]=="success",
                      steps=info["step"],shots=info["shots"],hits=info["hits"],kills=info["kills"],final=info)
        reset_frame,reset=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
        result["reset_position_delta"]=float(np.linalg.norm(np.array(reset["info"]["position"])-original["position"]))
        result["valid"]=bool(result["reachable"] and result["start_grounded"] and result["reset_position_delta"]<.001
                            and (result["start_visible"] or row["category"] not in ("aim_offset","turn_back","kill_continue")))
        Image.fromarray(frame).save(directory/"final.png")
        video[0].save(directory/"qa.webp",save_all=True,append_images=video[1:],duration=400,quality=65,loop=0)
        write_json(directory/"qa-trace.json",dict(source="script_test",train_eligible=False,trace=trace))
    write_json(directory/"result.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--max-seconds",type=int,default=900)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();panel=json.loads(a.panel.read_text(encoding="utf-8"));rows=panel["cases"]
    if (not 1<=len(rows)<=96 or len({r["id"] for r in rows})!=len(rows)
            or any(r["split"] not in ("train","validation","dev") for r in rows)
            or not 1<=a.workers<=4 or not 1<=a.max_seconds<=1800):raise ValueError("Bounded QA panel required; final test sealed")
    a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();deadline=start+a.max_seconds
    report=dict(schema="b003-physical-qa-v1",status="running",source="privileged_script_test",
                train_eligible=False,expert_labels_created=0,learning_updates=0,
                panel_sha256=digest(panel),episodes=[])
    write_json(a.output/"panel.json",panel)
    try:
        with gpu_display() as environment:
            os.environ.update(environment);os.environ["VALORANT_LAB_GPU_REQUIRED"]="1"
            cancel=threading.Event()
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                jobs=[pool.submit(probe,row,a.root,a.output,deadline,cancel) for row in rows]
                try:
                    for future in as_completed(jobs):
                        report["episodes"].append(future.result())
                        write_json(a.output/"summary.json",report)
                except BaseException:
                    cancel.set()
                    for future in jobs:future.cancel()
                    raise
        report["valid_count"]=sum(r["valid"] for r in report["episodes"])
        if report["valid_count"]!=len(rows):raise ValueError("Some scenes did not pass unchanged task completion")
        report["status"]="passed"
    except BaseException as error:
        report.update(status="failed",first_error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        report["wall_seconds"]=time.monotonic()-start
        write_json(a.output/"summary.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'}))

if __name__=="__main__":main()
