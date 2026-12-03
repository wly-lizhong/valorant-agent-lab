"""Small physical state-coverage panels for the retained20Hz sequence policy.

Coordinates are offline scene setup/diagnostics, never new policy inputs.
No generated action in this module is an expert label.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
from ..dataset import sha256, write_json
from ..scenario import contract, digest, validate_scenario
from .contract import require_sequence_contract

CATEGORIES = (
    ("aim_offset", "瞄偏修正", "先观察敌人，停稳后用小幅转向把准星移到头部或上半身，再点射；确认倒下立即停火，继续到终点。"),
    ("turn_back", "转过头后回调", "准星起初偏过目标，先反向回调；不要来回大幅甩动。停稳点射，击杀后松开左键并继续走。"),
    ("clear_route", "无人停火与转向", "这里没有敌人，全程不要开枪。先找到通道，小幅转向后沿路线走到终点。"),
    ("startup_recovery", "偏向通道边缘后起步", "先看清通道方向；必要时侧移离开边缘，再转回通道前进。不要一直顶墙，也不要无目标开枪。"),
    ("move_engage", "走路接敌再前进", "先朝通道前进约0.5至1秒，看见敌人后松开移动、瞄准再点射；敌人倒下立即停火，继续走完。"),
    ("kill_continue", "停火后继续走", "调整准星并停稳射击；确认敌人倒下后不要补枪，不要原地等，立即沿通道继续走到任务完成。"),
)
OFFSETS = {"train": range(3), "validation": range(3,4), "dev": range(4,12)}
SEED_BASE = {"train":2601, "validation":3601, "dev":4601}
BATCH_ID = "b003-coverage-20261203"

def make_panel(template, *, split):
    if split not in OFFSETS:
        raise ValueError("Coverage supports train/validation/dev; final test is sealed")
    required=contract(template)
    require_sequence_contract(required)
    rows=[]
    for group,(category,title,instruction) in enumerate(CATEGORIES):
        for j in OFFSETS[split]:
            c=copy.deepcopy(template)
            # Independent positions/headings, not only a seed change. All remain
            # in the known A Root/entry corridor and need physical preflight.
            dx=(j-5.5)*.035; dz=((j*5)%13-6)*.045
            sign=-1 if j%2 else 1
            if category in ("aim_offset","turn_back","kill_continue"):
                c["start"]=[-15.6+dx,0,20.4+dz]
                target=c["enemies"][0]
                aim=math.degrees(math.atan2(target[0]-c["start"][0],c["start"][2]-target[2]))
                c["start_yaw"]=aim+sign*((7+j%3) if category=="aim_offset" else (18+j%4) if category=="turn_back" else (3+j%3))
                c["start_pitch"]=sign*(4+j%3) if category=="aim_offset" else 0
                c["teacher_waypoint_start"]=3
            elif category=="clear_route":
                c["start"]=[-15.6+dx,0,20.4+dz]
                c["start_yaw"]=sign*(24+j%4)
                c["start_pitch"]=0
                c["teacher_waypoint_start"]=3
            else:
                c["start"]=[-17.26+dx,0,26.57+dz] if category=="startup_recovery" else [-18+dx,0,30.5+dz]
                c["start_yaw"]=10.6+sign*(42+j%4) if category=="startup_recovery" else 10.6+sign*(5+j%4)
                c["start_pitch"]=0
                c["teacher_waypoint_start"]=1 if category=="startup_recovery" else 0
            c.update(id=f"b003-{category}-{split}-{j:02d}",start_jitter=0,yaw_jitter=0,
                     enemy_probability=0. if category in ("clear_route","startup_recovery") else 1.,
                     enemy_fire=False,max_steps=1200)
            validate_scenario(c)
            if contract(c)!=required: raise ValueError("Coverage changed the baseline action/task contract")
            rows.append(dict(id=f"{split}-{category}-{j:02d}",category=category,title=title,instruction=instruction,
                             split=split,seed=SEED_BASE[split]+len(rows),scenario=c))
    return rows

def write_recording_batch(template, root):
    root=Path(root); directory=root/"configs"
    path=directory/"recording_batch_b003_coverage_v1.json"
    rows=make_panel(template,split="train")+make_panel(template,split="validation")
    files=[directory/("lotus_b003_"+r["id"].replace("-","_")+".json") for r in rows]
    if path.exists() or any(p.exists() for p in files):
        raise FileExistsError("Preserve the existing frozen coverage assignment")
    directory.mkdir(parents=True,exist_ok=True)
    tasks=[]
    counters={"train":0,"validation":0}
    for row,file in zip(rows,files):
        write_json(file,row["scenario"])
        counters[row["split"]]+=1
        code=("T" if row["split"]=="train" else "V")+str(counters[row["split"]]).zfill(2)
        tasks.append(dict(id=code,title=code+" · "+row["title"],scenario=file.stem,
                          seed=row["seed"],split=row["split"],instruction=row["instruction"]+
                          " 无需凑固定时长；出现任务完成后确认保存。失败或失去鼠标控制时放弃本段。",
                          scenario_hash=digest(row["scenario"]),file_sha256=sha256(file)))
    write_json(path,dict(schema="valorant-recording-batch-v1",source_type="human_practice",id=BATCH_ID,
                         title="B003 状态覆盖短题",view_policy="moderate_offset_v1",
                         counts=counters,tasks=tasks))
    return path

