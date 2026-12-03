"""Explicitly admitted coverage + retained data, without relabeling or frame copies.

Only episode order changes. Each episode keeps its original chronological RGB,
actual actions, expert mask and replay context. Validation stays out of learning.
"""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import shutil
from ..dataset import sha256,write_json
from ..scenario import digest
from .data import SequenceDataset


def _checked(path, expected):
    data=SequenceDataset(path,split="train")
    if data.manifest["identity_sha256"]!=expected:raise ValueError("Dataset identity mismatch")
    rows=data.manifest["episodes"]
    if any(e["split"] not in ("train","validation") for e in rows):raise ValueError("Unusable partition")
    if len({e["id"] for e in rows})!=len(rows):raise ValueError("Repeated episode")
    if any(e["split"]=="validation" for e in rows):SequenceDataset(path,split="validation")
    for i,row in enumerate(data.episodes):
        a=data.arrays(i)
        if int((a["expert"] & a["valid"]).sum())!=row["expert_steps"]:raise ValueError("Expert count mismatch")
    return data.manifest


def _copy_link(source, target):
    try:os.link(source,target)
    except OSError:shutil.copyfile(source,target)


def compose_coverage(old, new, output, *, old_sha256, new_sha256,
                     approved_new_train_ids, max_new_fraction=.35, max_bytes=8*1024**3):
    old,new,output=map(Path,(old,new,output))
    if output.exists():raise FileExistsError("Preserve prior mixture")
    if not 0<max_new_fraction<.5 or not 1<=max_bytes<=64*1024**3:raise ValueError("Bounded old-majority mixture required")
    retained=_checked(old,old_sha256);additional=_checked(new,new_sha256)
    selected=set(approved_new_train_ids)
    if not selected or len(selected)!=len(approved_new_train_ids):raise ValueError("Explicit unique admitted IDs required")
    fresh=[e for e in additional["episodes"] if e["id"] in selected]
    if ({e["id"] for e in fresh}!=selected or any(e["split"]!="train" or e["expert_steps"]<=0 for e in fresh)):
        raise ValueError("Only admitted new train expert episodes may enter")
    for key in ("id","source_fingerprint","recording_session_id"):
        if {e[key] for e in retained["episodes"]}&{e[key] for e in fresh}:raise ValueError("New coverage overlaps retained data")
    old_train=[e for e in retained["episodes"] if e["split"]=="train"]
    old_n=sum(e["expert_steps"] for e in old_train);new_n=sum(e["expert_steps"] for e in fresh)
    fraction=new_n/(old_n+new_n)
    if fraction>max_new_fraction:raise ValueError("Coverage would exceed frozen old-majority cap")
    # Balance exposure across an epoch, while preserving complete trajectories.
    pools=[old_train,fresh];index=[0,0];seen=[0,0];totals=[old_n,new_n];ordered=[]
    while any(index[i]<len(pools[i]) for i in (0,1)):
        available=[i for i in (0,1) if index[i]<len(pools[i])]
        i=min(available,key=lambda k:seen[k]/totals[k]);entry=pools[i][index[i]]
        ordered.append(entry);index[i]+=1;seen[i]+=entry["expert_steps"]
    ordered += [e for e in retained["episodes"] if e["split"]=="validation"]
    pairs=[((new if e["id"] in selected else old)/e["id"]/name,output/e["id"]/name)
           for e in ordered for name in e["files"]]
    required=sum(p.stat().st_size for p,_ in pairs)
    if required>max_bytes:raise ValueError("Mixture exceeds disk budget")
    output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output.parent).free<required+64*1024**2:raise ValueError("Insufficient disk headroom")
    output.mkdir()
    for source,target in pairs:
        target.parent.mkdir(exist_ok=True);_copy_link(source,target)
    result=copy.deepcopy(retained);result.pop("identity_sha256")
    result["episodes"]=copy.deepcopy(ordered)
    result["coverage"]=dict(schema="b003-coverage-mixture-v1",old_dataset=old_sha256,new_dataset=new_sha256,
        approved_new_train_ids=sorted(selected),old_expert_frames=old_n,new_expert_frames=new_n,
        new_expert_fraction=fraction,max_new_fraction=max_new_fraction,
        order="whole-episode proportional interleave; chronological frames and context unchanged",
        validation="retained validation unchanged; new validation excluded from this mixture")
    result["derived_bytes"]=required;result["raw_bytes_budget"]=max_bytes
    result["identity_sha256"]=digest(result);write_json(output/"manifest.json",result)
    return result


def compose_features(mixed, old_features, new_features, output, *, max_bytes=4*1024**3):
    """Reuse matching frozen vision features; do not recalculate retained pixels."""
    mixed,old_features,new_features,output=map(Path,(mixed,old_features,new_features,output))
    if output.exists():raise FileExistsError("Preserve prior cache")
    m=json.loads((mixed/"manifest.json").read_text(encoding="utf-8"))
    if digest({k:v for k,v in m.items() if k!="identity_sha256"})!=m["identity_sha256"]:raise ValueError("Changed mixture")
    coverage=m["coverage"];caches=[]
    for directory,identity in [(old_features,coverage["old_dataset"]),(new_features,coverage["new_dataset"])]:
        c=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        if digest({k:v for k,v in c.items() if k!="identity_sha256"})!=c["identity_sha256"] or c["dataset"]!=identity:
            raise ValueError("Cache source identity mismatch")
        caches.append(c)
    if caches[0]["encoder"]!=caches[1]["encoder"]:raise ValueError("Visual weights/preprocessing changed")
    fresh=set(coverage["approved_new_train_ids"]);entries={};sources={}
    for e in m["episodes"]:
        if e["split"]!="train":continue
        which=int(e["id"] in fresh);c=caches[which]
        entry=c["episodes"][e["id"]];name=entry["file"]
        if Path(name).name!=name or any(x in name for x in ('/','\\','..')):raise ValueError("Unsafe cache name")
        src=(new_features if which else old_features)/name
        if sha256(src)!=entry["sha256"]:raise ValueError("Changed feature cache")
        target=e["id"]+".npy";sources[target]=src
        entries[e["id"]]=dict(file=target,sha256=entry["sha256"])
    required=sum(src.stat().st_size for src in sources.values())
    if not 1<=max_bytes<=64*1024**3 or required>max_bytes:raise ValueError("Cache disk budget exceeded")
    output.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(output.parent).free<required+64*1024**2:raise ValueError("Insufficient cache headroom")
    output.mkdir()
    for name,src in sources.items():_copy_link(src,output/name)
    result=dict(schema="valorant-sequence-features-v1",dataset=m["identity_sha256"],encoder=caches[0]["encoder"],
                episodes=entries,reused_from=[c["identity_sha256"] for c in caches])
    result["identity_sha256"]=digest(result);write_json(output/"manifest.json",result)
    return result
