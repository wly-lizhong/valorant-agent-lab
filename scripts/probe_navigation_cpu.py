"""Bounded cloud-CPU risk probe; does not qualify a low-end Windows target."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from valorant_lab.navigation.learned import load_navigation_policy
from valorant_lab.navigation.data import NavigationDataset


def main():
    p=argparse.ArgumentParser()
    for name in ('checkpoint','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();began=time.monotonic();data=NavigationDataset(a.manifest,split='train')
    episode=max(range(len(data.episodes)),key=lambda i:data.episodes[i]['frames'])
    d=data.episode(episode);n=min(80,len(d['rgb']))
    tensors=[torch.as_tensor(np.array(d[k][:n],copy=True)) for k in ('rgb','minimap','goals','previous_actions','dt')]
    rgb,mm,goals,prev,dt=tensors
    rgb=rgb.permute(0,3,1,2)[None];mm=mm.permute(0,3,1,2)[None]
    goals=goals[None].float();prev=prev[None].long();dt=dt[None,:,None].float()
    model,sha=load_navigation_policy(a.checkpoint,'cpu');rows=[];reference=None
    for threads in (1,2,4):
        torch.set_num_threads(threads);state=None;times=[];actions=[]
        with torch.inference_mode():
            model(rgb[:,:1],mm[:,:1],goals[:,:1],prev[:,:1],dt[:,:1])
            for i in range(n):
                if time.monotonic()-began>110:raise TimeoutError('CPU probe bound')
                start=time.perf_counter()
                out=model(rgb[:,i:i+1],mm[:,i:i+1],goals[:,i:i+1],prev[:,i:i+1],dt[:,i:i+1],state=state)
                state=out.state;actions.append(out.actions.tolist());times.append((time.perf_counter()-start)*1000)
        if reference is None:reference=actions
        rows.append({'threads':threads,'frames':n,'model_ms_p50_p95_p99':np.percentile(times,[50,95,99]).tolist(),
                     'actions_identical_to_one_thread':actions==reference})
    a.output.write_text(json.dumps({'status':'complete','checkpoint_sha256':sha,'rows':rows,
        'learning_updates':0,'wall_seconds':time.monotonic()-began,
        'scope':'cloud CPU model-only; excludes localization, render, RPC; NOT low-end Windows qualification'},indent=2))


if __name__=='__main__':main()
