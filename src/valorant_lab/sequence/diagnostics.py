"""Bounded, read-only diagnostics for teacher/execution gaps; never creates labels."""
from pathlib import Path
import time
import numpy as np
import torch
from ..dataset import write_json, sha256
from .data import SequenceDataset
from .cache import FeatureCache
from .contract import ACTION_NAMES, ACTION_SIZES, NOOP, FIRE
from .training import load_policy


@torch.no_grad()
def diagnose(checkpoint, dataset, features, output, *, device="cpu", max_frames=4096, max_seconds=300):
    if not 1 <= max_frames <= 20000 or not 1 <= max_seconds <= 1800:
        raise ValueError("Bounded diagnostics required")
    output=Path(output)
    if output.exists(): raise FileExistsError("Preserve prior diagnostics")
    model,saved=load_policy(checkpoint,device)
    data=SequenceDataset(dataset)
    cache=FeatureCache(features,data,model)
    torch.set_num_threads(4)
    start=time.monotonic(); deadline=start+max_seconds
    variants={name:{"histograms":[np.zeros(n,np.int64) for n in ACTION_SIZES],
                    "correct":np.zeros(8,np.int64),"transition_correct":np.zeros(8,np.int64)}
              for name in ("recorded_previous","predicted_previous","noop_previous","zero_memory")}
    labels=[np.zeros(n,np.int64) for n in ACTION_SIZES]
    transitions=np.zeros(8,np.int64); frames=experts=0; checkpoints=[]; encode_error=0.
    goal=torch.zeros(1,dtype=torch.long,device=device)
    neutral=torch.tensor(NOOP,device=device)[None]
    for index,episode in enumerate(data.episodes):
        raw=data.arrays(index); state=None; predicted_prior=neutral.clone()
        encoded=cache.arrays[episode["id"]]
        for step in range(episode["steps"]):
            if frames>=max_frames or time.monotonic()>=deadline: break
            x=torch.from_numpy(np.array(encoded[step]))[None].to(device)
            if step<4:
                pixels=torch.from_numpy(np.array(raw["frames"][step])).permute(2,0,1)[None].to(device)
                encode_error=max(encode_error,float((model.encode(pixels)-x).abs().max()))
            state=model.memory(x,state)
            actual=np.array(raw["actions"][step-1]) if step else np.array(NOOP)
            previous=torch.as_tensor(actual,device=device)[None]
            expert=bool(raw["expert"][step] and raw["valid"][step])
            rows={}
            for name in variants:
                prior=predicted_prior if name=="predicted_previous" else neutral if name=="noop_previous" else previous
                memory=torch.zeros_like(state[0]) if name=="zero_memory" else state[0]
                logits,prediction=model.decoder(memory,prior,goal)
                rows[name]={"actions":prediction[0].cpu().numpy(),
                            "forward_probability":logits[0].softmax(-1)[0].cpu().tolist(),
                            "fire_probability":float(logits[FIRE].softmax(-1)[0,1])}
                if name=="predicted_previous":
                    # Replay prefix remains actual context. This counterfactual only
                    # replaces previous actions after the expert boundary; its images
                    # are still recorded, so it is explicitly NOT a physical rollout.
                    predicted_prior=prediction if expert else torch.as_tensor(np.array(raw["actions"][step]),device=device)[None]
            frames+=1
            if not expert: continue
            target=np.array(raw["actions"][step]); change=target!=actual
            experts+=1; transitions+=change
            for head,n in enumerate(ACTION_SIZES): labels[head][target[head]]+=1
            for name,row in rows.items():
                item=variants[name]; prediction=row["actions"]
                item["correct"]+=prediction==target
                item["transition_correct"]+=(prediction==target)&change
                for head,n in enumerate(ACTION_SIZES): item["histograms"][head][prediction[head]]+=1
            if (step==0 or change[0] or change[FIRE]) and len(checkpoints)<64:
                checkpoints.append({"episode":episode["id"],"step":step,"label":target.tolist(),
                    "previous":actual.tolist(),"variants":{name:{**row,"actions":row["actions"].tolist()} for name,row in rows.items()}})
        if frames>=max_frames or time.monotonic()>=deadline: break
    result={"schema":"valorant-sequence-diagnostic-v1","checkpoint_sha256":sha256(Path(checkpoint)),
        "training_updates":saved["progress"]["updates"],"dataset":data.manifest["identity_sha256"],
        "frames":frames,"expert_frames":experts,"action_names":list(ACTION_NAMES),
        "label_histograms":[v.tolist() for v in labels],"transition_counts":transitions.tolist(),
        "raw_vs_cache_max_abs":encode_error,"variants":{},"transition_samples":checkpoints,
        "seconds":time.monotonic()-start,"closed_loop":False,"training_updates_performed":0,
        "limitations":"Counterfactual previous actions/zero memory on fixed recorded images; not executable trajectories or causal proof.",
        "completed":frames==sum(e["steps"] for e in data.episodes)}
    for name,item in variants.items():
        result["variants"][name]={"accuracy":(item["correct"]/max(experts,1)).tolist(),
            "transition_accuracy":(item["transition_correct"]/np.maximum(transitions,1)).tolist(),
            "histograms":[v.tolist() for v in item["histograms"]]}
    write_json(output,result)
    return result
