"""Bounded auxiliary visual adaptation with old-data rehearsal.

No policy, action decoder, recurrent state or encoder updates. The rollout
corpus is intentionally incompatible with expert action datasets.
"""
from pathlib import Path
import argparse, json, time, traceback
import numpy as np
import torch
from torch.nn import functional as F
from ..dataset import sha256, write_json
from ..scenario import digest
from .data import SequenceDataset
from .cache import FeatureCache, encoder_identity
from .training import load_policy
from .candidate_aim import CandidateAimReadout, RESIDUAL_SCALE
from .candidate_readout import candidate_vectors
from .candidate_training import partition_samples, aim_supervision, classification_report, aim_report
from .auxiliary_visual import load_bundle


def validate_adaptation(c):
    if (c.get("schema") != "auxiliary-aim-adaptation-v1"
            or c.get("proposal_mode") != "all_components" or c.get("residual_scale") != RESIDUAL_SCALE
            or c.get("old_fraction") != .5 or c.get("batch_size") != 64):
        raise ValueError("Explicit fixed auxiliary adaptation contract required")
    for name, limit in (("max_updates",128),("max_presentations",8192),("max_seconds",180)):
        if type(c[name]) is not int or not 1 <= c[name] <= limit:
            raise ValueError("Bounded " + name)
    if not 0 < c["learning_rate"] <= .0001 or c["localization_weight"] != .25:
        raise ValueError("Conservative frozen single recipe required")
    if c.get("negative_sampling", "uniform") not in ("uniform", "uniform_plus_initial_hard_v1"):
        raise ValueError("Explicit versioned negative sampling required")


def rehearsal_features(recipe, policy):
    """Reuse verified old expert pixels/features, with the old partition intact."""
    for name, key in (("samples","samples_sha256"),("proofs","proofs_sha256")):
        if sha256(Path(recipe[name])) != recipe[key]:
            raise ValueError("Old supervision identity changed")
    samples = json.loads(Path(recipe["samples"]).read_text())
    proofs = json.loads(Path(recipe["proofs"]).read_text())
    arrays, caches, source_by_id = {}, {}, {}
    for source in recipe["sources"]:
        path = str(Path(source["dataset"]))
        data = SequenceDataset(path, split="train")
        if not any(p.get("dataset")==path and p.get("identity")==data.manifest["identity_sha256"] for p in proofs):
            raise ValueError("Old dataset not in verified proof")
        cache = FeatureCache(source["features"], data, policy)
        for i, e in enumerate(data.episodes):
            if e["id"] in arrays:
                raise ValueError("Duplicate old source")
            arrays[e["id"]] = data.arrays(i)
            caches[e["id"]] = cache.arrays[e["id"]]
            source_by_id[e["id"]] = path
    holdout = partition_samples(samples, set(recipe["holdout_episodes"]), arrays)
    for eid in arrays:
        p = next(p for p in proofs if p.get("episode")==eid)
        row = next(r for r in samples if r["episode"]==eid)
        raw = Path(row["raw"])
        if (sha256(raw/"episode.json") != p["metadata_sha256"]
                or sha256(raw/"diagnostics.jsonl") != p["diagnostics_sha256"]
                or p.get("projection") != "actual_rendered_head_LOS_v1"
                or sha256(Path(p["replay_trace"])) != p["replay_sha256"]):
            raise ValueError("Old rendered-label proof changed")
    base, target, scale = aim_supervision(samples, arrays)
    features = []
    with torch.inference_mode():
        for start in range(0, len(samples), 64):
            group = samples[start:start+64]; pixels=[]; spatial=[]
            for row in group:
                eid, i = row["episode"], row["index"]
                a = arrays[eid]
                if (row["dataset"] != source_by_id[eid] or not 0<=i<len(a["expert"])
                        or not (a["expert"][i] and a["valid"][i])):
                    raise ValueError("Nonexpert context cannot join old action-derived rehearsal")
                pixels.append(a["frames"][i]); spatial.append(caches[eid][i])
            rgb = torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to("cuda")
            encoded = torch.from_numpy(np.stack(spatial)).to("cuda")
            boxes = torch.tensor([r["box"] for r in group], device="cuda")
            features.append(candidate_vectors(encoded, rgb, boxes).cpu().numpy())
    return np.concatenate(features), samples, holdout, (base,target,scale)


def sampling_pools(labels, holdout, new_start, initial_probabilities=None):
    """Build once; avoid a GPU nonzero/synchronization for every update."""
    groups=[]
    if initial_probabilities is not None:
        if (initial_probabilities.shape != labels.shape
                or initial_probabilities.device != labels.device
                or not torch.isfinite(initial_probabilities).all()
                or torch.any((initial_probabilities < 0) | (initial_probabilities > 1))):
            raise ValueError("Frozen initial probabilities must match samples")
    for start,end in ((0,new_start),(new_start,len(labels))):
        mask = torch.arange(len(labels),device=labels.device)
        available=(mask>=start)&(mask<end)&~holdout
        for label in (1,0):
            ids=torch.where(available&(labels==label))[0]
            if not len(ids):
                raise ValueError("Both labels in old and new fit partitions required")
            groups.append(ids)
    if initial_probabilities is not None:
        # Mine only the already filtered training negative pools. Never mine
        # held-out mistakes or refresh this set based on later checkpoints.
        for uniform in (groups[1], groups[3]):
            hard = uniform[initial_probabilities[uniform] >= .5]
            groups.append(hard if len(hard) else uniform)
    return groups


def mixed_indices(groups, rng):
    """Equal old/new and positive/negative, excluding held-out origins."""
    if len(groups) == 4:
        plan = [(i,16) for i in range(4)]
    elif len(groups) == 6:
        plan = [(0,16),(1,8),(4,8),(2,16),(3,8),(5,8)]
    else:
        raise ValueError("Expected four uniform or six hard-negative pools")
    return torch.cat([groups[i][torch.randint(len(groups[i]),(count,),device=groups[i].device,generator=rng)]
                      for i,count in plan])


def adapt_aim(config, output):
    validate_adaptation(config)
    out, parent, initial_path = Path(output),Path(config["parent"]),Path(config["initializer"])
    if out.exists() or out.resolve() in (parent.parent.resolve(), initial_path.parent.resolve()):
        raise FileExistsError("Independent fresh candidate output required")
    for p,key in ((parent,"parent_sha256"),(initial_path,"initializer_sha256"),
                  (Path(config["old_recipe"]),"old_recipe_sha256")):
        if sha256(p)!=config[key]:
            raise ValueError("Frozen adaptation input changed")
    out.mkdir(parents=True);write_json(out/"config.json",config)
    updates=presentations=0;begun=time.monotonic()
    try:
        torch.set_num_threads(4);torch.manual_seed(config["seed"])
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available():raise RuntimeError("Cloud GPU required")
        policy=load_policy(parent,"cuda")[0].eval()
        for p in policy.parameters():p.requires_grad_(False)
        encoder=encoder_identity(policy)
        initial=torch.load(initial_path,map_location="cpu",weights_only=True)
        if (initial.get("schema")!="visible-candidate-aim-v1" or initial["encoder"]!=encoder
                or initial["config"].get("residual_scale")!=RESIDUAL_SCALE):
            raise ValueError("Retained initializer is not the matching aim model")
        old_recipe=json.loads(Path(config["old_recipe"]).read_text())
        if old_recipe["parent_sha256"]!=config["parent_sha256"]:
            raise ValueError("Rehearsal encoder parent differs")
        old,old_rows,old_hold,old_aim=rehearsal_features(old_recipe,policy)
        new,new_rows,new_hold=load_bundle(config["rollouts"],config["rollouts_sha256"],
                                         encoder=encoder,parent_sha256=config["parent_sha256"])
        if any(r["episode"] in old_recipe["holdout_episodes"] and not h for r,h in zip(new_rows,new_hold)):
            raise ValueError("Old holdout leaked through rollout")
        # Only image dimensions are needed by the shared supervision validator.
        shapes={r["episode"]:{"frames":np.empty((0,144,256,3),np.uint8)} for r in new_rows}
        new_aim=aim_supervision(new_rows,shapes)
        rows=old_rows+new_rows
        hold=np.concatenate((old_hold,new_hold));is_new=np.arange(len(rows))>=len(old)
        x=torch.from_numpy(np.concatenate((old,new))).to("cuda")
        y=torch.tensor([r["label"] for r in rows],device="cuda",dtype=torch.float32)
        h=torch.tensor(hold,device="cuda")
        base,target,scale=[torch.from_numpy(np.concatenate((a,b))).to(device="cuda",dtype=torch.float32)
                           for a,b in zip(old_aim,new_aim)]
        head=CandidateAimReadout().cuda();head.load_state_dict(initial["readout"],strict=True)
        def metrics():
            with torch.inference_mode():
                logits,residual=head.outputs(x)
                p=logits.sigmoid().cpu().numpy();aim=(base+residual*scale).cpu().numpy()
            labels=y.cpu().numpy();targets=target.cpu().numpy()
            return {name:dict(classification=classification_report(p,labels,rows,mask),
                              localization=aim_report(aim,targets,labels,mask))
                    for name,mask in (("old_fit",~is_new&~hold),("old_holdout",~is_new&hold),
                                      ("rollout_fit",is_new&~hold),("rollout_holdout",is_new&hold))}
        before=metrics()
        optimizer=torch.optim.Adam(head.parameters(),lr=config["learning_rate"])
        rng=torch.Generator(device="cuda").manual_seed(config["seed"])
        # Validate all four sampling groups before the first update.
        initial_probabilities = None
        negative_sampling = config.get("negative_sampling", "uniform")
        if negative_sampling == "uniform_plus_initial_hard_v1":
            with torch.inference_mode():
                initial_probabilities = head(x).sigmoid().detach()
        pools=sampling_pools(y,h,len(old),initial_probabilities)
        sampling_report = dict(mode=negative_sampling, frozen_before_updates=True,
                               old_new_presentations_per_batch=[32,32], positive_negative_per_batch=[32,32])
        if initial_probabilities is not None:
            sampling_report["initial_fit_hard_negative_counts"] = [
                int((initial_probabilities[pools[i]] >= .5).sum()) for i in (1,3)]
            sampling_report["negative_uniform_hard_per_domain"] = [8,8]
        torch.cuda.synchronize();train_begin=time.monotonic();losses=[]
        head.train()
        while updates<config["max_updates"] and presentations+64<=config["max_presentations"]:
            if time.monotonic()-train_begin>=config["max_seconds"]:break
            ids=mixed_indices(pools,rng)
            logits,residual=head.outputs(x[ids]);positive=y[ids]==1
            predicted=base[ids]+residual*scale[ids]
            loss=F.binary_cross_entropy_with_logits(logits,y[ids])+config["localization_weight"]*F.smooth_l1_loss(predicted[positive],target[ids][positive],beta=2.)
            if not torch.isfinite(loss):raise ValueError("Nonfinite auxiliary loss")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
            updates+=1;presentations+=64;losses.append(float(loss.detach()))
            if updates%32==0:write_json(out/"status.json",dict(phase="learning",updates=updates,presentations=presentations))
        torch.cuda.synchronize();train_seconds=time.monotonic()-train_begin
        head.eval();after=metrics();checkpoint=out/"readout-final.pt"
        torch.save(dict(schema="visible-candidate-aim-v1",readout={k:v.cpu() for k,v in head.state_dict().items()},
                        encoder=encoder,parent_sha256=config["parent_sha256"],config=config,
                        updates=updates,presentations=presentations),checkpoint)
        if sha256(parent)!=config["parent_sha256"] or sha256(initial_path)!=config["initializer_sha256"]:
            raise ValueError("Retained model changed")
        result=dict(status="completed",updates=updates,presentations=presentations,policy_updates=0,
                    encoder_updates=0,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                    initializer_sha256=config["initializer_sha256"],before=before,after=after,
                    selection="Final only; fixed 0.5; no dev/test training",not_promoted=True,
                    train_seconds=train_seconds,wall_seconds=time.monotonic()-begun,
                    config_sha256=digest(config),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    sample_counts=dict(old=len(old),rollout=len(new),old_holdout=int(old_hold.sum()),rollout_holdout=int(new_hold.sum())),
                    sampling=sampling_report)
        write_json(out/"result.json",result);return result
    except BaseException as e:
        write_json(out/"first-error.json",dict(error=repr(e),traceback=traceback.format_exc(),updates=updates,presentations=presentations))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();print(json.dumps(adapt_aim(json.loads(args.config.read_text()),args.output)))


if __name__=="__main__":main()

