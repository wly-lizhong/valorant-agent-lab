"""Diagnostic-only head capacity on two newly verified TRAIN return suffixes."""
import argparse,json,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for k in ('root','manifest','parent','feature-cache','cache-source','output','admission'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('manifest-sha','parent-sha','admission-sha'):p.add_argument('--'+k,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh diagnostic output required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.correction_admission import verify_correction_admission
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.retained_heads import initialize_candidate
    from valorant_lab.navigation.travel import frozen_digest
    from valorant_lab.navigation.policy import masked_bc_loss
    if file_sha(a.manifest)!=a.manifest_sha or file_sha(a.parent)!=a.parent_sha:raise ValueError('Frozen inputs differ')
    if not torch.cuda.is_available():raise RuntimeError('Cloud GPU required')
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    start=time.monotonic();a.output.mkdir();save=lambda n,v:atomic_json(a.output/n,v)
    updates=presentations=0
    try:
        data=NavigationDataset(a.manifest,cache_mib=0);added,admission=verify_correction_admission(data,a.admission,a.admission_sha)
        ids=[i for i in added if data.episodes[i]['id'].startswith('correction-r56collection-')]
        if len(ids)!=2 or sum(data.episodes[i]['expert_frames'] for i in ids)!=208:raise ValueError('Exact new two suffixes required')
        parent=load_direct_policy(a.parent,a.parent_sha,'cpu');model,receipt=initialize_candidate(parent,627321);del parent
        model.to('cuda');frozen=frozen_digest(model);features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
        view=ValidatedBatchView(data,cache_mib=256);weights={e['family']:1. for e in data.episodes};group=[]
        for i in sorted(ids):
            d=view.episode(i);indices=np.flatnonzero(d['expert']&d['valid']);lo=int(indices[0]);hi=lo+20
            if len(indices)<20 or not (d['expert'][lo:hi]&d['valid'][lo:hi]).all() or d['previous_actions'][lo,0]!=2:
                raise ValueError('Consecutive actual return labels required')
            group.append((i,lo,hi))
        recipe=dict(diagnostic_only=True,parent_sha256=a.parent_sha,manifest_sha256=a.manifest_sha,
            admission=admission,selected=[data.episodes[i]['id'] for i in sorted(ids)],windows=group,
            distinct_expert_frames=40,max_updates=128,max_presentations=5120,max_seconds=180,
            learning_rate=.001,weight_decay=.01,clip_grad_norm=1.,seed=627321,old_retention=False,
            parameter_scope=receipt,full_actual_prefix=True,expert_mask_unchanged=True,
            limitation='Intentionally overfit capacity check; no gameplay, no deployable candidate')
        save('frozen.json',recipe)
        def evaluate():
            all_rows=[];correct=np.zeros(4,int);total=0
            with torch.no_grad():
                model.eval()
                for item in group:
                    warm,b=batch_arrays(view,features,[item],weights,memory_only_warmup=True,event_weight=8)
                    warm,b=move(warm,'cuda'),move(b,'cuda');state=warm_memory(model,warm) if warm['valid'].shape[1] else None
                    out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True)
                    labels=b['actions'][0].cpu().numpy();pred=out.actions[0].cpu().numpy();total+=len(labels);correct+=(labels[:,:4]==pred[:,:4]).sum(0)
                    all_rows.append(dict(id=data.episodes[item[0]]['id'],start=item[1],labels=labels.tolist(),predictions=pred.tolist()))
            edges=[row['predictions'][0][0]==0 and row['predictions'][0][3]<4 for row in all_rows]
            turns=[q[0]==0 and q[3]<4 for row in all_rows for q in row['predictions'][:5]]
            return dict(updates=updates,presentations=presentations,head_correct=correct.tolist(),frames=total,
                edges=edges,first_five_stop_left=sum(turns),rows=all_rows,elapsed_seconds=time.monotonic()-start,
                gate=bool(all(edges) and sum(turns)>=8 and correct[0]>=36 and correct[3]>=32))
        history=[evaluate()];save('history.json',history)
        opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=.001,weight_decay=.01)
        for _ in range(128):
            if time.monotonic()-start>=180:break
            warm,b=batch_arrays(view,features,group,weights,memory_only_warmup=True,event_weight=8)
            warm,b=move(warm,'cuda'),move(b,'cuda');state=warm_memory(model,warm) if warm['valid'].shape[1] else None
            model.train();opt.zero_grad(set_to_none=True)
            out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
            loss=masked_bc_loss(out,b['actions'],b['expert'],b['valid'],b['weights'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite diagnostic loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite diagnostic gradient')
            opt.step();updates+=1;presentations+=int((b['expert']&b['valid']).sum());torch.cuda.synchronize()
            if updates%16==0:
                entry=evaluate();entry.update(loss=float(loss.detach()),gradient_norm=float(norm));history.append(entry);save('history.json',history)
                if entry['gate']:break
        if history[-1]['updates']!=updates:history.append(evaluate())
        assert presentations<=5120 and updates<=128 and frozen_digest(model)==frozen and file_sha(a.parent)==a.parent_sha
        checkpoint=a.output/'diagnostic-only.pt'
        torch.save(dict(schema='navigation-fit-diagnostic-v1',model=model.state_dict(),architecture=model.architecture,recipe=recipe,updates=updates),checkpoint)
        save('result.json',dict(status='complete',diagnostic_only=True,updates=updates,presentations=presentations,
            gate=history[-1]['gate'],before=history[0],after=history[-1],frozen_parameters_unchanged=True,
            checkpoint_sha256=file_sha(checkpoint),elapsed_seconds=time.monotonic()-start,engine_games=0))
    except BaseException:
        (a.output/'first-error.txt').write_text(traceback.format_exc())
        # Preserve the only current weights and exact update count if reporting
        # fails after optimization. Never deploy this diagnostic checkpoint.
        if updates and 'model' in locals():
            torch.save(dict(schema='navigation-fit-diagnostic-v1',model=model.state_dict(),
                architecture=model.architecture,updates=updates,presentations=presentations,
                failure=True),a.output/'diagnostic-failed.pt')
        raise


if __name__=='__main__':main()
