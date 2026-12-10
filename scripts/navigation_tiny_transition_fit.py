"""Overfit a tiny TRAIN-only transition set to test expression, never promote it."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for key in ('root','manifest','feature-cache','cache-source','parent','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--parent-sha',required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Isolated diagnostic output required')
    import numpy as np,torch
    from torch.nn import functional as F
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.training import reuse_features,batch_arrays,move,warm_memory,atomic_json
    from valorant_lab.navigation.batch_view import ValidatedBatchView
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.state_action_residual import initialize_candidate
    torch.set_num_threads(4);torch.manual_seed(627321);torch.cuda.manual_seed_all(627321)
    start=time.monotonic();a.output.mkdir();data=NavigationDataset(a.manifest,cache_mib=0)
    if any(e['split']!='train' for e in data.episodes):raise ValueError('Train only')
    parent=load_direct_policy(a.parent,a.parent_sha,'cpu');model,transfer=initialize_candidate(parent,627321)
    model.to('cuda');features=reuse_features(model,data,a.feature_cache,a.cache_source,a.root)
    indices=[i for i,e in enumerate(data.episodes) if e['id'].startswith(('correction-r42collection-','correction-r56collection-'))]
    if len(indices)!=4:raise ValueError('Exactly two older and two new transition trajectories required')
    windows=[]
    for i in indices:
        d=data.episode(i);lo=int(np.flatnonzero(d['expert']&d['valid'])[0]);hi=min(lo+40,len(d['expert']))
        windows.append((i,lo,hi))
    weights={e['family']:1. for e in data.episodes}
    view=ValidatedBatchView(data,cache_mib=512)
    warm,b=batch_arrays(view,features,windows,weights,memory_only_warmup=True)
    warm,b=move(warm,'cuda'),move(b,'cuda')
    with torch.no_grad():state=warm_memory(model,warm)
    mask=b['expert']&b['valid'];params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=.01);history=[];updates=0
    frozen=dict(schema='diagnostic-tiny-transition-fit-v1',parent_sha256=a.parent_sha,manifest_sha256=file_sha(a.manifest),
                windows=[dict(id=data.episodes[i]['id'],start=lo,end=hi) for i,lo,hi in windows],
                max_updates=256,max_seconds=240,learning_rate=.001,expert_frames=int(mask.sum()),
                candidate_export=False,full_old_skill_retention=False,transfer=transfer,
                purpose='Expression/optimization test only; overfit is intended, not navigation capability')
    atomic_json(a.output/'frozen.json',frozen)
    new_rows=torch.tensor([data.episodes[i]['id'].startswith('correction-r56collection-') for i in indices],device='cuda')
    passed=False
    for step in range(257):
        if time.monotonic()-start>240:break
        if step%16==0:
            with torch.inference_mode():
                model.eval();out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True)
                joint=(out.actions[...,:4]==b['actions'][...,:4]).all(-1)
                backward=mask&(b['actions'][...,0]==2)
                first=out.actions[new_rows,0,:4];target=b['actions'][new_rows,0,:4]
                passed=bool(joint[mask].float().mean()>=.99 and (first==target).all())
                row=dict(updates=updates,joint_correct=int((joint&mask).sum()),expert_frames=int(mask.sum()),
                         first_new_correct=int((first==target).all(-1).sum()),first_new_predictions=first.tolist(),
                         backward_correct=int((joint&backward).sum()),backward_frames=int(backward.sum()),passed=passed,
                         elapsed_seconds=time.monotonic()-start)
                history.append(row);atomic_json(a.output/'progress.json',row)
            if passed or step==256:break
        model.train();opt.zero_grad(set_to_none=True)
        out=model(b['features'],b['minimap'],b['goals'],b['previous'],b['dt'],state=state,valid=b['valid'],encoded=True,labels=b['actions'],travel_training=True)
        loss=sum((F.cross_entropy(z.flatten(0,1),b['actions'][...,i].flatten(),reduction='none').reshape(mask.shape)*mask).sum()/mask.sum()
                 for i,z in enumerate(out.logits))/4
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite tiny-fit loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):raise FloatingPointError('Non-finite tiny-fit gradient')
        opt.step();updates+=1
    if file_sha(a.parent)!=a.parent_sha:raise ValueError('Parent changed')
    if any(not torch.equal(value.cpu(),model.state_dict()[name].cpu()) for name,value in parent.state_dict().items()):
        raise ValueError('Diagnostic modified frozen base')
    atomic_json(a.output/'result.json',dict(status='complete',frozen=frozen,updates=updates,history=history,passed=passed,
                seconds=time.monotonic()-start,engine_games=0,candidate_checkpoint_saved=False,
                stop='tiny_expression_pass' if passed else 'bounded_expression_not_passed'))


if __name__=='__main__':main()
