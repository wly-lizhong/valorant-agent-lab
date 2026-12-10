"""Isolated TRAIN input interventions, never executed or admitted as experts."""
import argparse,json,time
from pathlib import Path


def radial_goal(goal, scale):
    """Change only the public target, consistently in local and map coordinates."""
    import numpy as np
    goal=np.asarray(goal)
    if goal.shape!=(16,) or not np.isfinite(goal).all() or scale not in (.5,2.):
        raise ValueError('Explicit direct-goal-v1 radial diagnostic required')
    out=goal.copy();out[:3]*=scale
    out[7]=goal[5]+scale*(goal[7]-goal[5])
    out[8]=goal[6]+scale*(goal[8]-goal[6])
    return out


def main():
    p=argparse.ArgumentParser()
    for name in ('root','manifest','feature-cache','cache-source','models','expected','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--manifest-sha',required=True);p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    if a.output.exists() or not 1<=a.seconds<=180:raise ValueError('Fresh bounded diagnostic output required')
    import numpy as np,torch
    from valorant_lab.navigation.data import NavigationDataset,file_sha
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.training import reuse_features,atomic_json
    from valorant_lab.navigation.reference_retention import base_digest
    from valorant_lab.navigation.parking import PARKING_LOGIT
    torch.set_num_threads(4);started=time.monotonic()
    if file_sha(a.manifest)!=a.manifest_sha:raise ValueError('TRAIN manifest mismatch')
    data=NavigationDataset(a.manifest,cache_mib=0)
    if len(data.episodes)!=370 or any(e['split']!='train' for e in data.episodes):raise ValueError('Exact approved TRAIN inventory required')
    selected=[(i,e) for i,e in enumerate(data.episodes) if e['id'].startswith('correction-r90-')]
    if len(selected)!=7:raise ValueError('Seven exact real corrections required')
    cfg=json.loads(a.models.read_text());models={name:load_direct_policy(Path(v['path']),v['sha256'],'cuda').requires_grad_(False).eval() for name,v in cfg.items()}
    if len({base_digest(m) for m in models.values()})!=1:raise ValueError('Inherited visual/memory/conditions changed')
    expected={e['id']:e for e in json.loads(a.expected.read_text())}
    features=reuse_features(next(iter(models.values())),data,a.feature_cache,a.cache_source,a.root)
    a.output.mkdir();rows=[]
    def tensor(v):return torch.from_numpy(np.array(v,copy=True)).to('cuda')[None]
    with torch.inference_mode():
        for index,e in selected:
            d=data.episode(index);experts=np.flatnonzero(d['expert']&d['valid']);first=int(experts[0])
            parked=[int(j) for j in experts if not d['actions'][j,:2].any() and d['actions'][j,3]==4]
            points=[('first_expert',first)]+([('first_parking',parked[0])] if parked else [])
            for name,m in models.items():
                state=None;cursor=0
                for label,j in points:
                    if time.monotonic()-started>a.seconds:raise TimeoutError('Diagnostic budget reached')
                    for lo in range(cursor,j,40):
                        hi=min(lo+40,j)
                        out=m(tensor(features[index][lo:hi]).float(),tensor(d['minimap'][lo:hi].transpose(0,3,1,2)),tensor(d['goals'][lo:hi]).float(),tensor(d['previous_actions'][lo:hi]).long(),tensor(d['dt'][lo:hi,None]).float(),state=state,valid=tensor(d['valid'][lo:hi]),encoded=True)
                        state=out.state
                    original_state=state;original=None;actual_next=None
                    changes={
                        'actual':(d['goals'][j],d['previous_actions'][j]),
                        'previous_forward':(d['goals'][j],np.array([1,0,1,4,4,0,0,0])),
                        'previous_noop':(d['goals'][j],np.array([0,0,0,4,4,0,0,0])),
                        'public_target_twice_distance':(radial_goal(d['goals'][j],2.),d['previous_actions'][j]),
                        'public_target_half_distance':(radial_goal(d['goals'][j],.5),d['previous_actions'][j]),
                    }
                    for variant,(g,prev) in changes.items():
                        out=m(tensor(features[index][j:j+1]).float(),tensor(d['minimap'][j:j+1].transpose(0,3,1,2)),tensor(g[None]).float(),tensor(prev[None]).long(),tensor(d['dt'][j:j+1,None]).float(),state=original_state,valid=tensor(d['valid'][j:j+1]),encoded=True)
                        action=out.actions[0,0].cpu().tolist();logits=[v[0,0].cpu().tolist() for v in out.logits]
                        if variant=='actual':
                            original=out;actual_next=out.state
                            if label=='first_expert' and action!=expected[e['id']]['models'][name]['free']['first_expert_steps'][0]['prediction']:
                                raise ValueError('Actual full-prefix prediction differs from R91 evidence')
                        elif not all(torch.equal(x,y) for x,y in zip(out.state,original.state)):
                            raise ValueError('Input intervention changed recurrent history')
                        rows.append(dict(id=e['id'],point=label,frame=j,model=name,variant=variant,
                            visible_distance_m=float(g[2]*25),actual_previous=d['previous_actions'][j].tolist(),supplied_previous=prev.tolist(),
                            actual_expert_action=d['actions'][j].tolist(),action=action,logits=logits,
                            learned_parking_active=bool(out.parking_logits[0,0]>=PARKING_LOGIT),
                            executed=False,expert_label=False,train_eligible=False))
                    state=actual_next;cursor=j+1
    for name,v in cfg.items():
        if file_sha(Path(v['path']))!=v['sha256']:raise ValueError('Read-only model changed')
    atomic_json(a.output/'rows.json',rows)
    summary=[]
    for name in models:
        for point in ('first_expert','first_parking'):
            for variant in changes:
                chosen=[v for v in rows if v['model']==name and v['point']==point and v['variant']==variant]
                summary.append(dict(model=name,point=point,variant=variant,n=len(chosen),move=sum(v['action'][0]!=0 or v['action'][1]!=0 for v in chosen),full_noop=sum(v['action'][:4]==[0,0,0,4] for v in chosen),parking=sum(v['learned_parking_active'] for v in chosen)))
    atomic_json(a.output/'result.json',dict(status='complete',summary=summary,learning_updates=0,engine_games=0,
        manifest_sha256=a.manifest_sha,models=cfg,seconds=time.monotonic()-started,rows_sha256=file_sha(a.output/'rows.json'),
        limitation='Counterfactual public input sensitivity only. Not real executed history, expert labels, causality proof or model success. No diagnostic output is eligible for BC.'))


if __name__=='__main__':main()
