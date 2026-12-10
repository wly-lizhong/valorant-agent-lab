"""Zero-update diagnosis of already approved TRAIN sequences and goal use.

Counterfactual goals are a sensitivity check, not new expert samples. Reports
teacher-forced and free action decoding separately; never modifies checkpoints.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from valorant_lab.navigation.data import NavigationDataset
from valorant_lab.navigation.learned import load_navigation_policy
from valorant_lab.navigation.observation import PublicObservation
from valorant_lab.navigation.localization import MinimapLocalizer
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.controller import VisualFollower


def main():
    p=argparse.ArgumentParser()
    for k in ('root','manifest','model','cache','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=120);a=p.parse_args()
    start=time.monotonic();torch.set_num_threads(4)
    model,sha=load_navigation_policy(a.model,'cuda');dataset=NavigationDataset(a.manifest,split='train')
    confusion={k:[np.zeros((n,n),int) for n in (3,3,3,9)] for k in ('teacher','free')}
    goal_rows=[]
    def tensor(x):return torch.as_tensor(np.array(x,copy=True),device='cuda')
    with torch.inference_mode():
        for i,e in enumerate(dataset.episodes):
            if time.monotonic()-start>a.seconds:raise TimeoutError('Conditioning diagnosis budget')
            d=dataset.episode(i);feature=np.load(a.cache/f'{i:04d}.npy',allow_pickle=False)
            state=None
            for lo in range(0,len(feature),40):
                hi=min(lo+40,len(feature));x=tensor(feature[lo:hi])[None];mm=tensor(d['minimap'][lo:hi].transpose(0,3,1,2))[None]
                goals=tensor(d['goals'][lo:hi])[None];prev=tensor(d['previous_actions'][lo:hi])[None];dt=tensor(d['dt'][lo:hi])[None,:,None]
                labels=tensor(d['actions'][lo:hi])[None];mask=d['expert'][lo:hi]&d['valid'][lo:hi]
                free=model(x,mm,goals,prev,dt,state=state,encoded=True)
                teacher=model(x,mm,goals,prev,dt,state=state,labels=labels,encoded=True);state=free.state
                for name,out in [('free',free),('teacher',teacher)]:
                    for head,logits in enumerate(out.logits):
                        actual=d['actions'][lo:hi,head][mask];pred=logits[0].argmax(-1).cpu().numpy()[mask]
                        np.add.at(confusion[name][head],(actual,pred),1)
            if i<12:
                import cv2
                cv2.setNumThreads(1);loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
                graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_v1.json')
                obs=PublicObservation(d['rgb'][0],d['minimap'][0],e['id'],0,1.,tuple(map(int,d['previous_actions'][0])),.05)
                cases=[]
                for target in graph.targets():
                    actor=VisualFollower(loc,graph);actor.set_goal(target);action,decision=actor.decide(obs)
                    if 'features' not in decision:continue
                    out=model(tensor(feature[:1])[None],tensor(d['minimap'][:1].transpose(0,3,1,2))[None],
                        tensor(decision['features'])[None,None],tensor(d['previous_actions'][:1])[None],tensor(np.array([[[.05]]],np.float32)),encoded=True)
                    cases.append({'target':target,'predicted':out.actions[0,0].cpu().tolist(),
                                  'reference_rule_action':action,'features':decision['features'].tolist()})
                goal_rows.append({'train_id':e['id'],'cases':cases,
                    'unique_predictions':len(set(tuple(c['predicted']) for c in cases)),
                    'unique_reference_actions':len(set(tuple(c['reference_rule_action']) for c in cases))})
    result={'kind':'navigation-train-only-conditioning-diagnostic','model_sha256':sha,'learning_updates':0,
        'seconds':time.monotonic()-start,'confusions':{k:[v.tolist() for v in vs] for k,vs in confusion.items()},
        'head_accuracy':{k:[float(np.trace(v)/max(1,v.sum())) for v in vs] for k,vs in confusion.items()},
        'same_image_different_goals':goal_rows,'limitation':'No new gameplay score; sensitivity is not a proof of causal reliance.'}
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('confusions','same_image_different_goals')}))


if __name__=='__main__':main()
