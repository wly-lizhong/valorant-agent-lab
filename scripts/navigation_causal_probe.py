"""No-update counterfactual inference on previously observed complete episodes.

Altered history/state/goal queries are diagnostic only, never game actions or
expert labels. The untouched causal replay must match its frozen probabilities.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for k in ('root','episodes','checkpoint','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    if a.output.exists() or not 0<a.seconds<=180:raise ValueError('Fresh bounded diagnostic required')
    import numpy as np
    import torch
    from PIL import Image,ImageDraw
    from valorant_lab.navigation.direct_actor import load_direct_policy
    from valorant_lab.navigation.observation import NOOP
    from valorant_lab.navigation.task import GoalSpec,direct_goal_features
    from valorant_lab.navigation.localization import PoseEstimate
    from valorant_lab.navigation.planning import CorridorGraph
    model=load_direct_policy(a.checkpoint,a.model_sha,'cuda');torch.set_num_threads(4)
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json')
    a.output.mkdir();began=time.monotonic();results=[];verified=0;images=[]
    def tensor(x):return torch.as_tensor(np.array(x,copy=True),device='cuda')
    def detail(out):return dict(action=out.actions[0,0,:4].cpu().tolist(),forward=out.logits[0][0,0].softmax(-1).cpu().tolist(),yaw=out.logits[3][0,0].softmax(-1).cpu().tolist())
    with torch.inference_mode():
        for name in ('dev-000','dev-001','dev-011','dev-013'):
            path=a.episodes/name
            with np.load(path/'trajectory.npz',allow_pickle=False) as archive:d={k:archive[k] for k in archive.files}
            assert not d['expert'].any()
            probabilities=json.loads((path/'probabilities.json').read_text());actors=json.loads((path/'actor.json').read_text())
            assert len(probabilities)==len(d['rgb']) and d['valid'].all()
            # First stationary and late stationary; first repeated direction
            # reversal and nearby frames. Selection uses no diagnostic truth.
            still=[i for i,r in enumerate(probabilities) if r['features'][2]*25>.8 and r['greedy'][:2]==[0,0] and r['greedy'][3]==4 and r['phase']==2]
            picks={0}
            if still:picks.update((still[0],min(still[0]+10,len(probabilities)-1),still[-1]))
            turns=[(i,int(r['greedy'][3])-4) for i,r in enumerate(probabilities) if r['greedy'][3]!=4]
            reversals=[i for (j,u),(i,v) in zip(turns,turns[1:]) if u*v<0]
            if reversals:picks.update(reversals[:3])
            state=None;moving=None;case=[]
            for i in range(len(d['rgb'])):
                if time.monotonic()-began>a.seconds:raise TimeoutError('Counterfactual probe limit')
                if d['previous_actions'][i,0]!=0:moving=d['previous_actions'][i].copy()
                rgb=tensor(d['rgb'][i].transpose(2,0,1))[None,None]
                minimap=tensor(d['minimap'][i].transpose(2,0,1))[None,None]
                goals=tensor(d['goals'][i])[None,None]
                previous=tensor(d['previous_actions'][i]).long()[None,None]
                dt=tensor([d['dt'][i]]).float()[None,None]
                encoded=model.encode(rgb[:,0])[:,None]
                before=state
                out=model(encoded,minimap,goals,previous,dt,state=before,encoded=True);state=out.state
                assert out.actions[0,0,:4].cpu().tolist()==probabilities[i]['greedy']
                verified+=1
                if i not in picks:continue
                variants={'actual':detail(out)}
                for label,prev in [('previous_noop',np.array(NOOP)),('last_actual_moving',moving)]:
                    if prev is not None:
                        variants[label]=detail(model(encoded,minimap,goals,tensor(prev).long()[None,None],dt,state=before,encoded=True))
                variants['memory_reset_diagnostic']=detail(model(encoded,minimap,goals,previous,dt,state=None,encoded=True))
                actor=actors[i];pose=PoseEstimate(**actor['pose']);original=GoalSpec(**actor['goal'])
                direction=np.array([original.x-pose.x,original.z-pose.z]);norm=np.linalg.norm(direction)
                if norm>.001:direction/=norm
                else:direction=np.array([0.,1.])
                for distance in (0.,.3,.8,2.,4.,8.):
                    point=np.array([pose.x,pose.z])+direction*distance
                    if not graph.static.contains(point):
                        variants['goal_distance_'+str(distance)]=dict(skipped='outside static supported floor');continue
                    goal=GoalSpec(float(point[0]),float(point[1]),original.layer,original.map_version,original.revision)
                    new=direct_goal_features(pose,goal,float(d['dt'][i]))
                    variants['goal_distance_'+str(distance)]=detail(model(encoded,minimap,tensor(new)[None,None],previous,dt,state=before,encoded=True))
                case.append(dict(frame=int(d['frame_id'][i]),index=i,distance=float(d['goals'][i,2]*25),bearing=float(np.degrees(np.arctan2(d['goals'][i,3],d['goals'][i,4]))),previous=d['previous_actions'][i].tolist(),variants=variants))
                if name in ('dev-001','dev-011','dev-013') and i==(still[0] if still else 0):
                    images.append((name+' frame '+str(i),d['rgb'][i],d['minimap'][i]))
            results.append(dict(id=name,frames=len(d['rgb']),selected=case))
    if images:
        canvas=Image.new('RGB',(504,250*len(images)),(20,20,20));draw=ImageDraw.Draw(canvas)
        for j,(label,rgb,minimap) in enumerate(images):
            y=j*250;draw.text((4,y+3),label,fill='white');canvas.paste(Image.fromarray(rgb),(0,y+26));canvas.paste(Image.fromarray(minimap),(280,y+26))
        canvas.save(a.output/'first-stops.png')
    result=dict(status='complete',learning_updates=0,actions_executed=0,verified_frames=verified,model_sha256=a.model_sha,results=results,
        elapsed_seconds=time.monotonic()-began,limitation='Counterfactual sensitivity, not causal gameplay recovery; no expert data')
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='results'}))


if __name__=='__main__':main()
