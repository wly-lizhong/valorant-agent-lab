"""DEV-only causal shadow predictions on real teacher paths, not BC data."""
import argparse,json,time,os,hashlib
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.fit_audit import action_metrics
from valorant_lab.navigation.observation import NOOP


class ShadowProbe:
    def __init__(self,models,output):
        self.models=models;self.states={k:None for k in models};self.rows=[];self.output=output
    def observe(self,obs,features,executed,*,valid,label_valid):
        row=dict(frame=obs.frame_id,actual_action=list(executed),previous=list(obs.previous_action),
            label_valid=label_valid,pose_valid=valid,features=features.tolist(),predictions={})
        if valid:
            def t(x):return torch.as_tensor(np.array(x,copy=True),device='cuda')
            rgb=t(obs.rgb.transpose(2,0,1))[None]
            with torch.inference_mode():
                # Equality of frozen vision tensors is verified before sharing.
                feature=next(iter(self.models.values())).encode(rgb)[None]
                for name,model in self.models.items():
                    out=model(feature,t(obs.minimap.transpose(2,0,1))[None,None],t(features)[None,None],
                        t(obs.previous_action).long()[None,None],t([obs.dt]).float()[None,None],
                        state=self.states[name],encoded=True)
                    self.states[name]=out.state
                    action=out.actions[0,0].cpu().tolist()
                    row['predictions'][name]=dict(action=action,p_forward=out.logits[0][0,0].softmax(-1).cpu().tolist(),
                        p_yaw=out.logits[3][0,0].softmax(-1).cpu().tolist())
        self.rows.append(row)
        # A few lossless diagnostic frames, not reconstructed histories or data.
        if valid and label_valid and len(list(self.output.glob('shadow-first-*.png')))<2:
            mismatch=any(x['action'][:4]!=list(executed)[:4] for x in row['predictions'].values())
            if mismatch:
                from PIL import Image
                Image.fromarray(obs.rgb).save(self.output/f'shadow-first-{obs.frame_id}.png')
    def finish(self):
        (self.output/'shadow.json').write_text(json.dumps(dict(split='dev',diagnostic_only=True,
            train_eligible=False,expert_labels_for_learning=False,rows=self.rows)))
        metrics={};frames={}
        for name in self.models:
            rows=[r for r in self.rows if r['pose_valid']]
            y=np.asarray([r['actual_action'] for r in rows]);pred=np.asarray([r['predictions'][name]['action'] for r in rows])
            prev=np.asarray([r['previous'] for r in rows]);mask=np.asarray([r['label_valid'] for r in rows]);valid=np.ones(len(rows),bool)
            metrics[name]=action_metrics(y,pred,prev,mask,valid)
            start=mask&(y[:,0]!=0)&(prev[:,0]==0)
            brake=mask&(y[:,0]==0)&(prev[:,0]!=0)
            moving=mask&(y[:,0]!=0)
            m=metrics[name]
            m['starting']={'n':int(start.sum()),'forward_correct':int((start&(pred[:,0]==y[:,0])).sum())}
            m['braking']={'n':int(brake.sum()),'forward_correct':int((brake&(pred[:,0]==0)).sum())}
            wrong_stop=mask&(y[:,0]==1)&(pred[:,:2]==0).all(1)&(pred[:,3]==4)
            indices=np.flatnonzero(wrong_stop)
            m['teacher_forward_predicted_noop']={'n':int(wrong_stop.sum()),'of_teacher_moving':int(moving.sum()),
                'first':[dict(frame=rows[i]['frame'],distance=25*rows[i]['features'][2],
                    bearing_sin=rows[i]['features'][3],bearing_cos=rows[i]['features'][4],
                    p_forward=rows[i]['predictions'][name]['p_forward']) for i in indices[:3]]}
            frames[name]=dict(y=y.tolist(),pred=pred.tolist(),prev=prev.tolist(),mask=mask.tolist())
        return metrics,frames


def main():
    p=argparse.ArgumentParser()
    for n in ('root','panel','models','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--seconds',type=int,default=420);a=p.parse_args()
    assert 0<a.seconds<=420 and not a.output.exists()
    panel=json.loads(a.panel.read_text());assert len(panel['tasks'])==16 and all(x['split']=='dev' for x in panel['tasks'])
    a.output.mkdir();start=time.monotonic();torch.set_num_threads(4)
    import cv2
    cv2.setNumThreads(1)
    from valorant_lab.env import ValorantNavigationEnv
    from valorant_lab.cloud import graphics_check,gpu_display
    from valorant_lab.navigation.planning import CorridorGraph
    from valorant_lab.navigation.direct_rollout import run_episode
    configs=json.loads(a.models.read_text());assert set(configs)=={'parent9','coverage32'}
    models={k:load_direct_policy(Path(v['path']),v['sha256'],'cuda') for k,v in configs.items()}
    first=next(iter(models.values()))
    assert all(torch.equal(v,other.vision.state_dict()[k]) for k,v in first.vision.state_dict().items() for other in models.values())
    graph=CorridorGraph(a.root/'configs/navigation_graph_lotus_a_shortcuts_v5.json');rows=[];all_frames={k:[] for k in models}
    with (nullcontext(os.environ.copy()) if graphics_check()['ok'] else gpu_display()) as display:
        os.environ.update(display);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for case in panel['tasks']:
                probe=ShadowProbe(models,a.output/case['id'])
                result=run_episode(env,a.root,graph,case,a.output/case['id'],start+a.seconds,observation_probe=probe)
                assert result['strict_success'] and not result['false_arrival'] and not result['recovery_interventions']
                metrics,frames=probe.finish();rows.append(dict(id=case['id'],teacher_success=True,metrics=metrics))
                for k,v in frames.items():all_frames[k].append(v)
                (a.output/'progress.json').write_text(json.dumps(dict(completed=len(rows),total=16)))
    aggregate={}
    for name,parts in all_frames.items():
        fields={k:np.concatenate([np.asarray(x[k]) for x in parts]) for k in ('y','pred','prev','mask')}
        aggregate[name]=action_metrics(fields['y'],fields['pred'],fields['prev'],fields['mask'],np.ones(len(fields['y']),bool))
    for name,cfg in configs.items():
        assert hashlib.sha256(Path(cfg['path']).read_bytes()).hexdigest()==cfg['sha256']
    result=dict(status='complete',optimizer_updates=0,teacher_games=16,teacher_success=16,
        shadow_outputs_executed=False,train_eligible=False,not_autonomous_accuracy=True,
        panel_sha256=hashlib.sha256(a.panel.read_bytes()).hexdigest(),models={k:v['sha256'] for k,v in configs.items()},
        aggregate=aggregate,episodes=rows,elapsed_seconds=time.monotonic()-start)
    (a.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('status','optimizer_updates','teacher_games','aggregate','elapsed_seconds')}))


if __name__=='__main__':main()
