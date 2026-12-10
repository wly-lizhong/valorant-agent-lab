"""Bounded train-only B rollout -> actual verified A suffix -> audited dataset.

No engine snapshot/teleport at takeover. Prefix is real causal context, never
expert supervision. Teacher labels are explicitly rule-generated, not human.
"""
import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from valorant_lab.env import ValorantNavigationEnv
from valorant_lab.navigation.controller import VisualFollower
from valorant_lab.navigation.data import NavigationDataset,file_sha
from valorant_lab.navigation.learned import LearnedFollower,load_navigation_policy
from valorant_lab.navigation.localization import MinimapLocalizer
from valorant_lab.navigation.observation import NOOP,public_from_response,lockstep_execution
from valorant_lab.navigation.planning import CorridorGraph
from valorant_lab.navigation.scoring import NavigationScore


def main():
    p=argparse.ArgumentParser()
    for n in ('root','output','panel','checkpoint','old_manifest','qualification','qualification_receipt'):
        p.add_argument('--'+n.replace('_','-'),type=Path,required=True)
    p.add_argument('--model-sha',required=True);p.add_argument('--seconds',type=int,default=1200)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();rows=[];error=None
    try:
        import cv2
        cv2.setNumThreads(1);torch.set_num_threads(4)
        graph_path=a.root/'configs/navigation_graph_lotus_a_v2.json';graph=CorridorGraph(graph_path)
        qualification=json.loads(a.qualification.read_text());receipt=json.loads(a.qualification_receipt.read_text())
        if (qualification['controller']!='A' or qualification['status']!='complete' or qualification['completed']<24
                or qualification['success']!=qualification['completed'] or qualification['false_arrivals']
                or receipt['graph_sha256']!=file_sha(graph_path)):
            raise ValueError('Teacher and graph have not independently qualified')
        if any(x['longest_no_progress_seconds']>3 or x['recovery_count'] for x in qualification['episodes']):
            raise ValueError('Teacher stall/recovery gate failed')
        panel=json.loads(a.panel.read_text());tasks=panel['tasks']
        if not 1<=len(tasks)<=32 or any(x['split']!='train' for x in tasks):raise ValueError('At most32 train tasks')
        model,model_sha=load_navigation_policy(a.checkpoint,'cuda',a.model_sha)
        old=NavigationDataset(a.old_manifest)
        identity={'source_model_sha256':model_sha,'graph_sha256':file_sha(graph_path),'panel_sha256':file_sha(a.panel),
                  'qualification_sha256':file_sha(a.qualification),'old_manifest_sha256':file_sha(a.old_manifest),
                  'max_prefix_steps':120,'max_steps':600,'maximum_tasks':32,'max_seconds':a.seconds,
                  'trigger':'25 consecutive NOOP outside parking,12 yaw reversals in20steps,or6second bounded takeover',
                  'teacher':'verified_rule_A','prefix_is_expert':False}
        (a.output/'frozen-inputs.json').write_text(json.dumps(identity,indent=2))
        with ValorantNavigationEnv(a.root/'configs/navigation_lotus_v1.json',root=a.root) as env:
            for task in tasks:
                d=a.output/task['id'];d.mkdir();loc=MinimapLocalizer(a.root/'nav-assets/lotus.png')
                actor=LearnedFollower(loc,graph,model,'cuda');actor.set_goal(task['goal']);teacher=None
                response=env.client.call('reset',seed=task['seed'],nav_spawn=task['start'],nav_yaw=task['yaw'])
                previous=NOOP;capture=[];trace=[];idle=0;turns=deque(maxlen=20);takeover=None;teacher_stalls=0.;teacher_longest=0.
                score=NavigationScore(graph.data['nodes'][task['goal']]['point'],graph.data['arrival_radius'])
                suffix_score=NavigationScore(graph.data['nodes'][task['goal']]['point'],graph.data['arrival_radius'])
                for step in range(600):
                    if time.monotonic()-began>=a.seconds:raise TimeoutError('Correction collection wall bound')
                    obs=public_from_response(response,previous)
                    action,decision=(actor if teacher is None else teacher).decide(obs)
                    control=actor if teacher is None else teacher
                    phase=0 if teacher is None else 2
                    if teacher is None:
                        idle=idle+1 if action==NOOP and control.state=='following' else 0
                        turns.append(int(np.sign(action[3]-4)))
                        nonzero=[v for v in turns if v];reversals=sum(x!=y for x,y in zip(nonzero,nonzero[1:]))
                        reason='noop' if idle>=25 else 'turn_oscillation' if reversals>=12 else 'bounded_state_coverage' if step>=119 else None
                        if reason and control.state not in ('arrived','failed'):
                            # One explicit neutral handoff window; old queued look
                            # cannot survive because lockstep consumes each once.
                            takeover={'frame':step,'reason':reason};phase=1;action=NOOP
                            teacher=VisualFollower(loc,graph);teacher.set_goal(task['goal'])
                    eligible=phase==2 and control.state in ('following','parking','arrived') and 'features' in decision
                    capture.append((obs.rgb.copy(),obs.minimap.copy(),obs.previous_action,action,
                        decision.get('features',np.zeros(12,np.float32)),obs.capture_time,obs.frame_id,obs.dt,phase,eligible))
                    before=response;response=env.client.call('step',action=list(action))
                    previous=lockstep_execution(response,before,action);score.add(response['info'],previous,control.state)
                    trace.append({'frame':step,'phase':phase,'action':action,'state':control.state,
                                  'pose':asdict(decision['pose']) if 'pose' in decision else None,'execution':response['nav_execution']})
                    if phase==2:
                        suffix_score.add(response['info'],previous,control.state)
                        # Teacher quality is measured after takeover, not excusing
                        # an indefinitely stalled teacher because the prefix failed.
                        teacher_stalls=teacher_stalls+.05 if action==NOOP and control.state=='following' else 0.
                        teacher_longest=max(teacher_longest,teacher_stalls)
                    if control.state in ('arrived','failed') or response['terminated'] or response['truncated']:break
                result=score.result(control.state=='arrived',control.reason or control.state)
                result.update(id=task['id'],takeover=takeover,teacher_noop_seconds=teacher_longest,
                    teacher_longest_no_progress_seconds=suffix_score.longest,
                    teacher_recoveries=teacher.recoveries if teacher else None,split='train',
                    source_model_sha256=model_sha,teacher_source='verified_rule_A',train_eligible=False)
                np.savez_compressed(d/'raw.npz',rgb=np.stack([v[0] for v in capture]),minimap=np.stack([v[1] for v in capture]),
                    previous_actions=np.array([v[2] for v in capture],np.int64),actions=np.array([v[3] for v in capture],np.int64),
                    goals=np.array([v[4] for v in capture],np.float32),capture_time=np.array([v[5] for v in capture]),
                    frame_id=np.array([v[6] for v in capture],np.int64),dt=np.array([v[7] for v in capture],np.float32),
                    phase=np.array([v[8] for v in capture],np.uint8),label_eligible=np.array([v[9] for v in capture],bool),
                    expert=np.zeros(len(capture),bool),valid=np.ones(len(capture),bool))
                (d/'actor.json').write_text(json.dumps(trace));(d/'diagnostics.json').write_text(json.dumps(score.rows))
                (d/'result.json').write_text(json.dumps(result,indent=2));rows.append(result)
                (a.output/'progress.json').write_text(json.dumps({'completed':len(rows),'takeovers':sum(x['takeover'] is not None for x in rows)}))
        dataset=a.output/'dataset';dataset.mkdir();episodes=[];rejected=[]
        # Hardlinks preserve exact old bytes and avoid a second heavy data copy.
        for e in old.episodes:
            dst=dataset/('old-'+Path(e['file']).name);os.link(old.path.parent/e['file'],dst)
            episodes.append({**e,'file':dst.name})
        by_id={t['id']:t for t in tasks}
        for row in rows:
            raw=a.output/row['id']/'raw.npz'
            with np.load(raw,allow_pickle=False) as f:data={k:f[k] for k in f.files}
            valid=(row['takeover'] is not None and row['strict_success'] and not row['false_arrival']
                   and row['teacher_recoveries']==0 and row['teacher_noop_seconds']<=3
                   and row['teacher_longest_no_progress_seconds']<=3
                   and int(data['label_eligible'].sum())>=10)
            if not valid:rejected.append(row);continue
            data['expert']=data['label_eligible']&data['valid']&(data['phase']==2)
            dest=dataset/(row['id']+'.npz');np.savez_compressed(dest,**data);task=by_id[row['id']]
            episodes.append({'id':row['id'],'split':'train','group_id':task['group_id'],'family':task['family'],
                'source':'verified_rule_A','approved':True,'quality':row,'raw_sha256':file_sha(raw),
                'file':dest.name,'sha256':file_sha(dest),'frames':len(data['actions']),
                'expert_frames':int(data['expert'].sum()),'automatic_prefix_frames':int((data['phase']==0).sum()),
                'source_model_sha256':model_sha,'teacher_qualification_sha256':file_sha(a.qualification)})
        manifest={k:v for k,v in old.manifest.items() if k not in ('episodes','rejected')}
        manifest.update(episodes=episodes,rejected=rejected,correction_identity=identity,
                        source_note='Original verified rules plus actual A takeover suffixes; model prefix is not expert')
        path=dataset/'manifest.json';path.write_text(json.dumps(manifest,indent=2))
        checked=NavigationDataset(path)
        for i in range(len(checked.episodes)):checked.episode(i)
        result={'status':'complete','completed':len(rows),'accepted_corrections':len(episodes)-len(old.episodes),
                'expert_frames':sum(x['expert_frames'] for x in episodes),'total_train':len(episodes),
                'rejected':[{k:x[k] for k in ('id','strict_success','reason','takeover')} for x in rejected],
                'manifest_sha256':file_sha(path),'wall_seconds':time.monotonic()-began,'learning_updates':0}
    except BaseException as exc:
        (a.output/'first-error.txt').write_text(traceback.format_exc());error=repr(exc)
        result={'status':'failed','error':error,'completed':len(rows),'wall_seconds':time.monotonic()-began}
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    return int(error is not None)


if __name__=='__main__':raise SystemExit(main())
