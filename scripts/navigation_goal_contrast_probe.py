"""Zero-update train intervention audit, NOT an independent gameplay score."""
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from valorant_lab.navigation.data import NavigationDataset,file_sha
from valorant_lab.navigation.direct_actor import load_direct_policy
from valorant_lab.navigation.fit_audit import action_metrics


def main():
    p=argparse.ArgumentParser()
    for n in ('manifest','panel','models','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic();torch.set_num_threads(4)
    try:
        data=NavigationDataset(a.manifest);panel=json.loads(a.panel.read_text());tasks={t['id']:t for t in panel['tasks']}
        if panel['split']!='train' or len(tasks)!=96 or any(t['split']!='train' for t in tasks.values()):raise ValueError('Train contrasts required')
        specs=json.loads(a.models.read_text());assert 1<=len(specs)<=3
        rows=[]
        for i,e in enumerate(data.episodes):
            if e['id'] not in tasks:continue
            d=data.episode(i)
            if not d['expert'][0] or not d['valid'][0] or d['phase'][0]!=2:raise ValueError('Start action is not an approved expert label')
            rows.append((tasks[e['id']],{k:d[k][0].copy() for k in ('rgb','minimap','goals','previous_actions','actions','dt')}))
        assert len(rows)==96
        results=[]
        for spec in specs:
            model=load_direct_policy(Path(spec['path']),spec['sha256'],'cuda');predicted=[];trace=[]
            for task,d in rows:
                if time.monotonic()-start>180:raise TimeoutError('Contrast probe wall budget')
                def t(v):return torch.as_tensor(np.array(v,copy=True),device='cuda')
                with torch.inference_mode():
                    out=model(t(d['rgb'].transpose(2,0,1))[None,None],t(d['minimap'].transpose(2,0,1))[None,None],
                        t(d['goals'])[None,None],t(d['previous_actions']).long()[None,None],t([d['dt']]).float()[None,None],state=None)
                action=out.actions[0,0].cpu().tolist();predicted.append(action)
                trace.append(dict(id=task['id'],group=task['contrast_group'],role=task['intent'],expert=d['actions'].tolist(),
                    predicted=action,logits=[x[0,0].cpu().tolist() for x in out.logits],goals=d['goals'].tolist()))
            truth=np.array([d['actions'] for _,d in rows]);previous=np.array([d['previous_actions'] for _,d in rows]);pred=np.array(predicted);groups={}
            for x in trace:groups.setdefault(x['group'],[]).append(x)
            role_stats={}
            for role in sorted({t['intent'] for t,_ in rows}):
                mask=np.array([t['intent']==role for t,_ in rows]);role_stats[role]=action_metrics(truth,pred,previous,mask,np.ones(96,bool))
            results.append(dict(name=spec['name'],model_sha256=spec['sha256'],roles=role_stats,
                complete_group_correct=sum(all(x['expert'][:4]==x['predicted'][:4] for x in g) for g in groups.values()),
                all_same_output_groups=sum(len({tuple(x['predicted'][:4]) for x in g})==1 for g in groups.values()),trace=trace))
            del model
        report=dict(status='complete',learning_updates=0,train_only=True,manifest_sha256=file_sha(a.manifest),panel_sha256=file_sha(a.panel),results=results,
            elapsed_seconds=time.monotonic()-start,limitation='First-frame expert agreement on trained contrast groups, not unseen or closed-loop performance')
        (a.output/'result.json').write_text(json.dumps(report,indent=2));return 0
    except BaseException:
        (a.output/'first-error.txt').write_text(traceback.format_exc());raise


if __name__=='__main__':raise SystemExit(main())
