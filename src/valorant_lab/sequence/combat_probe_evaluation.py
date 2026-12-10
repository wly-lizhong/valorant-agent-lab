"""Bounded comparison of E8 and a transparent RGB-only local combat controller.

Scores local first-hit/kill behavior separately from strict full-task success.
The controller is unlearned and cannot create expert labels or claim training
improvement. Existing scenario success rules and original episode limits stay.
"""
from pathlib import Path
import argparse, contextlib, concurrent.futures as futures, json, os, time
import traceback
import numpy as np
from PIL import Image
from ..dataset import sha256, split_seed, write_json
from ..env import ValorantEnv
from ..scenario import validate_scenario, contract, digest
from .contract import require_sequence_contract
from .coverage_evaluation import _call
from .coverage_runtime import verify_runtime
from .coverage_metrics import rollout_metrics
from .visual_combat_probe import VisualCombatProbe


def run_combat_probe(*, panel, root, output, model, model_sha256, expected_runtime,
                     max_seconds=900, max_steps=200, repair_comparison=False,
                     candidate_readout=None, candidate_sha256=None, proposal_mode='legacy'):
    import torch
    from .training import load_policy
    from .diagnostic_batch import BatchedSequenceActor
    root=Path(root);out=Path(output)
    if out.exists():raise FileExistsError('Preserve comparison results')
    rows=panel['cases']
    if not 1<=len(rows)<=8 or not 1<=max_steps<=200 or not 1<=max_seconds<=1200:
        raise ValueError('At most8 cases x2 controllers x10sim seconds')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Unique case IDs')
    for r in rows:
        if r['split'] not in ('train','validation','dev'):raise ValueError('Final test sealed')
        if not r['id'].replace('-','').replace('_','').isalnum():raise ValueError('Unsafe ID')
        validate_scenario(r['scenario']);require_sequence_contract(contract(r['scenario']))
        split_seed(r['split'],r['seed'])
    if sha256(Path(model))!=model_sha256:raise ValueError('Wrong retained model')
    runtime=verify_runtime(root,expected_runtime)
    out.mkdir(parents=True);write_json(out/'panel.json',panel)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if type(repair_comparison) is not bool:raise ValueError('Explicit comparison mode required')
    if candidate_readout and (repair_comparison or not candidate_sha256):
        raise ValueError('One frozen learned candidate; do not mix comparison modes')
    policy=None if repair_comparison else load_policy(model,'cuda')[0]
    detector=None
    if candidate_readout:
        from .candidate_readout import load_candidate_detector
        detector=load_candidate_detector(candidate_readout,candidate_sha256,policy,proposal_mode=proposal_mode)
    variants=({'boundary-only':dict(reject_roi_boundary=True,shot_interval_frames=5),
               'boundary-dwell':dict(reject_roi_boundary=True,shot_interval_frames=10)}
              if repair_comparison else {'E8':{},'rgb-probe':{}})
    if detector:variants={'learned-validity':dict(shot_interval_frames=10)}
    started=time.monotonic();deadline=started+max_seconds
    report=dict(schema='image-only-local-combat-comparison-v1',status='running',learning_updates=0,
                baseline_sha256=model_sha256,probe='unlearned-red-mannequin-feedback-v1',
                panel_sha256=digest(panel),runtime_sha256=digest(runtime),max_steps=max_steps,
                policy_inputs='RGB only for probe; unchanged RGB/own-history for E8',
                full_task_success_rule_changed=False,not_promotable=True,realtime_certified=False,
                controller_configs=variants,
                episodes=[])
    if detector:
        report.update(probe='frozen-vision-learned-validity-with-unlearned-feedback-v1',
                      candidate_sha256=candidate_sha256,classification_only_learning=True,proposal_mode=proposal_mode)
    def save():
        report['wall_seconds']=time.monotonic()-started;write_json(out/'summary.json',report)
    try:
        for name,probe_config in variants.items():
            for first in range(0,len(rows),2):
                if time.monotonic()>=deadline:raise TimeoutError('Combat comparison budget')
                group=rows[first:first+2]
                with contextlib.ExitStack() as stack,futures.ThreadPoolExecutor(max_workers=2) as pool:
                    actor=BatchedSequenceActor(policy) if name=='E8' else None
                    active={}
                    for slot,row in enumerate(group):
                        directory=out/name/row['id'];directory.mkdir(parents=True)
                        write_json(directory/'scenario.json',row['scenario'])
                        env=stack.enter_context(ValorantEnv(directory/'scenario.json',root=root,timeout=30,startup_timeout=90))
                        frame,response=_call(env,'reset',seed=split_seed(row['split'],row['seed']),diagnostic=True)
                        if actor:actor.reset(slot)
                        active[slot]=dict(env=env,frame=frame,initial=response['info'],row=row,trace=[],
                                          directory=directory,latency=[],frames=[Image.fromarray(frame)],
                                          stream=stack.enter_context((directory/'trace.jsonl').open('w')),
                                          probe=VisualCombatProbe(**probe_config))
                    for step in range(max_steps):
                        if not active:break
                        if time.monotonic()>=deadline:raise TimeoutError('Combat comparison budget')
                        slots=list(active);tic=time.perf_counter()
                        if actor:
                            predicted,_=actor.act(slots,[active[s]['frame'] for s in slots])
                            actions=[a.tolist() for a in predicted]
                        else:
                            # No state, scenario, metrics, enemy positions or kill
                            # flags can flow through this image-only interface.
                            if detector:
                                targets=detector.predict_batch([active[s]['frame'] for s in slots])
                                actions=[active[s]['probe'].act_from_visible_target(active[s]['frame'],target)
                                         for s,target in zip(slots,targets)]
                                for i,s in enumerate(slots):active[s]['probe'].last['learned_validity']=detector.last[i]
                            else:
                                actions=[active[s]['probe'].act(active[s]['frame']) for s in slots]
                        latency=(time.perf_counter()-tic)*1000
                        jobs=[pool.submit(_call,active[s]['env'],'step',action=a) for s,a in zip(slots,actions)]
                        for slot,a,job in zip(slots,actions,jobs):
                            item=active[slot];frame,response=job.result();info=response['info']
                            if info['action_applied']!=a:raise ValueError('Execution action mismatch')
                            if actor:actor.acknowledge(slot,info['action_applied'])
                            trace=dict(observation_frame=step,requested_action=a,info=info)
                            if not actor:trace['image_detection']=item['probe'].last
                            item['trace'].append(trace);item['stream'].write(json.dumps(trace)+'\n')
                            item['latency'].append(latency);item['frame']=frame
                            if (step+1)%4==0:item['frames'].append(Image.fromarray(frame))
                            terminal=response['terminated'] or response['truncated']
                            if terminal or step+1>=max_steps:
                                metrics=rollout_metrics(item['initial'],item['trace'])
                                before=[item['initial']]+[t['info'] for t in item['trace'][:-1]]
                                metrics['look_steps_without_live_enemy']=sum(
                                    prev.get('enemies_spawned',0)<=prev.get('kills',0)
                                    and (t['requested_action'][3]!=4 or t['requested_action'][4]!=4)
                                    for prev,t in zip(before,item['trace']))
                                if not actor:
                                    metrics['detections_without_live_enemy']=sum(
                                        prev.get('enemies_spawned',0)<=prev.get('kills',0)
                                        and t['image_detection']['visible_target']
                                        for prev,t in zip(before,item['trace']))
                                report['episodes'].append(dict(controller=name,id=item['row']['id'],split=item['row']['split'],
                                    category=item['row']['category'],**metrics,completed_episode=bool(terminal),
                                    bounded_prefix_only=not terminal,local_combat_kill=info.get('kills',0)>0,
                                    inference_batch_p95_ms=float(np.percentile(item['latency'],95)),
                                    inference_batch_p99_ms=float(np.percentile(item['latency'],99)),
                                    final=info))
                                item['frames'][0].save(item['directory']/'rollout.webp',save_all=True,
                                    append_images=item['frames'][1:],duration=200,loop=0,quality=75)
                                Image.fromarray(frame).save(item['directory']/'final.png')
                                del active[slot];save()
                        if step%40==0:write_json(out/'progress.json',dict(controller=name,completed=len(report['episodes']),step=step,updated=time.time()))
        verify_runtime(root,runtime)
        if sha256(Path(model))!=model_sha256:raise ValueError('Baseline model changed')
        report.update(status='completed',runtime_verified_at_end=True);save();return report
    except BaseException as error:
        report.update(status='failed',first_error=repr(error),traceback=traceback.format_exc());save();raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('panel','root','output','model','expected-runtime'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--model-sha256',required=True);p.add_argument('--max-seconds',type=int,default=900)
    p.add_argument('--repair-comparison',action='store_true',help='Fixed boundary-only vs boundary+dwell diagnostic; no search')
    p.add_argument('--candidate-readout',type=Path);p.add_argument('--candidate-sha256')
    p.add_argument('--proposal-mode',choices=['legacy','all_components','multiscale_components_v1'],default='legacy')
    args=p.parse_args()
    from ..cloud import gpu_display
    with gpu_display() as env:
        os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1'
        result=run_combat_probe(panel=json.loads(args.panel.read_text()),root=args.root,output=args.output,
            model=args.model,model_sha256=args.model_sha256,expected_runtime=json.loads(args.expected_runtime.read_text()),
            max_seconds=args.max_seconds,repair_comparison=args.repair_comparison,
            candidate_readout=args.candidate_readout,candidate_sha256=args.candidate_sha256,proposal_mode=args.proposal_mode)
    print(json.dumps(dict(status=result['status'],episodes=len(result['episodes']),wall_seconds=result['wall_seconds'])))


if __name__=='__main__':main()
