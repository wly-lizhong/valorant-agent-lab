"""One bounded, real-policy future-plan pipeline probe; zero learning updates.

Unlike teacher-action replays, every normal command here comes from actual RGB
inference. The deliberate socket interruption and slow inference interval remain
in the all-sample report. This is an engineering load test, not a game score.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from valorant_lab.cloud import gpu_display
from valorant_lab.dataset import write_json,sha256
from valorant_lab.plan_metrics import execution_audit,percentiles
from valorant_lab.plan_rpc import PlanEnv
from valorant_lab.protocol import RpcClient
from valorant_lab.sequence.plan_model import load_plan,PlanBatch,prepare_inference
from valorant_lab.sequence.plan_evaluation import engineering_identity
from valorant_lab.sequence.plan_observation import PROJECTIONS


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    root=Path(args.root);rows=[];max_speed=0.;run_dir=None;started=time.monotonic()
    report=dict(schema='source-plan-engineering-v2',status='running',learning_updates=0,
                probe_seconds=60,engineering_not_capability_score=True,
                forecast_contract='observation i predicts full next 3/4-tick window i+1',
                legacy_50ms_gate_applicable=False,normal_miss_limit=.01,
                latency_gate='No new latency acceptance threshold claimed; actual latency is reported.')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        # New probes bind the real engine and execution modules at both ends.
        # Never backfill this field into historical reports.
        report['verification_identity']=engineering_identity(root)
        model,identity=load_plan(args.reference,getattr(args,'checkpoint',None),device='cuda',
                                observation_projection=getattr(args,'observation_projection',None))
        report['observation_projection']=model.observation_projection
        report['source_model']=identity['artifacts']
        report['checkpoint_sha256']=sha256(Path(args.checkpoint)) if getattr(args,'checkpoint',None) else None
        report['initialization']='specified candidate' if getattr(args,'checkpoint',None) else 'original full source + zero residual/timing heads'
        cfg=json.loads((root/'configs/lotus_shooting.json').read_text())
        cfg.update(id='source-plan-engineering-v2',width=640,height=360,render_width=640,render_height=360,
                   start_jitter=0,yaw_jitter=0,max_steps=2000)
        scenario=out/'scenario.json';write_json(scenario,cfg)
        with PlanEnv(scenario,root=root,realtime=True) as env, (out/'realtime-rows.jsonl').open('w') as rowfile:
            run_dir=env.env.run_dir
            frame=env.reset(12042)
            preparation=frame.get('preparation')
            if (not preparation or preparation['reset_shots'] != 0
                    or preparation['reset_simulation_time'] != 0 or frame['tick'] != 0
                    or frame['info']['shots'] != 0 or frame['events']):
                raise AssertionError('Preparation leaked actions/state into the episode')
            report['engine_preparation']=preparation
            report['model_preparation']=prepare_inference(model,frame)
            startup=time.perf_counter();frame=env.start();report['startup_seconds']=time.perf_counter()-startup
            actor=PlanBatch(model);actor.reset(0,frame,12042)
            begin=time.monotonic();disconnected=False;resets=[]
            while time.monotonic()-begin<60:
                elapsed=time.monotonic()-begin
                if not disconnected and elapsed>=30:
                    # Mark only genuinely pending commands as interruption victims.
                    for r in rows:
                        if r['command']['epoch']==frame['epoch'] and r['command']['end']>frame['tick']:
                            r['phase']='disconnect'
                    old=rows[-1]['command'];old_episode=frame['episode'];old_epoch=frame['epoch']
                    port=env.env.client.socket.getpeername()[1]
                    disconnect_at=time.monotonic();env.env.client.close();env.env.client=None
                    time.sleep(.2)  # one actual fault injection, not monitoring/polling
                    env.env.client=RpcClient(port)
                    try:env.call('source_observe')
                    except RuntimeError:observe_rejected=True
                    else:raise AssertionError('Socket disconnect did not invalidate the old episode')
                    frame=env.reset(12042);frame=env.start()
                    if frame['episode']==old_episode or frame['epoch']==old_epoch:
                        raise AssertionError('Reconnection reused old epoch/episode')
                    stale=env.call('source_plan_submit',action=old)['receipt']
                    if stale['disposition']!='stale_epoch':raise AssertionError('Old command accepted after disconnect')
                    actor.reset(0,frame,12042)
                    report['disconnect']=dict(actual_socket=True,observe_requires_reset=observe_rejected,
                        old_epoch=old_epoch,new_epoch=frame['epoch'],old_command_status=stale['disposition'],
                        elapsed_seconds=time.monotonic()-disconnect_at)
                    disconnected=True
                phase='slow' if 4<=elapsed<6 else 'healthy'
                frame_rpc=dict(env.env.client.last_timing or {});frame_transport=env.last_transport
                at=time.perf_counter();command=actor.act([0],[frame])[0]
                infer=(time.perf_counter()-at)*1000
                if phase=='slow':time.sleep(.12)
                reply=env.call('source_plan_exchange',action=command)
                record=dict(command=command,phase=phase,inference_ms=infer,sample_wall=frame['sample_wall'],
                    receipt=reply['receipt'],frame_timing={k:frame[k] for k in ('sample_wall','draw_wall','capture_wall','encode_wall')},
                    frame_rpc=frame_rpc,frame_transport=frame_transport,submit_rpc=dict(env.env.client.last_timing or {}))
                rows.append(record);rowfile.write(json.dumps(record)+'\n');rowfile.flush()
                next_frame=reply['frame'];max_speed=max(max_speed,next_frame['info']['speed'])
                if next_frame['terminated'] or next_frame['truncated']:
                    # A real end is retained in all metrics; don't pretend the
                    # future plan executed after terminal state.
                    record['phase']='episode_end'
                    resets.append(dict(epoch=frame['epoch'],tick=next_frame['tick'],info=next_frame['info']))
                    frame=env.reset(12042);frame=env.start();actor.reset(0,frame,12042)
                else:
                    if next_frame['observation']<=frame['observation']:raise AssertionError('Repeated/noncausal observation')
                    frame=next_frame
            # Flush the last genuinely accepted forecast, no new actor commands.
            last_end=max((r['command']['end'] for r in rows if r['command']['epoch']==frame['epoch']),default=frame['tick'])
            for _ in range(3):
                if frame['tick']>=last_end or frame['terminated'] or frame['truncated']:break
                frame=env.call('source_observe',after=frame['observation'])['frame']
            report['actual_probe_seconds']=time.monotonic()-begin
            report['episode_ends']=resets
            env.call('source_pause')
        events=[json.loads(line) for path in sorted(run_dir.glob('source-ticks-*.jsonl'))
                for line in path.read_text().splitlines()]
        audit=execution_audit(rows,events)
        if engineering_identity(root)!=report['verification_identity']:
            raise RuntimeError('Execution identity changed during the engineering probe')
        report['execution']=audit['groups'];report['latency_denominator']=audit['latency_denominator']
        report['inference_ms']=percentiles([r['inference_ms'] for r in rows])
        report['max_speed']=max_speed
        report['wall_seconds']=time.monotonic()-started
        report['policy_submissions_per_second']=len(rows)/report['actual_probe_seconds']
        report['effective_decisions_per_second']=audit['groups']['all']['full_execution']/report['actual_probe_seconds']
        report['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        all_stats=audit['groups']['all'];normal=audit['groups']['healthy'];slow=audit['groups']['slow']
        report['execution_integrity_passed']=bool(
            rows and not all_stats['mismatched_slots'] and not all_stats['rejected_but_executed']
            and report.get('disconnect',{}).get('observe_requires_reset') and slow['late']>0
            and report['max_speed']<=5.41 and report['actual_probe_seconds']>=60)
        report['normal_availability_passed']=bool(normal['miss_rate'] is not None and normal['miss_rate']<.01)
        report['status']='passed_engineering' if report['execution_integrity_passed'] and report['normal_availability_passed'] else 'engineering_gate_failed'
        write_json(out/'realtime-rows.json',rows);write_json(out/'realtime-events.json',events);write_json(out/'command-audit.json',audit)
    except BaseException as error:
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        # Also preserve the first error and partial records on a failed run.
        write_json(out/'realtime-rows.json',rows)
        if run_dir is not None:
            traces=[str(p) for p in sorted(run_dir.glob('source-ticks-*.jsonl'))]
            report['raw_trace_paths']=traces
        report['total_wall_seconds']=time.monotonic()-started
        write_json(out/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True);parser.add_argument('--reference',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--checkpoint')
    parser.add_argument('--observation-projection',choices=PROJECTIONS)
    args=parser.parse_args()
    with gpu_display() as env:
        os.environ.update(env);os.environ['VALORANT_LAB_GPU_REQUIRED']='1';run(args)
