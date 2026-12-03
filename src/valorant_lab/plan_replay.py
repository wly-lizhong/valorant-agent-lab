"""Teacher-action representation QA. No model prediction or learning claim."""
from pathlib import Path
import time
import numpy as np
from .plan_rpc import PlanEnv
from .source_capture import load_replay_clip,frame_at,state_difference
from .sequence.source_plan import derive_plan,command_from_label
from .sequence.source_runtime import boundary
from .dataset import write_json,sha256


def audit_window(row,events,end_tick,*,terminal=False):
    """Account for every integrated tick, including neutral/missing controls.

    Plans distribute the requested total uniformly. A genuine terminal event
    may end a window early; that does not authorize consuming its remaining
    angle. Missing or duplicate event records can never silently pass.
    """
    start=boundary(row['index']);end=boundary(row['index']+1)
    if not start<=end_tick<=end or (end_tick!=end and not terminal):
        raise ValueError('Incomplete/noncontiguous physical replay window')
    wanted=list(range(start,end_tick));seen=[e['tick'] for e in events]
    coverage=seen==wanted
    keys=sum(e['keys']!=row['ticks'][e['tick']-start]['keys']
             for e in events if start<=e['tick']<end_tick)
    total=[sum(float(t[k]) for t in row['ticks']) for k in ('requested_yaw','requested_pitch')]
    consumed=[sum(float(e[k]) for e in events) for k in ('requested_yaw','requested_pitch')]
    fraction=(end_tick-start)/(end-start)
    expected=[x*fraction for x in total]
    return dict(coverage_passed=coverage,expected_ticks=wanted,actual_ticks=seen,
                key_mismatch_ticks=int(keys),integrated_fraction=fraction,
                requested_angle_error=max(abs(x-y) for x,y in zip(expected,consumed)),
                zero_input_rotation=max(map(abs,consumed)) if total==[0.,0.] else 0.)


def replay_plan(directory,output,*,root,delay_ms=0):
    if delay_ms not in (0,25):raise ValueError('Frozen delay conditions only')
    directory,output=Path(directory),Path(output);meta,rows=load_replay_clip(directory,require_accepted=True)
    output.mkdir(parents=True,exist_ok=False);scenario=output/'scenario.json';write_json(scenario,meta['scenario'])
    prefix=sum(r['role']=='replay_context' for r in rows);shape=(meta['scenario']['height'],meta['scenario']['width'],3)
    report=dict(schema='source-plan-replay-v2',clip_id=meta['clip_id'],capture_sha256=sha256(directory/'capture.json'),
                mode='expert_encoded_plan_not_model',delay_ms=delay_ms,learning_updates=0,status='running',
                forecast_windows=1,bootstrap='neutral after reset/handoff; no expert warm-start',prefix_windows=prefix,
                bootstrap_incompatibility=[],usable=False)
    track=[];context=[];images=[];started=time.monotonic();key_errors=0;tail=0.;max_control_error=0.;saturated=0;coverage_errors=[]
    try:
        with PlanEnv(scenario,root=root) as env:
            frame=env.reset(meta['engine_seed'])
            for i,row in enumerate(rows):
                if time.monotonic()-started>180:raise TimeoutError('Replay wall budget')
                if i==prefix and prefix:frame=env.call('source_plan_cancel')['frame']
                before=frame['info'];events=[];execution_audit=None
                if i in range(max(0,prefix-3),prefix+1) and prefix:
                    from PIL import Image
                    actual=np.frombuffer(frame['_rgb_bytes'],np.uint8).reshape(shape)
                    expected=frame_at(directory,i,shape)
                    mae=float(np.abs(np.asarray(Image.fromarray(actual).resize((64,36)),float)-np.asarray(Image.fromarray(expected).resize((64,36)),float)).mean()/255)
                    images.append(dict(index=i,coarse_mae=mae,passed=mae<=.08))
                if i<prefix:
                    frame=env.call('source_replay_ticks',purpose='technical_replay',facts=[{k:t[k] for k in ('keys','requested_yaw','requested_pitch')} for t in row['ticks']])['frame']
                    if not state_difference(row['before'],before)['passed'] or not state_difference(row['after'],frame['info'])['passed']:context.append(i)
                else:
                    if i in (0,prefix):
                        # There is no earlier observation in this control generation.
                        # Keep the frozen neutral bootstrap. An incompatible native
                        # first window is evidence, never an oracle warm-start or a
                        # reason to hide the remaining trace. It always fails the gate.
                        if any(any(t['keys']) or abs(t['requested_yaw'])>1e-10 or abs(t['requested_pitch'])>1e-10 for t in row['ticks']):
                            report['bootstrap_incompatibility'].append(dict(
                                index=i,role=row['role'],reason='original_first_window_not_neutral',
                                execution='unchanged_neutral_no_expert_warm_start',
                                original_ticks=[{k:t[k] for k in ('tick','keys','requested_yaw','requested_pitch')} for t in row['ticks']],
                                lost_requested_angles=[sum(t[k] for t in row['ticks']) for k in ('requested_yaw','requested_pitch')],
                                lost_pressed_key_ticks=[sum(t['keys'][k] for t in row['ticks']) for k in range(7)]))
                    if i+1<len(rows):
                        label=derive_plan(rows[i+1]);saturated+=sum(label['saturated'])
                        command=command_from_label(label,frame)
                        if delay_ms:
                            frame=env.call('source_advance',ticks=2)['frame'];events+=frame['events']
                        if not frame['terminated'] and not frame['truncated']:
                            reply=env.call('source_plan_step',action=command)
                            if reply['receipt']['disposition']!='accepted':raise ValueError('QA forecast rejected: '+reply['receipt']['disposition'])
                            frame=reply['frame'];events+=frame['events']
                    else:
                        frame=env.call('source_advance',ticks=boundary(i+1)-frame['tick'])['frame'];events+=frame['events']
                    execution_audit=audit_window(row,events,frame['tick'],terminal=frame['terminated'] or frame['truncated'])
                    if not execution_audit['coverage_passed']:coverage_errors.append(i)
                    key_errors+=execution_audit['key_mismatch_ticks']
                    max_control_error=max(max_control_error,execution_audit['requested_angle_error'])
                    tail=max(tail,execution_audit['zero_input_rotation'])
                actual=frame['info'];expected=row['after']
                track.append(dict(index=i,position_error=float(np.linalg.norm(np.asarray(actual['position'])-expected['position'])),
                    yaw_error=float((actual['yaw']-expected['yaw']+180)%360-180),pitch_error=actual['pitch']-expected['pitch'],
                    expected=expected,actual=actual,events=events,execution_audit=execution_audit))
                if i in (0,len(rows)//2,len(rows)-1) or frame['terminated'] or frame['truncated']:
                    from PIL import Image
                    Image.fromarray(np.frombuffer(frame['_rgb_bytes'],np.uint8).reshape(shape)).save(output/f'after-{i:06d}.png')
                if frame['terminated'] or frame['truncated']:break
            final=track[-1];shots=final['actual']['shots']-rows[0]['before']['shots']
            native_shots=rows[-1]['after']['shots']-rows[0]['before']['shots']
            success_preserved=not rows[-1]['after'].get('is_success') or final['actual'].get('is_success',False)
            complete=len(track)==len(rows) or final['actual'].get('is_success',False)
            report.update(status='completed',windows_replayed=len(track),native_shots=native_shots,actual_shots=shots,
                native_success=rows[-1]['after'].get('is_success'),actual_success=final['actual'].get('is_success'),
                prefix_mismatch_indices=context,handoff_images=images,key_mismatch_ticks=key_errors,
                event_coverage_mismatch_indices=coverage_errors,
                max_control_angle_error=max_control_error,zero_input_rotation=tail,saturated_axes=saturated,
                final={k:final[k] for k in ('position_error','yaw_error','pitch_error')},
                peaks={k:max(abs(t[k]) for t in track) for k in ('position_error','yaw_error','pitch_error')},
                passed=bool(not report['bootstrap_incompatibility'] and complete and success_preserved and shots==native_shots and not context and all(p['passed'] for p in images)
                            and not key_errors and not coverage_errors and tail<1e-6 and max_control_error<1e-5 and not saturated))
            report['usable']=report['passed']
    except BaseException as error:report.update(status='failed',passed=False,usable=False,error=repr(error));raise
    finally:
        write_json(output/'trajectory.json',track);report['wall_seconds']=time.monotonic()-started;write_json(output/'report.json',report)
    return report
