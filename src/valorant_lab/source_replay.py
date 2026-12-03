"""Bounded native-fact and derived-label replay. No policy/model is loaded."""
from pathlib import Path
from contextlib import closing
import time
import numpy as np
from .env import ROOT, ValorantEnv
from .dataset import write_json, sha256
from .source_capture import load_replay_clip, derive_window, KEY_COLUMNS, state_difference, frame_at
from .sequence.source_runtime import boundary


def assess_replay_behavior(rows, track, *, angle_limit=2.):
    """Conservative sequence review, separate from the historical end-state gate."""
    issues=[]
    peaks={k:max((abs(t[k]) for t in track),default=0.)
           for k in ('position_error','yaw_error','pitch_error','shot_error')}
    if max(peaks['yaw_error'],peaks['pitch_error'])>angle_limit:
        issues.append('intermediate_angle_exceeds_final_tolerance')
    expected_shots=sum(r['after']['shots']-r['before']['shots'] for r in rows)
    actual_shots=sum(t['actual_after']['shots']-t['actual_before']['shots'] for t in track)
    if expected_shots!=actual_shots:issues.append('shot_count_changed')
    if track and rows[-1]['after'].get('is_success') and not track[-1]['actual_after'].get('is_success'):
        issues.append('original_task_success_lost')
    labels=[derive_window(r) for r in rows]
    return dict(passed=not issues,issues=issues,peak_errors=peaks,
                expected_shots=expected_shots,actual_shots=actual_shots,
                masked_button_windows=sum(bool(l['unstable_buttons']) for l in labels),
                saturated_windows=sum(any(l['saturated']) for l in labels),
                note='Stricter diagnostic review; does not change labels, old end-state limits, or task success.')


def replay_clip(directory, output, *, root=ROOT, mode='raw', delay_ms=0):
    if mode not in ('raw','derived') or delay_ms not in (0,25) or mode=='raw' and delay_ms:
        raise ValueError('Use frozen raw / derived / derived+25ms conditions')
    directory,output=Path(directory),Path(output)
    meta,rows=load_replay_clip(directory)
    if meta.get('protocol') == 'source-plan-v2' and mode != 'raw':
        raise ValueError('Use replay_source_plan for formal v2 derived actions')
    output.mkdir(parents=True,exist_ok=False)
    scenario=output/'scenario.json';write_json(scenario,meta['scenario'])
    started=time.monotonic();differences=[];track=[];frame=None;pictures=[];context_differences=[]
    prefix_windows=sum(row['role']=='replay_context' for row in rows)
    history_indices=set(range(max(0,prefix_windows-3),prefix_windows+1)) if prefix_windows else set()
    report={'schema':'source-replay-report-v1','clip_id':meta['clip_id'],
            'capture_sha256':sha256(directory/'capture.json'),'mode':mode,'delay_ms':delay_ms,
            'learning_updates':0,'status':'running','raw_state_limits':{'position':.02,'angle_degrees':.03},
            'derived_limits':{'final_position':.5,'final_angle_degrees':2.,'shot_count_error':1},
            'labels_are_context_only':meta['purpose']=='technical_qa'}
    try:
        with closing(ValorantEnv(scenario,root=root)) as env:
            env.client.allow_binary_rgb=True
            reset_command='source_plan_reset' if meta.get('protocol')=='source-plan-v2' else 'source_reset'
            frame=env.client.call(reset_command,seed=meta['engine_seed'],rgb_transport='raw-bytes-v1')['frame']
            for i,row in enumerate(rows):
                if time.monotonic()-started>180:raise TimeoutError('Replay 180-second wall limit')
                actual_before=frame['info']
                before=state_difference(row['before'],frame['info'])
                if (mode=='raw' and i in {0,1,2,3,len(rows)//2,len(rows)-1}) or i in history_indices:
                    from PIL import Image
                    shape=(meta['scenario']['height'],meta['scenario']['width'],3)
                    actual=np.frombuffer(frame['_rgb_bytes'],np.uint8).reshape(shape)
                    expected=frame_at(directory,i,shape)
                    a=np.asarray(Image.fromarray(actual).resize((64,36)),float)
                    b=np.asarray(Image.fromarray(expected).resize((64,36)),float)
                    error=float(np.abs(a-b).mean()/255)
                    pictures.append(dict(index=i,coarse_mae=error,passed=error<=.08,
                                         purpose='handoff_history' if i in history_indices else 'raw_cross_platform'))
                native_context=row['role']=='replay_context'
                if mode=='raw' or native_context:
                    frame=env.client.call('source_replay_ticks',purpose='technical_replay',facts=[
                        {k:t[k] for k in ('keys','requested_yaw','requested_pitch')} for t in row['ticks']])['frame']
                else:
                    label=derive_window(row)
                    command=dict(schema='csgo-full-v1',episode=frame['episode'],epoch=frame['epoch'],
                                 decision=i,observation=i,start=boundary(i),end=boundary(i+1),
                                 keys=[bool(label['labels'][k]) for k in KEY_COLUMNS],
                                 yaw=label['executable_angles'][0],pitch=label['executable_angles'][1])
                    delayed_events=[]
                    if delay_ms:
                        # Two 60Hz slots = 33.33ms; conservative ceiling of 25ms.
                        # The world continues under previous held keys; no old mouse is repeated.
                        delayed_events=env.client.call('source_advance',ticks=2)['frame'].get('events',[])
                    reply=env.client.call('source_step',action=command)
                    if reply['receipt']['disposition']!='accepted':raise ValueError('Derived replay command rejected')
                    frame=reply['frame']
                after=state_difference(row['after'],frame['info'])
                if (native_context and (not before['passed'] or not after['passed'])) or (prefix_windows and i==prefix_windows and not before['passed']):
                    context_differences.append(i)
                if not before['passed'] or not after['passed']:differences.append({'index':i,'before':before,'after':after})
                expected=row['after'];actual=frame['info']
                track.append({'index':i,'position_error':float(np.linalg.norm(np.asarray(expected['position'])-actual['position'])),
                              'yaw_error':float((actual['yaw']-expected['yaw']+180)%360-180),
                              'pitch_error':actual['pitch']-expected['pitch'],
                              'shot_error':actual['shots']-expected['shots'],
                              # Offline diagnostics only, never policy observations or labels.
                              'actual_before':actual_before,'actual_after':actual,
                              'expected_after':expected,
                              'events':([] if mode=='raw' or native_context else delayed_events)+frame.get('events',[]),
                              'execution_role':'native_context' if native_context else mode})
                if (differences and i==differences[0]['index']) or i in (0,len(rows)//2,len(rows)-1):
                    from PIL import Image
                    shape=(meta['scenario']['height'],meta['scenario']['width'],3)
                    Image.fromarray(np.frombuffer(frame['_rgb_bytes'],np.uint8).reshape(shape)).save(output/f'after-{i:06d}.png')
            final={k:track[-1][k] for k in ('index','position_error','yaw_error','pitch_error','shot_error')}
            limits=report['derived_limits']
            end_passed=(final['position_error']<=limits['final_position'] and abs(final['yaw_error'])<=limits['final_angle_degrees']
                        and abs(final['pitch_error'])<=limits['final_angle_degrees'] and abs(final['shot_error'])<=limits['shot_count_error'])
            behavior=assess_replay_behavior(rows,track,angle_limit=limits['final_angle_degrees'])
            context_images=[p for p in pictures if p['purpose']=='handoff_history']
            context_review=dict(windows=prefix_windows,state_mismatch_indices=context_differences,
                history_indices=sorted(history_indices),images=context_images,
                passed=not context_differences and all(p['passed'] for p in context_images))
            report.update(status='completed',windows=len(rows),simulation_seconds=boundary(len(rows))/60,
                native_state_matches=not differences,state_mismatches=len(differences),
                first_differences=differences[:4],final=final,
                images=pictures,
                end_state_passed=end_passed,behavior_review=behavior,
                context_replay='native_actual_inputs',context_review=context_review,
                passed=(not differences and all(x['passed'] for x in pictures)) if mode=='raw' else end_passed and behavior['passed'] and context_review['passed'],
                note='Derived differences are reported, never used to rewrite raw actions or expert masks.')
    except BaseException as error:
        report.update(status='failed',error=repr(error),passed=False);raise
    finally:
        # Partial trajectories must survive a real engine/protocol error too.
        write_json(output/'trajectory.json',track)
        report['windows_replayed']=len(track)
        report['wall_seconds']=time.monotonic()-started;write_json(output/'report.json',report)
    return report
