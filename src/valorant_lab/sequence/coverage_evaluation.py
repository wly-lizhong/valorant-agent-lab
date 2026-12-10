"""Bounded physical preflight and paired lockstep coverage evaluation.

Uses existing environments and batched sequence inference. Diagnostics never
feed the policy. Automatic failure prefixes are context, not expert data.
"""
from __future__ import annotations
import argparse, concurrent.futures as futures, contextlib, json, os, re, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
from ..dataset import sha256, split_seed, write_json
from ..env import ValorantEnv
from ..scenario import contract, digest, validate_scenario
from .contract import NOOP, require_sequence_contract
from .coverage_runtime import verify_runtime
from .coverage_metrics import rollout_metrics
from .sampling_identity import sampling_identity

def _call(env, command, **kwargs):
    response=env.client.call(command,**kwargs)
    return env._observation(response),response

def _view(response):
    return response["diagnostic"]["view"] if response.get("diagnostic") else response.get("view",{})

def run_panel(panel, *, root, output, model_path=None, model_sha256=None,
              workers=4, max_seconds=1800, preflight_only=False, corrections=False,
              expected_runtime=None, look_sampling_seed=None, look_active_first=False,
              combat_readout=None, combat_readout_sha256=None, serialize_policy=False,
              combat_proposal_mode='all_components', combat_readout_kind='validity',
              action_delay_windows=0, share_visual=False, forward_sampling_seed=None,
              combat_validity_readout=None, combat_validity_sha256=None,
              record_observations=False, current_image_association=False, feedback_response='legacy',
              combat_entry_confirmation=1, aim_stability='none', forward_sampling_period=1, forward_confidence=None):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError("Preserve prior panel results")
    if not 1<=workers<=4 or not 1<=max_seconds<=7200:raise ValueError("Bounded panel required")
    if look_sampling_seed is not None and (type(look_sampling_seed) is not int or not 0 <= look_sampling_seed < 2**32):
        raise ValueError("Look sampling seed must be a frozen uint32 or None")
    if type(look_active_first) is not bool or (look_active_first and look_sampling_seed is not None):
        raise ValueError("Choose one explicit look decoding mode")
    if forward_sampling_seed is not None and (type(forward_sampling_seed) is not int
            or not 0 <= forward_sampling_seed < 2**32 or look_sampling_seed is not None
            or look_active_first or preflight_only or corrections):
        raise ValueError('Forward sampling is an isolated zero-update diagnostic, never expert corrections')
    if type(forward_sampling_period) is not int or forward_sampling_period not in (1,3) or (forward_sampling_period!=1 and
            (forward_sampling_seed is None or preflight_only or corrections)):
        raise ValueError('Explicit zero-update forward temporal quantile, never expert corrections')
    if forward_confidence is not None and (type(forward_confidence) is not float or forward_confidence != .9
            or forward_sampling_seed is None or forward_sampling_period != 1 or preflight_only or corrections):
        raise ValueError('Registered confidence decoding is diagnostic only, never expert corrections')
    if combat_readout is not None and (preflight_only or corrections or look_sampling_seed is not None or look_active_first or not combat_readout_sha256):
        raise ValueError('Hybrid diagnostic requires exact head, default navigation, no correction generation')
    if type(serialize_policy) is not bool:raise ValueError('Explicit inference serialization required')
    if combat_proposal_mode not in ('all_components','multiscale_components_v1'):
        raise ValueError('Explicit combat proposal contract')
    factorized = combat_readout_kind in ('validity013-aim003','validity003-legacy')
    if aim_stability not in ('none','actual-motion-two-observation-v1') or (aim_stability!='none' and
            (feedback_response!='delayed-damped-associated-v1' or preflight_only or corrections or combat_entry_confirmation!=1)):
        raise ValueError('Isolated zero-update aim stability only; never expert corrections')
    if type(combat_entry_confirmation) is not int or combat_entry_confirmation not in (1,2) or (combat_entry_confirmation==2 and
            (combat_readout_kind!='validity013-aim003' or feedback_response!='delayed-damped-associated-v1' or preflight_only or corrections)):
        raise ValueError('Two-observation entry is an isolated registered hybrid diagnostic')
    if feedback_response not in ('legacy','delayed-damped-v1','delayed-damped-associated-v1') or (feedback_response!='legacy' and
            (combat_readout_kind!='validity013-aim003' or action_delay_windows!=1 or current_image_association or preflight_only or corrections)):
        raise ValueError('Delayed damping requires isolated013+aim, explicit one-window execution, no corrections')
    if type(current_image_association) is not bool or (current_image_association and
            (combat_readout_kind!='validity013-aim003' or preflight_only or corrections)):
        raise ValueError('Association is an explicit013+aim diagnostic, never expert corrections')
    if factorized != bool(combat_validity_readout and combat_validity_sha256):
        raise ValueError('Layer diagnostic requires both explicit frozen validity inputs')
    if not factorized and (combat_validity_readout or combat_validity_sha256):
        raise ValueError('Extra head cannot silently change a standard comparison')
    if type(record_observations) is not bool or (record_observations and (preflight_only or corrections)):
        raise ValueError('Full diagnostic observations are separate from expert corrections')
    if combat_readout_kind not in ('validity','aim','validity013-aim003','validity003-legacy') or (combat_readout_kind!='validity' and
            (combat_readout is None or combat_proposal_mode!='all_components')):
        raise ValueError('Explicit compatible readout kind required')
    if type(action_delay_windows) is not int or action_delay_windows not in (0,1):
        raise ValueError('Only explicit zero/one-window diagnostics are supported')
    if action_delay_windows and combat_readout is None:
        raise ValueError('Delayed diagnostic requires hybrid control, never expert corrections')
    if type(share_visual) is not bool or (share_visual and (combat_readout is None or
            (workers>1 and not serialize_policy))):
        raise ValueError('Shared vision requires single-image hybrid inference')
    rows=panel["cases"]
    if not 1<=len(rows)<=96 or len({r["id"] for r in rows})!=len(rows):raise ValueError("Unique finite cases required")
    for row in rows:
        if not isinstance(row["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", row["id"]):
            raise ValueError("Unsafe panel case ID")
        if row["split"] not in ("train","validation","dev"):raise ValueError("Final test remains sealed")
        if corrections and row["split"]!="train":raise ValueError("Only train failures can become corrections")
        validate_scenario(row["scenario"])
        c=contract(row["scenario"])
        require_sequence_contract(c)
        if row["scenario"]["max_steps"]>1200:raise ValueError("At most60simulation seconds per case")
        split_seed(row["split"],row["seed"])
    if not preflight_only and (not model_sha256 or sha256(Path(model_path))!=model_sha256):
        raise ValueError("Retained model identity mismatch")
    runtime=verify_runtime(root,expected_runtime) if not preflight_only else None
    output.mkdir(parents=True)
    started=time.monotonic();deadline=started+max_seconds
    report=dict(schema="b003-coverage-evaluation-v1",status="running",panel_sha256=digest(panel),
                model_sha256=model_sha256,learning_updates=0,preflight_only=preflight_only,
                planned_cases=len(rows),workers=workers,episodes=[],clock="lockstep",
                hidden_info_in_policy=False,realtime_certified=False,max_seconds=max_seconds)
    if serialize_policy:report['inference_batch_size']=1
    report.update(action_delay_windows=action_delay_windows,shared_current_frame_vision=share_visual,
                  delay_is_simulated=True,shooting_metric_resolution='one 3-physics-tick action window')
    if record_observations:
        report.update(full_action_before_rgb=True,diagnostic_only=True,train_eligible=False)
    if look_sampling_seed is not None:
        report["action_selection"] = dict(mode="categorical-look-only-v1", temperature=1.,
            seed=look_sampling_seed, heads=["yaw", "pitch"], other_heads="conditional argmax",
            warning="Zero-update decoding diagnostic; neither learned improvement nor smoothness certification")
    if look_active_first:
        report["action_selection"] = dict(mode="active-first-look-v1", active_probability_boundary=.5,
            heads=["yaw", "pitch"], active_class="argmax nonneutral", other_heads="conditional argmax",
            warning="Zero-update decoding diagnostic; not a learned active gate or smoothness certification")
    if forward_sampling_seed is not None:
        report['action_selection'] = dict(mode='categorical-forward-only-v1', temperature=1.,
            seed=forward_sampling_seed, heads=['forward'], other_heads='conditional argmax; explicit combat override unchanged',
            warning='Zero-update experiment; not model learning or smoothness certification')
    if forward_confidence is not None:
        report['action_selection']['forward_confidence'] = forward_confidence
        report['action_selection']['confidence_scope'] = 'high forward only; not a calibrated correctness probability'
    if combat_readout is not None:
        report['control_composition']=dict(mode='E8-navigation-learned-visibility-feedback-combat-v1',
            readout_sha256=combat_readout_sha256,proposal_mode=combat_proposal_mode,readout_kind=combat_readout_kind,
            stop_before_fire_frames=6,missing_observation_hold_frames=4,fire_interval_frames=10,
            policy_updates=0,not_end_to_end_learned=True,not_promotable=True)
        if forward_sampling_period!=1:report['action_selection']['uniform_period_observations']=forward_sampling_period
        if factorized:
            report['control_composition']['validity_source_sha256']=combat_validity_sha256
        if current_image_association:
            report['control_composition']['current_image_association']=dict(version='current-rgb-steering-v1',max_weak_observations=2,min_iou=.5,weak_fire=False)
        if feedback_response!='legacy':report['control_composition']['feedback_response']=feedback_response
        if combat_entry_confirmation!=1:
            report['control_composition']['entry_confirmation']=dict(observations=2,min_iou=.5,first_evidence_stop=True,weak_confirmation=False)
        if aim_stability!='none':report['control_composition']['aim_stability']=aim_stability
    if runtime is not None:
        write_json(output/"runtime-identity.json",runtime)
        report.update(runtime_sha256=digest(runtime),runtime_verified_at_end=False)
    write_json(output/"frozen-panel.json",panel)
    def save():
        report["seconds"]=time.monotonic()-started
        write_json(output/"summary.json",report)
    model=None
    try:
        if not preflight_only:
            import torch
            from .training import load_policy
            from .diagnostic_batch import BatchedSequenceActor
            torch.set_num_threads(4)
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            model,checkpoint=load_policy(model_path,"cuda")
            report["parent_updates"]=checkpoint["progress"]["updates"]
            detector=None
            if combat_readout is not None:
                from .candidate_readout import load_candidate_detector
                from .combat_handoff import BatchedCombatActor
                if factorized:
                    from .factorized_visual_probe import load_factorized_probe
                    detector=load_factorized_probe(combat_readout,combat_readout_sha256,
                        combat_validity_readout,combat_validity_sha256,model,parts=combat_readout_kind)
                elif combat_readout_kind=='aim':
                    from .candidate_aim import load_aim_detector
                    detector=load_aim_detector(combat_readout,combat_readout_sha256,model)
                else:
                    detector=load_candidate_detector(combat_readout,combat_readout_sha256,model,proposal_mode=combat_proposal_mode)
        for first in range(0,len(rows),workers):
            if time.monotonic()>=deadline:raise TimeoutError("Panel wall budget exhausted")
            group=rows[first:first+workers]
            with contextlib.ExitStack() as stack, futures.ThreadPoolExecutor(max_workers=workers) as pool:
                active={}
                actor=None if preflight_only else BatchedSequenceActor(model,share_visual=share_visual,
                    look_sampling_seed=look_sampling_seed, look_active_first=look_active_first,
                    forward_sampling_seed=forward_sampling_seed,forward_sampling_period=forward_sampling_period,
                    forward_confidence=forward_confidence)
                if combat_readout is not None:actor=BatchedCombatActor(actor,detector,current_image_association=current_image_association,feedback_response=feedback_response,entry_confirmation=combat_entry_confirmation,aim_stability=aim_stability)
                if serialize_policy and not preflight_only:
                    from .serial_inference import SerialInferenceActor
                    actor=SerialInferenceActor(actor)
                from .window_delay import WindowDelay
                delay=WindowDelay(action_delay_windows)
                for slot,row in enumerate(group):
                    directory=output/row["id"];directory.mkdir()
                    path=directory/"scenario.json";write_json(path,row["scenario"])
                    env=stack.enter_context(ValorantEnv(path,root=root,timeout=30,startup_timeout=90))
                    frame,response=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
                    initial=response["info"]
                    Image.fromarray(frame).save(directory/"start.png")
                    random_identity=sampling_identity(row['id'],initial['seed'],
                        forward_seed=forward_sampling_seed,look_seed=look_sampling_seed,
                        forward_period=forward_sampling_period)
                    write_json(directory/"start-state.json",{"info":initial,"view":_view(response),
                        "sampling_identity":random_identity})
                    if preflight_only:
                        before=np.array(initial["position"])
                        for _ in range(3):frame,response=_call(env,"step",action=list(NOOP))
                        settled=response["info"]
                        action=list(NOOP);action[0]=1
                        for _ in range(5):frame,response=_call(env,"step",action=action)
                        moved=float(np.linalg.norm(np.array(response["info"]["position"])-np.array(settled["position"])))
                        # A blocked forward heading may be intentional; verify a
                        # side exit independently, without labeling it an expert.
                        if moved<.05:
                            action=list(NOOP);action[1]=2
                            for _ in range(5):frame,response=_call(env,"step",action=action)
                            moved=float(np.linalg.norm(np.array(response["info"]["position"])-np.array(settled["position"])))
                        frame,replayed=_call(env,"reset",seed=split_seed(row["split"],row["seed"]),diagnostic=True)
                        targets=_view(replayed).get("targets",[])
                        require_visible=row["category"] in ("aim_offset","turn_back","kill_continue")
                        visible=any(t.get("head_line_of_sight") and t.get("head_in_viewport") and not t.get("behind_camera") for t in targets)
                        valid=bool(settled.get("grounded") and moved>=.05 and (visible or not require_visible))
                        report["episodes"].append(dict(id=row["id"],category=row["category"],split=row["split"],
                            valid=valid,grounded=settled.get("grounded"),movable_distance=moved,
                            reset_position_delta=float(np.linalg.norm(np.array(replayed["info"]["position"])-before)),
                            visible_target=visible,visibility_required=require_visible,
                            reachable_goal="not established by this short probe",expert_labels_created=0))
                        save();continue
                    # Stable public case ID only seeds randomness, never becomes
                    # a policy feature or target. Worker scheduling is irrelevant.
                    if look_sampling_seed is None and forward_sampling_seed is None:
                        actor.reset(slot)
                    else:
                        actor.reset(slot, sampling_key=random_identity['policy_sampling_key'])
                    delay.reset(slot)
                    evidence=None
                    if record_observations:
                        from .diagnostic_capture import FullObservationTrace
                        evidence=stack.enter_context(FullObservationTrace(directory,max_frames=row['scenario']['max_steps']))
                    active[slot]=dict(row=row,env=env,dir=directory,frame=frame,initial=initial,
                        observation_info=initial,observation_view=_view(response),consumed_wall=time.time(),evidence=evidence,
                        trace=[],frames={0:frame.copy()} if corrections else None,
                        video=[Image.fromarray(frame)],latency=[],stream=stack.enter_context((directory/"trace.jsonl").open("w")),
                        started=time.monotonic())
                if preflight_only:continue
                for step in range(max(r["scenario"]["max_steps"] for r in group)):
                    if not active:break
                    if time.monotonic()>=deadline:raise TimeoutError("Panel wall budget exhausted")
                    slots=list(active);at=time.perf_counter()
                    predictions,_=actor.act(slots,[active[s]["frame"] for s in slots])
                    latency=(time.perf_counter()-at)*1000
                    scheduled=[delay.submit(s,step,a) for s,a in zip(slots,predictions)]
                    actions=[a for a,source_frame in scheduled]
                    jobs=[pool.submit(_call,active[s]["env"],"step",action=a.tolist()) for s,a in zip(slots,actions)]
                    for slot,action,prediction,schedule,job in zip(slots,actions,predictions,scheduled,jobs):
                        item=active[slot];frame,response=job.result();info=response["info"]
                        if combat_readout is not None and info['action_applied']!=action.tolist():
                            raise ValueError('Hybrid execution acknowledgement mismatch')
                        actor.acknowledge(slot,info["action_applied"])
                        row={"observation_frame":step,"requested_action":action.tolist(),"info":info}
                        row.update(predicted_action=prediction.tolist(),executed_prediction_frame=schedule[1])
                        if item['evidence'] is not None:
                            row['action_observation']=item['evidence'].record(step,item['frame'],item['observation_info'],item['observation_view'],client_consumed_wall=item['consumed_wall'])
                            row['actual_execution_interval']=[item['observation_info']['simulation_time'],info['simulation_time']]
                            row['actual_execution_timebase']='lockstep simulation seconds'
                        item.update(observation_info=info,observation_view=_view(response),consumed_wall=time.time())
                        if combat_readout is not None:row['combat_handoff']=actor.last[slot]
                        item["trace"].append(row);item["stream"].write(json.dumps(row)+"\n")
                        item["latency"].append(latency);item["frame"]=frame
                        if corrections:item["frames"][step+1]=frame.copy()
                        if (step+1)%8==0 and len(item["video"])<151:item["video"].append(Image.fromarray(frame))
                        terminal=response["terminated"] or response["truncated"]
                        if terminal or step+1>=item["row"]["scenario"]["max_steps"]:
                            metrics=rollout_metrics(item["initial"],item["trace"])
                            entry=dict(id=item["row"]["id"],category=item["row"]["category"],split=item["row"]["split"],
                                **metrics,completed_episode=bool(terminal),final=info,
                                inference_batch_p95_ms=float(np.percentile(item["latency"],95)),
                                inference_batch_p99_ms=float(np.percentile(item["latency"],99)),
                                wall_seconds=time.monotonic()-item["started"],engine_metadata=dict(item["env"].engine_metadata))
                            if combat_readout is not None:
                                from collections import Counter
                                entry['control_mode_steps']=dict(Counter(t['combat_handoff']['mode'] for t in item['trace']))
                            if corrections and terminal and not info["is_success"]:
                                from ..takeover import create_takeover_case
                                try:
                                    case=create_takeover_case(output/"corrections",item["row"]["scenario"],
                                        split_seed("train",item["row"]["seed"]),item["trace"],item["frames"],
                                        initial_state=item["initial"],split="train",model_hash=model_sha256)
                                    entry["correction_case"]=str(case.relative_to(output))
                                except ValueError as error:
                                    entry["correction_unavailable"]=str(error)
                            Image.fromarray(frame).save(item["dir"]/"final.png")
                            item["video"][0].save(item["dir"]/"rollout.webp",save_all=True,append_images=item["video"][1:],
                                                 duration=400,loop=0,quality=75)
                            report["episodes"].append(entry)
                            del active[slot];save()
                    if step%40==0:
                        write_json(output/"progress.json",{"completed":len(report["episodes"]),"active_step":step,
                            "updated_unix":time.time(),"panel_sha256":report["panel_sha256"]})
        if runtime is not None:
            verify_runtime(root,runtime)
            if sha256(Path(model_path))!=model_sha256:raise ValueError("Model changed during evaluation")
            if combat_readout is not None and sha256(Path(combat_readout))!=combat_readout_sha256:
                raise ValueError('Readout changed during evaluation')
            if factorized and sha256(Path(combat_validity_readout))!=combat_validity_sha256:
                raise ValueError('Separate validity readout changed during evaluation')
            report["runtime_verified_at_end"]=True
        report["status"]="completed"
        report["strict_successes"]=sum(e.get("strict_success",False) for e in report["episodes"])
        report["valid_prechecks"]=sum(e.get("valid",False) for e in report["episodes"])
        report["evaluation_episodes_per_hour"]=len(report["episodes"])*3600/max(time.monotonic()-started,1e-6)
        save()
        if preflight_only and report["valid_prechecks"]!=len(rows):
            raise ValueError("Some scenes failed physical preflight; do not release them for recording")
        return report
    except BaseException as error:
        report.update(status="failed",first_error=repr(error),first_traceback=traceback.format_exc())
        save();raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--model",type=Path)
    p.add_argument("--model-sha256");p.add_argument("--workers",type=int,default=4)
    p.add_argument("--max-seconds",type=int,default=1800)
    p.add_argument("--preflight-only",action="store_true");p.add_argument("--corrections",action="store_true")
    p.add_argument("--expected-runtime",type=Path,help="Shared frozen runtime JSON for baseline and candidates")
    p.add_argument('--combat-readout',type=Path);p.add_argument('--combat-readout-sha256')
    p.add_argument('--serialize-policy',action='store_true',help='Parallel environments with unchanged single-image inference')
    p.add_argument('--combat-readout-kind',choices=('validity','aim','validity013-aim003','validity003-legacy'),default='validity')
    p.add_argument('--combat-validity-readout',type=Path);p.add_argument('--combat-validity-sha256')
    p.add_argument('--record-observations',action='store_true',help='Lossless diagnostic evidence, never expert data')
    p.add_argument('--current-image-association',action='store_true',help='Experimental current-RGB steering continuity; weak evidence never fires')
    p.add_argument('--feedback-response',choices=('legacy','delayed-damped-v1','delayed-damped-associated-v1'),default='legacy')
    p.add_argument('--combat-entry-confirmation',type=int,choices=(1,2),default=1,help='Opt-in current-frame entry confirmation diagnostic')
    p.add_argument('--action-delay-windows',type=int,choices=(0,1),default=0)
    p.add_argument('--share-visual',action='store_true')
    p.add_argument('--forward-sampling-seed',type=int,help='Opt-in zero-update forward categorical diagnostic')
    args=p.parse_args()
    from ..cloud import gpu_display
    with gpu_display() as environment:
        os.environ.update(environment);os.environ["VALORANT_LAB_GPU_REQUIRED"]="1"
        result=run_panel(json.loads(args.panel.read_text()),root=args.root,output=args.output,
            model_path=args.model,model_sha256=args.model_sha256,workers=args.workers,
            max_seconds=args.max_seconds,preflight_only=args.preflight_only,corrections=args.corrections,
            expected_runtime=json.loads(args.expected_runtime.read_text(encoding="utf-8")) if args.expected_runtime else None,
            combat_readout=args.combat_readout,combat_readout_sha256=args.combat_readout_sha256,serialize_policy=args.serialize_policy,
            combat_readout_kind=args.combat_readout_kind,action_delay_windows=args.action_delay_windows,share_visual=args.share_visual,
            forward_sampling_seed=args.forward_sampling_seed,
            combat_validity_readout=args.combat_validity_readout,combat_validity_sha256=args.combat_validity_sha256,
            record_observations=args.record_observations,current_image_association=args.current_image_association,
            feedback_response=args.feedback_response,combat_entry_confirmation=args.combat_entry_confirmation)
    print(json.dumps({k:result[k] for k in ("status","planned_cases","seconds","strict_successes")}))
if __name__=="__main__":main()

