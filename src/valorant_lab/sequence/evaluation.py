"""Bounded simulator evaluation for original TF, converted source and new BC."""
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image
from ..dataset import split_seed, sha256, write_json
from ..env import ValorantEnv, ROOT
from ..scenario import load_scenario, contract, FINE_LOOK
from .action_bridge import map_source_outputs, SourceClock


class SourceActor:
    def __init__(self, reference, backend="tensorflow", device="cpu"):
        self.backend, self.device = backend, device
        reference = Path(reference)
        if backend == "tensorflow":
            import os
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(4)
            tf.config.threading.set_inter_op_parallelism_threads(1)
            path = reference/"ak47_sub_55k_drop_d4_dmexpert_28_stateful.json"
            # Only the model already checked/exported by probe_csgo_tensorflow.py.
            self.model = tf.keras.models.model_from_json(path.read_text(encoding="utf-8"))
            weights = path.with_suffix(".h5"); self.model.load_weights(str(weights))
            self.identity = {"json": sha256(path), "weights": sha256(weights), "framework": "tensorflow", "version": tf.__version__}
        else:
            import torch
            from .initialization import verify_export
            from .keras_compat import SourcePolicy
            verify_export(reference)
            parity = json.loads((reference/"torch-parity.json").read_text(encoding="utf-8"))
            if not parity["passed"]: raise ValueError("Source parity not passed")
            with np.load(reference/"csgo-weights.npz", allow_pickle=False) as arrays:
                self.model = SourcePolicy(json.loads((reference/"architecture.json").read_text(encoding="utf-8")), arrays).to(device).eval()
            self.identity = {"weights": sha256(reference/"csgo-weights.npz"), "framework": "pytorch", "version": torch.__version__}
        self.reset()

    def reset(self):
        if self.backend == "tensorflow": self.model.reset_states()
        self.state = None; self.clock = SourceClock(); self.mapping = None
        self.held = np.array([0,0,0,4,4,0,0,0],np.int64)

    def act(self, rgb):
        if self.clock.tick():
            if self.backend == "tensorflow":
                import tensorflow as tf
                pixels = tf.image.resize(rgb[None], (150,280), method="bilinear")[..., ::-1]
                outputs = self.model(pixels[:,None], training=False).numpy()[0,0]
            else:
                import torch
                from .policy import resize_rgb
                with torch.no_grad():
                    pixels = torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to(self.device)
                    outputs, self.state, _ = self.model(resize_rgb(pixels), self.state)
                    outputs = outputs[0].cpu().numpy()
            self.held, self.mapping = map_source_outputs(outputs)
        return self.held.copy()

    def observe_executed(self, action): pass # source model has no previous-action input


def evaluate(*, backend, model_path, scenario, output, root=ROOT, split="dev", seed=144,
             episodes=1, max_steps=1200, max_seconds=1800, device="cpu", video_stride=0, video_max_frames=300):
    if split not in ("train", "validation", "dev") or not 1 <= episodes <= 64 or not 1 <= max_steps <= 1800 or not 1 <= max_seconds <= 7200:
        raise ValueError("Explicit bounded evaluation required; final test is sealed")
    if not 0 <= seed < 100000 or seed+episodes > 100000: raise ValueError("Seed boundary")
    if not 0 <= video_stride <= 20 or not 1 <= video_max_frames <= 600: raise ValueError("Video budget required")
    output = Path(output)
    if output.exists(): raise FileExistsError("Preserve existing evaluation")
    config = load_scenario(scenario)
    if (config.get("yaw_bins") != FINE_LOOK or config.get("pitch_bins") != FINE_LOOK
            or config["physics_hz"] != 60 or config["action_repeat"] != 3):
        raise ValueError("Evaluation action/time contract mismatch")
    from .data import public_goal
    public_goal({"scenario":config})
    if backend == "sequence":
        from .training import load_policy
        from .policy import StatefulPolicy
        model, checkpoint = load_policy(model_path, device)
        actor = StatefulPolicy(model, device)
        identity = {"checkpoint":sha256(Path(model_path)), "updates":checkpoint["progress"]["updates"],
                    "frozen_identity":checkpoint["frozen_identity"]}
    elif backend in ("tf-source", "torch-source"):
        actor = SourceActor(model_path, "tensorflow" if backend == "tf-source" else "pytorch", device)
        identity = actor.identity
    else: raise ValueError("Unknown policy backend")
    output.mkdir(parents=True)
    started = time.monotonic(); results = []
    deadline = started+max_seconds
    with ValorantEnv(scenario, root=root) as env:
        for index in range(episodes):
            engine_seed = split_seed(split,seed+index)
            actor.reset()
            frame, info = env.reset(options={"engine_seed":engine_seed})
            directory = output/f"episode-{index:04d}"; directory.mkdir()
            Image.fromarray(frame).save(directory/"start.png")
            write_json(directory/"start-state.json", info)
            inference=[]; intervals=[]; previous=time.monotonic(); total=0.; terminal=False
            video=[Image.fromarray(frame)] if video_stride else []
            with (directory/"trace.jsonl").open("w",encoding="utf-8") as stream:
                for step in range(min(max_steps,config["max_steps"])):
                    if time.monotonic() >= deadline: break
                    at=time.perf_counter(); action=actor.act(frame)
                    milliseconds=(time.perf_counter()-at)*1000; inference.append(milliseconds)
                    frame,reward,terminated,truncated,info=env.step(action)
                    if "action_applied" not in info: raise ValueError("Engine did not acknowledge execution")
                    actor.observe_executed(np.asarray(info["action_applied"],dtype=np.int64))
                    now=time.monotonic(); intervals.append((now-previous)*1000); previous=now; total+=reward
                    row={"observation_frame":step,"requested_action":action.tolist(),"info":info,"reward":reward,
                         "inference_ms":milliseconds,"source_mapping":getattr(actor,"mapping",None)}
                    stream.write(json.dumps(row)+"\n")
                    if step % 200 == 0 and step <= 1400: Image.fromarray(frame).save(directory/f"frame-{step:04d}.png")
                    if video_stride and (step+1)%video_stride == 0 and len(video)<video_max_frames:
                        video.append(Image.fromarray(frame))
                    if terminated or truncated: terminal=True; break
            if not inference: raise TimeoutError("No steps within evaluation budget")
            Image.fromarray(frame).save(directory/"final.png")
            if video:
                video[0].save(directory/"rollout.webp",save_all=True,append_images=video[1:],
                              duration=50*video_stride,loop=0,lossless=True)
            results.append({"engine_seed":engine_seed,"success":bool(terminal and info["is_success"]),
                            "final":info,"reward":total,"termination_reason":info.get("termination_reason") if terminal else "probe_budget",
                            "completed_episode":terminal,"engine_metadata":dict(env.engine_metadata),
                            "inference_p95_ms":float(np.percentile(inference,95)),
                            "observation_interval_p95_ms":float(np.percentile(intervals,95)),
                            "realtime_timing_pass":False,"assistance_count":0,
                            "video":{"frames":len(video),"stride":video_stride,"playback":"simulation_time_not_wall_clock",
                                     "capped":bool(video and len(video)==video_max_frames)}})
            if time.monotonic() >= deadline: break
    report={"schema":"valorant-sequence-evaluation-v1","backend":backend,"identity":identity,"scenario":config,
            "contract":contract(config),"split":split,"clock":"lockstep","episodes":results,
            "success_rate":sum(x["success"] for x in results)/len(results),"assistance_count":0,
            "seconds":time.monotonic()-started,"planned_episodes":episodes,"budget_steps":max_steps,
            "not_realtime_certification":True,"hidden_info_in_policy":False}
    write_json(output/"report.json",report)
    from ..experiments import summarize_gameplay
    summary=summarize_gameplay(output/"report.json")
    # Original recovery course keeps its extra strict camera criterion.
    strict=[bool(e["success"] and (e["camera_quality"]["goal_and_sustained_level_finish"] if "recovery" in config["id"] else True)) for e in summary["episodes"]]
    summary["strict_successes"]=sum(strict); summary["strict_episodes"]=len(strict)
    summary["missed_targets"] = sum(max(0,r["final"].get("enemies_spawned",0)-r["final"].get("kills",0)) for r in results)
    summary["missed_targets_definition"]="Spawned targets not killed; not a measure of visually exposed targets ignored. Inspect preserved frames."
    write_json(output/"summary.json",summary)
    return summary
