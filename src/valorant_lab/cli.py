from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .env import ROOT, NOOP, ValorantNavigationEnv, validate_assets
from .scenario import load_scenario, require_contract

DEFAULT_TASK = ROOT / "configs/lotus_movement_combat.json"


def smoke(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with ValorantNavigationEnv(args.scenario) as env:
        first, info = env.reset(seed=args.seed)
        if float(first.std()) < 2:
            raise RuntimeError("RGB observation appears blank; inspect the rendering display")
        Image.fromarray(first).save(output / "reset.png")
        initial_position = np.array(info["position"])
        action = env.noop.copy()
        action[0] = 1
        total_reward = 0.0
        transitions = []
        for step in range(args.steps):
            frame, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            transitions.append({"reward": reward, "terminated": terminated, "truncated": truncated, **info})
            if terminated or truncated:
                break
        moved = float(np.linalg.norm(np.array(info["position"]) - initial_position))
        if moved < 0.1:
            raise RuntimeError("Movement action did not move the player; inspect spawn/collision")
        Image.fromarray(frame).save(output / "after.png")
        expected_time = len(transitions) * env.config["action_repeat"] / env.config["physics_hz"]
        if abs(info["simulation_time"] - expected_time) > 0.002:
            raise RuntimeError("Simulation advanced outside controlled steps")
        # A second episode exercises fast reset and firing.
        env.reset(seed=args.seed)
        fire = env.noop.copy()
        fire[6] = 1
        _, _, _, _, fire_info = env.step(fire)
        if fire_info["ammo"] >= 25:
            raise RuntimeError("Fire action did not consume ammunition")
        result = {"scenario": env.config["id"], "transitions": len(transitions),
            "movement_metres": moved, "total_reward": total_reward,
            "elapsed_seconds": time.monotonic() - started,
            "success": bool(info["is_success"]), "fire_ammo": fire_info["ammo"], "trace": transitions}
        (output / "smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "trace"}, indent=2))


def make_vector_env(scenario, count, seed, assignments=None, *, recovery_reward=None):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecTransposeImage
    def factory(path):
        def create():
            env = ValorantNavigationEnv(path)
            if recovery_reward is not None and env.config['id'] == 'lotus-recovery-v1':
                from .view_recovery import RecoveryReward
                env = RecoveryReward(env, **recovery_reward)
            return Monitor(env)
        return create
    factories = [factory(path) for path in (assignments or [scenario] * count)]
    if len(factories) != count:
        raise ValueError('Worker assignment count mismatch')
    raw = DummyVecEnv(factories) if count == 1 else SubprocVecEnv(factories, start_method="spawn")
    raw.seed(seed)
    # Four recent first-person frames; no position/HUD ground truth appended.
    return VecTransposeImage(VecFrameStack(raw, n_stack=4, channels_order="last"))


def train(args):
    import torch
    import math
    import signal
    from stable_baselines3 import PPO
    from .learning import POLICY_KWARGS, TrainingCallback, metadata, save_model, initialize_ppo_from_bc
    from .online_learning import RehearsalPPO
    reset_prefix_fraction = getattr(args, "rehearsal_reset_prefix_fraction", 0.)
    if (not math.isfinite(reset_prefix_fraction) or not 0 <= reset_prefix_fraction <= .5
            or (reset_prefix_fraction and not getattr(args, "rehearsal_data", None))):
        raise ValueError("Reset-prefix rehearsal requires --rehearsal-data and a finite fraction in [0, 0.5]")
    if (not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.entropy_coef) or args.entropy_coef < 0
            or not math.isfinite(args.target_kl) or args.target_kl <= 0):
        raise ValueError("PPO learning rate/KL must be positive and entropy coefficient nonnegative")
    resume_overrides = {key: getattr(args, option, None) for key, option in
                        (("learning_rate", "resume_learning_rate"), ("target_kl", "resume_target_kl"))}
    resume_overrides = {key: value for key, value in resume_overrides.items() if value is not None}
    if resume_overrides and not args.resume:
        raise ValueError("Resume overrides require --resume")
    if any(not math.isfinite(value) or value <= 0 for value in resume_overrides.values()):
        raise ValueError("Resume overrides must be positive and finite")
    torch.set_num_threads(args.cpu_threads)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and ((output / "latest.zip").exists() or (output / "checkpoints").exists()):
        raise ValueError("PPO output already contains training artifacts; use --resume or a fresh directory")
    scenario = Path(args.scenario).resolve()
    config = load_scenario(scenario)
    init_policy = getattr(args, 'init_policy', None)
    parent = args.resume or args.init_bc or init_policy
    parent_meta = require_contract(parent, config) if parent else {}
    if init_policy and parent_meta.get('kind') not in ('bc', 'ppo'):
        raise ValueError('--init-policy requires a BC or PPO policy checkpoint')
    from .curriculum import load_curriculum, validate_resume_curriculum
    curriculum_path = getattr(args, 'curriculum', None)
    assignments, curriculum = load_curriculum(curriculum_path, args.envs, config) if curriculum_path else (None, None)
    if args.resume:
        validate_resume_curriculum(parent_meta, curriculum, config)
    if args.init_bc and parent_meta.get("kind") != "bc":
        raise ValueError("--init-bc requires a BC checkpoint; use --resume for PPO")
    if args.resume and parent_meta.get("kind") != "ppo":
        raise ValueError("--resume requires PPO; use --init-bc for a BC checkpoint")
    rehearsal_data = getattr(args, "rehearsal_data", None)
    separate_critic = getattr(args, "separate_critic", False)
    if args.resume and bool(parent_meta.get("rehearsal")) != bool(rehearsal_data):
        raise ValueError("Resume must preserve the checkpoint's rehearsal mode and original training data")
    algorithm = RehearsalPPO if rehearsal_data else PPO
    manifest = {"scenario": config, "seed": args.seed,
        "device": args.device, "environments": args.envs, "additional_timesteps": args.steps,
        "resume": args.resume, "init_bc": args.init_bc, "init_policy": init_policy,
        "curriculum": curriculum, "resume_overrides": resume_overrides,
        "packages": {p: importlib.metadata.version(p)
            for p in ["torch", "gymnasium", "stable-baselines3", "numpy"]}}
    (output / ("run-" + str(time.time_ns()) + ".json")).write_text(json.dumps(manifest, indent=2))
    env = make_vector_env(scenario, args.envs, args.seed, assignments)
    meta = metadata(config, "ppo", episodes=parent_meta.get("episodes", []),
                    test_only=parent_meta.get("test_only", False), parent=parent,
                    curriculum=curriculum, initialization='resume' if args.resume else 'fresh_optimizer')
    if parent:
        from .dataset import sha256
        meta['parent_sha256'] = sha256(Path(parent))
    model = None
    previous_term = signal.getsignal(signal.SIGTERM)
    def terminate_training(_signum, _frame):
        raise KeyboardInterrupt("PPO training deadline or termination requested")
    signal.signal(signal.SIGTERM, terminate_training)
    try:
        if args.resume:
            # Loading otherwise reseeds the new environment with the checkpoint's
            # old seed, silently discarding --seed and repeating its scene stream.
            # Keep fitted weights and Adam moments; change saved hyperparameters
            # only through explicit resume-specific options.
            model = algorithm.load(args.resume, env=env, device=args.device, seed=args.seed, **resume_overrides)
            if "learning_rate" in resume_overrides:
                # Loading Adam also restores its param-group LR. Match the new
                # constant schedule before the first update without resetting moments.
                for group in model.policy.optimizer.param_groups:
                    group["lr"] = resume_overrides["learning_rate"]
            if separate_critic and model.policy.share_features_extractor:
                raise ValueError("Cannot split the critic on resume; initialize a new experiment from BC")
            model.tensorboard_log = str(output / "tensorboard")
        else:
            options = dict(n_steps=args.rollout, batch_size=args.batch_size, n_epochs=4,
                learning_rate=args.learning_rate, gamma=0.99, seed=args.seed,
                ent_coef=args.entropy_coef, target_kl=args.target_kl,
                device=args.device, verbose=1, tensorboard_log=str(output / "tensorboard"))
            if args.init_bc or init_policy:
                model = initialize_ppo_from_bc(env, args.init_bc or init_policy, separate_critic=separate_critic,
                                               algorithm_class=algorithm, **options)
            else:
                model = algorithm("CnnPolicy", env, policy_kwargs={**POLICY_KWARGS,
                                  "share_features_extractor": not separate_critic}, **options)
        if rehearsal_data:
            from .dataset import load_episodes
            episodes = load_episodes(rehearsal_data, config, allow_test_data=meta["test_only"])
            # A new environment seed must not reset the saved demonstration sampler.
            # Its identity/counter continue across PPO segments independently.
            rehearsal_seed = (parent_meta["rehearsal"]["seed"]
                              if args.resume else args.seed)
            details = model.configure_rehearsal(episodes, config,
                updates=getattr(args, "rehearsal_updates", 4),
                batch_size=getattr(args, "rehearsal_batch_size", 256), seed=rehearsal_seed,
                reset_prefix_fraction=reset_prefix_fraction)
            provenance = {e['id']: e for e in meta['episodes']}
            for _, e in episodes:
                if e['split'] == 'train':
                    provenance[e['episode_id']] = {'id': e['episode_id'], 'case_key': e['case_key'],
                                                   'split': 'train', 'case_id': e.get('case_id')}
            meta['episodes'] = list(provenance.values())
            print(json.dumps({"event": "rehearsal_ready", **details}), flush=True)
        meta.update(policy_variant=parent_meta.get("policy_variant", "legacy"),
                    resume_overrides=resume_overrides,
                    online_training_seed_partition=[0, 100000],
                    training_rng_seed=model.seed, ppo_rollout_steps=model.n_steps,
                    ppo_batch_size=model.batch_size, ppo_epochs=model.n_epochs,
                    ppo_learning_rate=float(model.lr_schedule(1)), entropy_coef=model.ent_coef,
                    target_kl=model.target_kl,
                    separate_critic=not model.policy.share_features_extractor,
                    feature_dropout_disabled=not any(isinstance(m, torch.nn.Dropout) and m.p > 0
                                                    for m in model.policy.modules()))
        print(json.dumps({"event": "ppo_ready", **{key: meta[key] for key in
            ("training_rng_seed", "ppo_rollout_steps", "ppo_batch_size", "ppo_epochs",
             "ppo_learning_rate", "entropy_coef", "target_kl")}}), flush=True)
        callback = TrainingCallback(output, meta, args)
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=not bool(args.resume))
    except KeyboardInterrupt:
        print("Interrupted; saving the current checkpoint.")
    finally:
        try:
            if model is not None:
                save_model(model, output / "latest.zip", meta)
        finally:
            try:
                env.close()
            finally:
                signal.signal(signal.SIGTERM, previous_term)


def evaluate(args):
    from .evaluation import evaluate as run
    run(args)


def record(args):
    from .recording import record as run
    run(args)


def bc_train(args):
    from .learning import bc_train as run
    run(args)


def queue(args):
    from .corrections import list_queue
    list_queue(args)


def replay(args):
    from .replay import replay as run
    run(args)


def web_control(args):
    from .web_control import serve
    serve(args)


def doctor(args):
    local_path = ROOT / "local.json"
    if not local_path.exists():
        raise SystemExit("Missing local.json. Run scripts/bootstrap.py first.")
    local = json.loads(local_path.read_text())
    checks = {name: Path(local[name]).exists() for name in ("godot", "dotnet", "project")}
    checks["compiled_engine"] = bool(list(Path(local["project"]).glob(".godot/mono/temp/bin/Debug/CaValAim.dll")))
    if local.get("maps_dir"):
        checks["lotus_assets"] = validate_assets(Path(local["maps_dir"]), "lotus")
    else:
        checks["lotus_assets"] = False
    try:
        import torch
        checks["cuda_available"] = torch.cuda.is_available()
        checks["torch"] = torch.__version__
    except ImportError:
        checks["torch"] = "not installed (pip install -e '.[train]')"
    print(json.dumps(checks, indent=2))
    if not all(checks.get(k) for k in ["godot", "dotnet", "project", "compiled_engine", "lotus_assets"]):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="独立 FPS 训练环境")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor").set_defaults(func=doctor)
    smoke_parser = commands.add_parser("smoke")
    smoke_parser.add_argument("--output", default="runs/smoke")
    smoke_parser.add_argument("--steps", type=int, default=16)
    smoke_parser.set_defaults(func=smoke)
    training = commands.add_parser("train")
    training.add_argument("--output", default="runs/ppo-movement-combat")
    training.add_argument("--steps", type=int, default=100000)
    training.add_argument("--envs", type=int, default=1)
    training.add_argument("--curriculum", help="Compatible course manifest; fixed allocation across workers")
    training.add_argument("--rollout", type=int, default=256)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--cpu-threads", type=int, default=4)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--entropy-coef", type=float, default=0.)
    training.add_argument("--target-kl", type=float, default=.02)
    training.add_argument("--resume-learning-rate", type=float,
                          help="Explicit constant learning-rate override for --resume; otherwise preserve checkpoint")
    training.add_argument("--resume-target-kl", type=float,
                          help="Explicit KL early-stop target override for --resume; otherwise preserve checkpoint")
    training.add_argument("--separate-critic", action="store_true",
                          help="Separate actor/critic visual encoders when initializing from BC")
    training.add_argument("--rehearsal-data", help="Optional accepted human demonstrations; train split only")
    training.add_argument("--rehearsal-updates", type=int, default=4)
    training.add_argument("--rehearsal-batch-size", type=int, default=256)
    training.add_argument("--rehearsal-reset-prefix-fraction", type=float, default=0.,
                          help="Train-only zero-history reset examples; 0 disables, maximum 0.5")
    training.add_argument("--checkpoint-every", type=int, default=10000)
    initial = training.add_mutually_exclusive_group()
    initial.add_argument("--resume")
    initial.add_argument("--init-bc")
    initial.add_argument("--init-policy", help="Fork BC/PPO policy weights with a fresh optimizer and new course/data settings")
    training.add_argument("--eval-every", type=int, default=25000, help="Development evaluation interval; 0 disables")
    training.add_argument("--eval-episodes", type=int, default=3)
    training.add_argument("--device", default="auto")
    training.set_defaults(func=train)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--history-padding", choices=["zero", "repeat-first"], default="zero",
                            help="Experimental reset-history comparison; does not change training or saved policy defaults")
    evaluation.add_argument("--model", required=True)
    evaluation.add_argument("--episodes", type=int, default=10)
    evaluation.add_argument("--device", default="auto")
    evaluation.add_argument("--action-selection", choices=["mode", "sample"], default="mode",
                            help="Default greedy policy, or opt-in categorical sampling diagnostic")
    evaluation.add_argument("--action-temperature", type=float, default=1.)
    evaluation.add_argument("--sampling-seed", type=int, default=0,
                            help="Independent policy-sampling replicate; engine seed bank is unchanged")
    evaluation.add_argument("--cpu-threads", type=int, default=4,
                            help="PyTorch CPU thread budget shared across evaluation workers")
    evaluation.add_argument("--workers", type=int, default=1,
                            help="Independent lockstep game processes; realtime/case evaluation stays serial")
    evaluation.add_argument("--output", default="runs/evaluation")
    evaluation.add_argument("--split", choices=["train", "dev", "validation", "test"], default="dev")
    evaluation.add_argument("--queue", help="Full-prefix takeover queue; requires --split train --workers 1")
    evaluation.add_argument("--case", help="Verify/replay one takeover case, or restart a legacy correction case")
    evaluation.add_argument("--realtime", action="store_true", help="Keep simulation running during inference")
    evaluation.add_argument("--save-frames", action="store_true")
    evaluation.add_argument("--diagnostics", action="store_true",
                            help="Capture bounded event images and action probabilities; diagnostic I/O affects timing")
    evaluation.add_argument("--diagnostic-frames", type=int, default=24)
    evaluation.add_argument("--diagnostic-interval", type=int, default=40)
    inspection = commands.add_parser("inspect-evaluation", help="Generate an offline Chinese diagnostic page")
    inspection.add_argument("--report", required=True)
    inspection.add_argument("--output", required=True)
    def inspect_evaluation(args):
        from .gameplay_diagnostics import render_diagnostics
        print(render_diagnostics(args.report, args.output))
    inspection.set_defaults(func=inspect_evaluation)
    evaluation.set_defaults(func=evaluate)
    recording = commands.add_parser("record", help="本地键鼠示范采集")
    recording.add_argument("--output", default="runs/demonstrations")
    recording.add_argument("--episodes", type=int, default=1)
    recording.add_argument("--split", choices=["train", "validation"], default="train")
    recording.add_argument("--case")
    recording.add_argument("--mouse-scale", type=float, default=.08, help="Degrees per relative mouse pixel before quantization")
    recording.set_defaults(func=record)
    native = commands.add_parser("record-native", help="本机原生窗口录制；无需远程桌面或 pygame")
    native.add_argument("--scenario", default=str(DEFAULT_TASK))
    native.add_argument("--output", default="runs/demonstrations-v215")
    native.add_argument("--seed", type=int, default=42)
    native.add_argument("--split", choices=["train", "validation"], default="train")
    native.add_argument("--case")
    native.set_defaults(func=lambda args: __import__("valorant_lab.native_capture", fromlist=["run"]).run(args))
    bc = commands.add_parser("bc-train", help="从画面与动作训练，可在无游戏进程的云服务器运行")
    bc.add_argument("--data", required=True)
    bc.add_argument("--output", default="runs/bc")
    bc.add_argument("--epochs", type=int, default=10)
    bc.add_argument("--batch-size", type=int, default=32)
    bc.add_argument("--cpu-threads", type=int, default=4)
    bc.add_argument("--learning-rate", type=float, default=3e-4)
    bc.add_argument("--device", default="auto")
    bc.add_argument("--precision", choices=["fp32", "amp-fp16"], default="fp32",
                    help="Optional CUDA mixed precision; validation and saved parameters remain FP32")
    bc.add_argument("--data-cache", choices=["auto", "cpu", "cuda", "stream"], default="auto",
                    help="Decode once within budget; auto prefers CUDA, then CPU, then bounded streaming")
    bc.add_argument("--cache-mib", type=int, default=1024,
                    help="Total decoded train+validation cache budget in MiB (default: 1024)")
    bc.add_argument("--checkpoint-every-epochs", type=int, default=1,
                    help="Persist latest and best every N epochs, plus first/final; validate every epoch")
    bc.add_argument("--policy-variant", choices=["legacy", "normalized", "normalized-relu", "normalized-dropout", "spatial-dropout"], default="legacy",
                    help="Opt-in normalized visual features; legacy saved policies remain compatible")
    bc.add_argument("--class-balance", choices=["none", "sqrt"], default="none",
                    help="Train-only bounded inverse-square-root class weights; retain negative examples")
    bc.add_argument("--class-weight-cap", type=float, default=8., help="Maximum rare/majority class weight ratio")
    bc.add_argument("--initial-idle-policy", choices=["keep", "skip"], default="keep",
                    help="Opt-in train-only exclusion of leading complete no-ops; RGB history and validation stay intact")
    bc.add_argument("--resume", action="store_true", help="Resume the last complete BC checkpoint in --output")
    bc.add_argument("--allow-test-data", action="store_true", help="Pipeline checks only; marks model test_only")
    bc.set_defaults(func=bc_train)
    questions = commands.add_parser("queue", help="列出系统生成的人工纠错任务")
    questions.add_argument("--queue", default="runs/ppo-movement-combat/corrections")
    questions.set_defaults(func=queue)
    playback = commands.add_parser("replay", help="按原始种子和动作重放示范，检查状态一致性")
    playback.add_argument("--episode", required=True)
    playback.add_argument("--output", default="runs/replay")
    playback.add_argument("--paced", action="store_true")
    playback.set_defaults(func=replay)
    browser = commands.add_parser("web", help="中文浏览器示范与纠错入口；云端运行游戏")
    browser.add_argument("--host", default="127.0.0.1")
    browser.add_argument("--port", type=int, default=8765)
    browser.add_argument("--origin", action="append", help="Exact browser origin; repeat for multiple hosts")
    browser.add_argument("--output", default="runs/demonstrations")
    browser.add_argument("--queue", default="runs/ppo-movement-combat/corrections")
    browser.add_argument("--state-dir", default="runs/web")
    browser.add_argument("--token-file", default="runs/web/access-token")
    browser.add_argument("--max-frame-age-ms", type=float, default=250,
                         help="Lockstep round-trip warning threshold; does not reject an episode")
    browser.add_argument("--max-input-hold-ms", type=float, default=250,
                         help="Maximum display-to-input sample time before excluding a demonstration")
    browser.add_argument("--control-timeout", type=float, default=3)
    browser.add_argument("--allow-software", action="store_true", help="CPU rendering diagnostics only, not cloud performance acceptance")
    browser.set_defaults(func=web_control)
    for sub in (smoke_parser, training, evaluation, recording, bc):
        sub.add_argument("--scenario", default=str(ROOT / "configs/lotus_navigation.json") if sub is smoke_parser else str(DEFAULT_TASK),
                         help="Scenario JSON; smoke defaults to navigation self-test, other commands to movement/combat")
        sub.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("steps", "envs", "rollout", "batch_size", "episodes", "cpu_threads", "checkpoint_every", "epochs", "eval_episodes", "cache_mib", "checkpoint_every_epochs", "workers", "rehearsal_updates", "rehearsal_batch_size"):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command == "train" and args.rollout * args.envs < args.batch_size:
        parser.error("rollout * envs must be >= batch-size")
    if args.command == "train" and (args.rollout * args.envs < 2 or args.batch_size < 2):
        parser.error("PPO advantage normalization requires at least two samples and batch-size >= 2")
    if hasattr(args, "eval_every") and args.eval_every < 0:
        parser.error("--eval-every must be nonnegative")
    if hasattr(args, "seed") and not 0 <= args.seed < 100000:
        parser.error("--seed must be in [0, 100000)")
    for name in ("learning_rate", "mouse_scale", "max_frame_age_ms", "max_input_hold_ms", "control_timeout"):
        if hasattr(args, name) and (not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.command == "web" and not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    args.func(args)


if __name__ == "__main__":
    main()
