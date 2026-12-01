"""Bounded, resumable PPO course comparisons. No LLM or automatic parameter search."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from datetime import datetime
import math
import os
from pathlib import Path
import re
import signal
import socket
import sys
import time
import zipfile
from .env import ROOT
from .curriculum import load_curriculum
from .scenario import load_scenario, require_contract
from .experiments import (atomic_json, read_json, file_hash, value_hash, contained,
    campaign_identity, output_lock, run_process, GPUSampler, gpu_summary,
    Stage, artifacts_for, validate_artifacts, validate_stage, summarize_gameplay)

SCHEMA = 'valorant-ppo-comparison-v1'


def validate_manifest(m):
    if m.get('schema') != SCHEMA or not 1 <= len(m.get('candidates', [])) <= 3:
        raise ValueError('PPO comparison needs a versioned manifest and 1–3 candidates')
    names = set()
    for c in m['candidates']:
        if (set(c) - {'id', 'curriculum'} or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,40}', c.get('id', ''))
                or c['id'] in names):
            raise ValueError('Candidates may differ only in curriculum; IDs must be unique')
        names.add(c['id'])
    train = m['training']
    required = {'steps','envs','rollout','batch_size','cpu_threads','seed','learning_rate',
                'entropy_coef','target_kl','rehearsal_updates','rehearsal_batch_size','checkpoint_every'}
    if set(train) - {'rehearsal_reset_prefix_fraction'} != required:
        raise ValueError('Unexpected/missing training options; all candidates share the same budget')
    reset_fraction = train.get('rehearsal_reset_prefix_fraction', 0.)
    if (type(reset_fraction) not in (int, float) or not math.isfinite(reset_fraction)
            or not 0 <= reset_fraction <= .5):
        raise ValueError('Reset-prefix fraction must be finite and between 0 and 0.5')
    for k in required - {'learning_rate','entropy_coef','target_kl','seed'}:
        if type(train[k]) is not int or train[k] <= 0:
            raise ValueError('Training counts must be positive integers')
    for k in ('learning_rate','target_kl','entropy_coef'):
        if type(train[k]) not in (int,float) or not math.isfinite(train[k]) or train[k] < (0 if k=='entropy_coef' else 1e-12):
            raise ValueError('Invalid optimizer setting')
    if type(train['seed']) is not int or not 0 <= train['seed'] < 100000:
        raise ValueError('Invalid training RNG seed')
    rollout = train['envs'] * train['rollout']
    if (train['batch_size'] < 2 or rollout % train['batch_size'] or train['steps'] % rollout
            or train['checkpoint_every'] % rollout):
        raise ValueError('Use complete rollouts and minibatches for equal update budgets')
    e = m['evaluation']
    if (set(e) - {'checkpoints','diagnostics'} != {'seed','episodes','workers','cpu_threads','device','scenarios'}
            or type(e['seed']) is not int or e['seed'] < 0
            or any(type(e[k]) is not int or e[k] <= 0 for k in ('episodes','workers','cpu_threads'))
            or e['seed'] + e['episodes'] > 100000 or not 1 <= len(e['scenarios']) <= 8
            or 'train' in e['scenarios']
            or any(not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', k) for k in e['scenarios'])
            or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', e['device'])):
        raise ValueError('Invalid fixed development evaluation bank')
    checkpoints = e.get('checkpoints', [])
    if (not isinstance(checkpoints, list) or len(checkpoints) > 3
            or any(type(n) is not int or not 0 < n < train['steps'] or n % train['checkpoint_every'] for n in checkpoints)
            or sorted(set(checkpoints)) != checkpoints or type(e.get('diagnostics', False)) is not bool):
        raise ValueError('Use up to three sorted saved intermediate checkpoints and a boolean diagnostics flag')
    if m.get('deadline_utc') is not None:
        deadline_timestamp(m['deadline_utc'])
    limits = m['limits']
    if set(limits) != {'total_seconds','train_seconds','evaluate_seconds','attempts_per_stage'}:
        raise ValueError('Explicit time and attempt limits are required')
    if any(type(v) is not int or v <= 0 for v in limits.values()) or limits['attempts_per_stage'] > 3:
        raise ValueError('Time limits must be positive; at most three explicitly resumed attempts')
    return m


def deadline_timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('Absolute deadline must include a timezone')
    return parsed.timestamp()


def exact_checkpoint(directory, steps):
    """Never substitute a newer or partly optimized model for a requested point."""
    matches = []
    for path in sorted(Path(directory).rglob('*.zip')):
        meta_path = path.with_suffix('.json')
        if not meta_path.is_file():
            continue
        meta = read_json(meta_path)
        if meta.get('num_timesteps') != steps or not meta.get('optimization_boundary'):
            continue
        if meta.get('model_sha256') != file_hash(path):
            raise ValueError('Evaluation checkpoint checksum mismatch')
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('Damaged evaluation checkpoint')
        matches.append((path, meta['model_sha256']))
    if not matches or len({sha for _, sha in matches}) != 1:
        raise ValueError('Missing or ambiguous exact evaluation checkpoint')
    return matches[-1][0]


def clean_checkpoint(directory, target):
    """Only complete optimization boundaries can resume an equal-budget run."""
    choices = []
    for path in Path(directory).rglob('*.zip'):
        meta_path = path.with_suffix('.json')
        if not meta_path.is_file():
            continue
        meta = read_json(meta_path)
        steps = meta.get('num_timesteps', 0)
        if not meta.get('optimization_boundary') or type(steps) is not int or not 0 < steps <= target:
            continue
        if meta.get('model_sha256') != file_hash(path):
            raise ValueError('Recovery checkpoint/metadata checksum mismatch')
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('Damaged recovery checkpoint')
        choices.append((steps, str(path)))
    return max(choices) if choices else (0, None)


class PPOComparison:
    def __init__(self, root, data, parent, output, manifest, *, device='cuda', resume=False, gpu_display=False, gpu=0):
        self.root, self.data, self.parent, self.output = map(lambda p: Path(p).resolve(), (root,data,parent,output))
        self.manifest = validate_manifest(manifest)
        if not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) or type(gpu) is not int or gpu < 0:
            raise ValueError('Invalid compute device/GPU')
        self.device, self.resume, self.use_display, self.gpu = device, resume, gpu_display, gpu
        self.state = None

    def identity(self):
        identity = campaign_identity(self.root, self.data, self.manifest, device=self.device,
                                     gpu_display=self.use_display, gpu=self.gpu)
        config = load_scenario(contained(self.root,self.manifest['scenario']))
        meta = require_contract(self.parent, config)
        if meta.get('kind') not in ('ppo','bc') or meta.get('test_only', True):
            raise ValueError('Comparison requires a non-test BC/PPO parent model')
        identity['parent'] = {'path':str(self.parent), 'sha256':file_hash(self.parent),
                             'metadata_sha256':file_hash(self.parent.with_suffix('.json'))}
        identity['curricula'] = {c['id']: load_curriculum(contained(self.root,c['curriculum']),
            self.manifest['training']['envs'], config)[1] if c.get('curriculum') else None
            for c in self.manifest['candidates']}
        return identity

    def save(self):
        atomic_json(self.output / 'state.json', self.state)

    def initialize(self):
        identity = self.identity()
        fingerprint = value_hash(identity)
        path = self.output / 'state.json'
        if path.exists():
            if not self.resume:
                raise ValueError('Existing experiment is retained; use --resume or a new output')
            self.state = read_json(path)
            if (self.state.get('schema') != SCHEMA or self.state['fingerprint'] != fingerprint
                    or value_hash(read_json(self.output/'identity.json')) != fingerprint):
                raise ValueError('Source/data/parent/settings changed; refusing mixed resume')
            for entry in self.state['stages'].values():
                if entry['status'] == 'completed':
                    validate_artifacts(self.output, entry['artifacts'])
                elif entry['status'] == 'running':
                    last = entry['attempts'][-1]
                    if last.get('host') == socket.gethostname() and last.get('pid'):
                        try:
                            os.kill(last['pid'],0)
                        except ProcessLookupError:
                            pass
                        else:
                            raise RuntimeError('A previous child PID may still be running; inspect before resume')
                    last['status'] = entry['status'] = 'interrupted'
            return
        if self.resume or any(p.name != 'runner.lock' for p in self.output.iterdir()):
            raise ValueError('New comparison requires an empty output directory')
        now = time.time_ns()
        self.state = {'schema':SCHEMA, 'fingerprint':fingerprint, 'status':'pending','current_stage':None,
                      'created_ns':now, 'deadline_ns':now+self.manifest['limits']['total_seconds']*10**9,
                      'stages':{}}
        if self.manifest.get('deadline_utc'):
            self.state['deadline_ns'] = min(self.state['deadline_ns'],
                int(deadline_timestamp(self.manifest['deadline_utc']) * 1e9))
        atomic_json(self.output/'identity.json',identity)
        self.save()

    def summary(self):
        candidates = {}
        for c in self.manifest['candidates']:
            item = {'configuration':c,'evaluations':{},'checkpoint_evaluations':{}}
            for key, entry in self.state['stages'].items():
                if not key.startswith(c['id']+'/') or entry['status'] != 'completed':
                    continue
                directory = contained(self.output,entry['artifact_directory'])
                if entry['kind'] == 'train':
                    meta = read_json(directory/'latest.json')
                    item['training'] = {'directory':str(directory), 'timesteps':meta['num_timesteps'],
                        'model_sha256':meta['model_sha256'], 'curriculum':meta.get('curriculum'),
                        'elapsed_seconds':sum(a.get('elapsed_seconds',0) for a in entry['attempts']),
                        'rehearsal':meta.get('rehearsal')}
                else:
                    target = (item['checkpoint_evaluations'].setdefault(str(entry['checkpoint_steps']), {})
                              if entry.get('checkpoint_steps') else item['evaluations'])
                    target[key.split('/')[-1]] = summarize_gameplay(directory/'report.json')
            candidates[c['id']] = item
        atomic_json(self.output/'summary.json', {'schema':SCHEMA, 'status':self.state['status'],
            'current_stage':self.state['current_stage'], 'error':self.state.get('error'),
            'deadline_ns':self.state['deadline_ns'], 'candidates':candidates, 'stages':self.state['stages'],
            'gpu':gpu_summary(self.output/'gpu.jsonl'),
            'note':'Development comparison only. Completion/GPU utilization is not gameplay competence. Final test remains sealed.'})

    def execute(self, candidate, task, env, checkpoint_steps=None):
        name = candidate['id']
        stage_task = f'step-{checkpoint_steps}/{task}' if checkpoint_steps else task
        key = name + '/' + stage_task
        train_stage = task == 'train'
        entry = self.state['stages'].setdefault(key, {'kind':'train' if train_stage else 'evaluate',
                                                    'status':'pending','attempts':[]})
        if entry['status'] == 'completed':
            return
        limits = self.manifest['limits']
        remaining = (self.state['deadline_ns'] - time.time_ns()) / 1e9
        if remaining <= 0 or len(entry['attempts']) >= limits['attempts_per_stage']:
            raise RuntimeError('Absolute deadline or attempt limit reached; no more work launched')
        directory = self.output / name / stage_task / f'attempt-{len(entry["attempts"])+1:03d}'
        directory.mkdir(parents=True,exist_ok=False)
        command = [sys.executable,'-m','valorant_lab.cli']
        t, e = self.manifest['training'], self.manifest['evaluation']
        if train_stage:
            progress, checkpoint = clean_checkpoint(self.output/name/'train',t['steps'])
            # A completed latest checkpoint with a missing runner receipt needs
            # no additional updates, but still needs validation and artifact hashing.
            if progress == t['steps']:
                import shutil
                shutil.copy2(checkpoint,directory/'latest.zip')
                shutil.copy2(Path(checkpoint).with_suffix('.json'),directory/'latest.json')
            command += ['train','--scenario',str(contained(self.root,self.manifest['scenario'])),
                        '--output',str(directory),'--device',self.device,'--eval-every','0',
                        '--rehearsal-data',str(self.data),
                        '--resume' if checkpoint else '--init-policy',checkpoint or str(self.parent)]
            for k,v in {**t,'steps':t['steps']-progress}.items():
                command += ['--'+k.replace('_','-'),str(v)]
            if candidate.get('curriculum'):
                command += ['--curriculum',str(contained(self.root,candidate['curriculum']))]
            required = ('latest.zip','latest.json')
        else:
            progress = None
            training = self.state['stages'][name+'/train']
            model = contained(self.output,training['artifact_directory'])/'latest.zip'
            if checkpoint_steps:
                model = exact_checkpoint(self.output/name/'train', checkpoint_steps)
                entry['checkpoint_steps'] = checkpoint_steps
            command += ['evaluate','--model',str(model),'--scenario',str(contained(self.root,e['scenarios'][task])),
                        '--output',str(directory),'--split','dev']
            for k in ('seed','episodes','workers','cpu_threads','device'):
                command += ['--'+k.replace('_','-'),str(e[k])]
            if e.get('diagnostics'):
                command += ['--diagnostics']
            required = ('report.json',)
        stage = Stage(key,entry['kind'],name,directory,command,required,
                      limits['train_seconds' if train_stage else 'evaluate_seconds'])
        attempt = {'status':'running','started_ns':time.time_ns(),'host':socket.gethostname(),
                   'timeout_seconds':min(remaining,stage.timeout),'command':command,
                   'resumed_optimization_steps':progress,'log':str(directory/'process.log')}
        entry['attempts'].append(attempt)
        entry.update(status='running',artifact_directory=directory.relative_to(self.output).as_posix())
        self.state['current_stage'] = key
        self.save(); self.summary()
        started = time.monotonic()
        def on_started(pid):
            attempt['pid']=pid; self.save()
        try:
            if not (train_stage and progress == t['steps']):
                outcome = run_process(command,cwd=self.root,env=env,log_path=directory/'process.log',
                                      timeout=attempt['timeout_seconds'],on_started=on_started)
                attempt.update(outcome)
                if outcome['returncode'] or outcome['timed_out']:
                    raise RuntimeError(f'{key} failed/timed out; see {directory / "process.log"}')
            if train_stage:
                meta = read_json(directory/'latest.json')
                config = load_scenario(contained(self.root,self.manifest['scenario']))
                require_contract(directory/'latest.zip',config)
                curriculum = (load_curriculum(contained(self.root,candidate['curriculum']),t['envs'],config)[1]
                              if candidate.get('curriculum') else None)
                if (meta['num_timesteps'] != t['steps'] or not meta.get('optimization_boundary')
                        or meta['model_sha256'] != file_hash(directory/'latest.zip')
                        or meta.get('curriculum') != curriculum or meta.get('ppo_rollout_steps') != t['rollout']
                        or meta.get('ppo_batch_size') != t['batch_size']):
                    raise ValueError('Training did not finish the exact optimization budget')
            else:
                validate_stage(stage,self.manifest)
            entry['artifacts'] = artifacts_for(self.output,stage)
            entry['status'] = attempt['status'] = 'completed'
        except BaseException as exc:
            entry['status'] = attempt['status'] = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
            attempt['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            attempt['elapsed_seconds'] = time.monotonic()-started
            attempt['finished_ns'] = time.time_ns()
            self.save(); self.summary()

    def run(self):
        self.output.mkdir(parents=True,exist_ok=True)
        with output_lock(self.output):
            self.initialize()
            if self.state['status'] == 'completed':
                self.summary(); return self.state
            self.state.update(status='running',error=None)
            env = {**os.environ,'PYTHONPATH':str(self.root/'src'),'PYTHONUNBUFFERED':'1',
                   'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
            try:
                with ExitStack() as stack:
                    if self.use_display:
                        from .cloud import gpu_display
                        graphics = stack.enter_context(gpu_display(gpu=self.gpu))
                        env.update(DISPLAY=graphics['DISPLAY'],XAUTHORITY=graphics['XAUTHORITY'],VALORANT_LAB_GPU_REQUIRED='1')
                        env.pop('LIBGL_ALWAYS_SOFTWARE',None)
                    stack.enter_context(GPUSampler(self.output/'gpu.jsonl',self.gpu,lambda:self.state['current_stage']))
                    for candidate in self.manifest['candidates']:
                        self.execute(candidate,'train',env)
                        for point in (*self.manifest['evaluation'].get('checkpoints', []), None):
                            for task in self.manifest['evaluation']['scenarios']:
                                self.execute(candidate,task,env,checkpoint_steps=point)
                    self.state.update(status='completed',current_stage=None)
            except BaseException as exc:
                self.state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                                  error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                self.save(); self.summary()
            return self.state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default=str(ROOT/'configs/ppo-comparison-mixed-v1.json'))
    p.add_argument('--parent',required=True); p.add_argument('--data',required=True)
    p.add_argument('--output',required=True); p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true'); p.add_argument('--gpu-display',action='store_true')
    p.add_argument('--gpu',type=int,default=0)
    args = p.parse_args()
    def interrupted(*_):
        raise KeyboardInterrupt('Runner termination requested')
    signal.signal(signal.SIGTERM,interrupted)
    PPOComparison(ROOT,args.data,args.parent,args.output,read_json(args.manifest),device=args.device,
                  resume=args.resume,gpu_display=args.gpu_display,gpu=args.gpu).run()


if __name__ == '__main__':
    main()
