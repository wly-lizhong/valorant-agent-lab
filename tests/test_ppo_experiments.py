import copy
import time
from pathlib import Path
import zipfile
import pytest
from valorant_lab import ppo_experiments as ex
from valorant_lab.scenario import contract, load_scenario


@pytest.fixture
def manifest():
    return ex.read_json(ex.ROOT/'configs/ppo-comparison-mixed-v1.json')


@pytest.mark.parametrize('value', [-.1, .51, float('nan'), float('inf'), True, '0.25'])
def test_reset_prefix_manifest_rejects_unbounded_values(manifest, value):
    manifest['training']['rehearsal_reset_prefix_fraction'] = value
    with pytest.raises(ValueError, match='Reset-prefix fraction'):
        ex.validate_manifest(manifest)


def test_reset_prefix_manifest_reaches_training_command(tmp_path, manifest, monkeypatch):
    manifest['training']['rehearsal_reset_prefix_fraction'] = .25
    ex.validate_manifest(manifest)
    runner = comparison(tmp_path, manifest)
    calls = []
    def capture(command, **kwargs):
        calls.append(command)
        return {'returncode':1, 'timed_out':False, 'elapsed_seconds':0.}
    monkeypatch.setattr(ex, 'run_process', capture)
    with pytest.raises(RuntimeError, match='failed'):
        runner.execute(manifest['candidates'][0], 'train', {})
    assert calls[0][calls[0].index('--rehearsal-reset-prefix-fraction') + 1] == '0.25'


@pytest.mark.parametrize('fault',['budget','four','override','duplicate','test','seed','train-seed','unbounded','partial'])
def test_comparison_rejects_unfair_or_unbounded_plans(manifest,fault):
    if fault=='budget': manifest['training']['envs']=0
    if fault=='four': manifest['candidates']*=2
    if fault=='override': manifest['candidates'][1]['learning_rate']=.1
    if fault=='duplicate': manifest['candidates'][1]['id']='single-course'
    if fault=='test': manifest['evaluation']['split']='test'
    if fault=='seed': manifest['evaluation']['seed']=99999
    if fault=='train-seed': manifest['training']['seed']=100000
    if fault=='unbounded': manifest['limits']['attempts_per_stage']=4
    if fault=='partial': manifest['training']['steps']+=1
    with pytest.raises(ValueError): ex.validate_manifest(manifest)


def checkpoint(directory,steps,*,clean=True,meta=None):
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'latest.zip'
    with zipfile.ZipFile(path,'w') as archive: archive.writestr('fixture','not a trained model')
    ex.atomic_json(path.with_suffix('.json'),{**(meta or {}),'num_timesteps':steps,
        'optimization_boundary':clean,'model_sha256':ex.file_hash(path)})
    return path


def test_recovery_never_counts_partial_rollouts_and_detects_tampering(tmp_path):
    clean=checkpoint(tmp_path/'a',1024)
    checkpoint(tmp_path/'b',1536,clean=False)
    assert ex.clean_checkpoint(tmp_path,2048)==(1024,str(clean))
    clean.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='checksum'): ex.clean_checkpoint(tmp_path,2048)


def comparison(tmp_path,manifest):
    runner=ex.PPOComparison(ex.ROOT,tmp_path/'data',tmp_path/'parent.zip',tmp_path/'out',manifest,device='cpu')
    runner.output.mkdir()
    runner.identity=lambda:{'immutable':'fixture'}
    runner.initialize()
    return runner


def test_failed_stage_preserves_files_attempt_limit_and_absolute_deadline(tmp_path,manifest,monkeypatch):
    runner=comparison(tmp_path,manifest)
    calls=[]
    def fail(command,**kwargs):
        calls.append(command)
        Path(kwargs['log_path']).write_text('fixture failure',encoding='utf-8')
        return {'returncode':1,'timed_out':False,'elapsed_seconds':.01}
    monkeypatch.setattr(ex,'run_process',fail)
    candidate=manifest['candidates'][0]
    for _ in range(2):
        with pytest.raises(RuntimeError,match='failed'): runner.execute(candidate,'train',{})
    assert len(calls)==2
    assert (runner.output/'single-course/train/attempt-001/process.log').read_text()=='fixture failure'
    with pytest.raises(RuntimeError,match='limit'): runner.execute(candidate,'train',{})
    runner.state['deadline_ns']=time.time_ns()-1
    with pytest.raises(RuntimeError,match='deadline'): runner.execute(manifest['candidates'][1],'train',{})
    assert len(calls)==2


def test_resume_keeps_identity_deadline_and_uses_only_clean_checkpoint(tmp_path,manifest,monkeypatch):
    runner=comparison(tmp_path,manifest)
    deadline=runner.state['deadline_ns']
    t=manifest['training']
    meta={'contract':contract(load_scenario(ex.ROOT/manifest['scenario'])),
          'ppo_rollout_steps':t['rollout'],'ppo_batch_size':t['batch_size'],'curriculum':None}
    clean=checkpoint(runner.output/'single-course/train/attempt-001',8192,meta=meta)
    checkpoint(runner.output/'single-course/train/attempt-001/partial',8704,clean=False)
    runner.state['stages']['single-course/train']={'kind':'train','status':'failed','attempts':[{'status':'failed'}]}
    runner.save(); runner.resume=True; runner.initialize()
    assert runner.state['deadline_ns']==deadline
    commands=[]
    def finish(command,**kwargs):
        commands.append(command)
        checkpoint(Path(command[command.index('--output')+1]),t['steps'],meta=meta)
        return {'returncode':0,'timed_out':False,'elapsed_seconds':.01}
    monkeypatch.setattr(ex,'run_process',finish)
    runner.execute(manifest['candidates'][0],'train',{})
    command=commands[0]
    assert command[command.index('--resume')+1]==str(clean)
    assert int(command[command.index('--steps')+1])==t['steps']-8192
    assert runner.state['stages']['single-course/train']['status']=='completed'
    runner.identity=lambda:{'immutable':'changed'}
    with pytest.raises(ValueError,match='changed'): runner.initialize()


@pytest.mark.parametrize('points', [[1], [16384,8192], [8192,8192], [65536], [True], [8192]*4])
def test_invalid_intermediate_evaluations_are_rejected(manifest,points):
    manifest['evaluation']['checkpoints']=points
    with pytest.raises(ValueError,match='intermediate'): ex.validate_manifest(manifest)


def test_external_deadline_survives_resume(tmp_path,manifest):
    manifest['deadline_utc']='2026-11-30T16:30:00+00:00'
    runner=comparison(tmp_path,manifest)
    cap=int(ex.deadline_timestamp(manifest['deadline_utc'])*1e9)
    assert runner.state['deadline_ns'] <= cap
    before=runner.state['deadline_ns']
    runner.resume=True; runner.initialize()
    assert runner.state['deadline_ns']==before
    manifest['deadline_utc']='2026-11-30T16:30:00'
    with pytest.raises(ValueError,match='timezone'): ex.validate_manifest(manifest)


def test_exact_evaluation_checkpoint_does_not_use_later_or_partial_model(tmp_path):
    early=checkpoint(tmp_path/'a',8192)
    checkpoint(tmp_path/'b',16384)
    checkpoint(tmp_path/'c',32768,clean=False)
    assert ex.exact_checkpoint(tmp_path,8192)==early
    with pytest.raises(ValueError,match='Missing'): ex.exact_checkpoint(tmp_path,32768)
    early.write_bytes(b'damaged')
    with pytest.raises(ValueError,match='checksum'): ex.exact_checkpoint(tmp_path,8192)


def test_intermediate_stage_uses_exact_model_and_keeps_final_stage_separate(tmp_path,manifest,monkeypatch):
    manifest['evaluation']['checkpoints']=[8192]
    runner=comparison(tmp_path,manifest)
    folder=runner.output/'single-course/train/attempt-001'
    final=checkpoint(folder,65536)
    early=checkpoint(folder/'checkpoints',8192)
    runner.state['stages']['single-course/train']={'kind':'train','status':'completed',
        'artifact_directory':folder.relative_to(runner.output).as_posix(), 'attempts':[]}
    captured=[]
    def fail(command,**kwargs):
        captured.append(command)
        return {'returncode':1,'timed_out':False}
    monkeypatch.setattr(ex,'run_process',fail)
    monkeypatch.setattr(runner,'summary',lambda:None)
    with pytest.raises(RuntimeError): runner.execute(manifest['candidates'][0],'route',{},8192)
    with pytest.raises(RuntimeError): runner.execute(manifest['candidates'][0],'route',{})
    assert [cmd[cmd.index('--model')+1] for cmd in captured]==[str(early),str(final)]
    assert 'single-course/step-8192/route' in runner.state['stages']
    assert 'single-course/route' in runner.state['stages']
