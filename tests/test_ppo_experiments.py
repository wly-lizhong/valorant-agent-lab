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
