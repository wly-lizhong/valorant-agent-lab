import copy
import numpy as np
import pytest
from valorant_lab.paired_replay import validate_pairs, paired_rows, mix_paired_batch, balanced_pair_indices


def sample():
    arrays=dict(native=np.zeros((2,12,8,8),np.uint8),replayed=np.ones((2,12,8,8),np.uint8),actions=np.zeros((2,8),np.int64))
    refs=[dict(episode_id='train-1',index=i,position_error=0.,yaw_error=.00001,pitch_error=0.) for i in range(2)]
    manifest=dict(schema='valorant-paired-replay-v1',split='train',samples=refs)
    return arrays,manifest,{('train-1',i):np.zeros(8,np.int64) for i in range(2)}


def test_paired_validation_preserves_valid_human_labels():
    arrays,manifest,labels=sample()
    assert validate_pairs(arrays,manifest,labels,(12,8,8),[9]*8) is arrays


@pytest.mark.parametrize('fault',['dev','unknown','duplicate','label','nan','state','shape','dtype'])
def test_paired_validation_rejects_untrusted_or_misaligned_pairs(fault):
    arrays,manifest,labels=sample()
    if fault=='dev':manifest['split']='dev'
    if fault=='unknown':manifest['samples'][0]['episode_id']='validation-1'
    if fault=='duplicate':manifest['samples'][1]=manifest['samples'][0]
    if fault=='label':arrays['actions'][0,4]=1
    if fault=='nan':manifest['samples'][0]['pitch_error']=float('nan')
    if fault=='state':manifest['samples'][0]['position_error']=.1
    if fault=='shape':arrays['native']=arrays['native'][:1]
    if fault=='dtype':arrays['native']=arrays['native'].astype(float)
    with pytest.raises(ValueError):validate_pairs(arrays,manifest,labels,(12,8,8),[9]*8)


def test_sampling_resumes_exactly_without_overwriting_every_prefix():
    a,b=paired_rows(256,70,.25,8042,10);c,d=paired_rows(256,70,.25,8042,10)
    assert np.array_equal(a,c) and np.array_equal(b,d)
    assert len(a)==64 and len(set(a))==64 and sum(a>=192)<64
    assert not np.array_equal(a,paired_rows(256,70,.25,8042,11)[0])


def test_tensor_mix_does_not_mutate_raw_data_or_original_batch():
    torch=pytest.importorskip('torch')
    images=torch.zeros(32,12,8,8,dtype=torch.uint8);actions=torch.zeros(32,8,dtype=torch.long)
    bank=(torch.ones(4,12,8,8,dtype=torch.uint8),torch.ones(4,8,dtype=torch.long))
    x,y=mix_paired_batch(images,actions,bank,fraction=.25,seed=42,update=0)
    changed=x[:,0,0,0].bool()
    assert int(changed.sum())==8 and torch.all(y[changed]==1) and torch.all(y[~changed]==0)
    assert not images.any() and not actions.any() and torch.all(bank[0]==1)
    x2,y2=mix_paired_batch(images,actions,bank,fraction=.25,seed=42,update=0)
    assert torch.equal(x,x2) and torch.equal(y,y2)


@pytest.mark.parametrize('balance', [0., .5])
def test_paired_rehearsal_exact_resume_and_missing_bank_fail_closed(tmp_path, balance):
    torch=pytest.importorskip('torch')
    from valorant_lab.dataset import EpisodeWriter,load_episodes,sha256
    from valorant_lab.env import ROOT
    from valorant_lab.learning import OfflineSpaces,policy_kwargs
    from valorant_lab.online_learning import RehearsalPPO
    from valorant_lab.scenario import load_scenario,noop
    config=load_scenario(ROOT/'configs/lotus_movement_combat.json');config.update(width=64,height=64)
    for split,seed in (('train',42),('validation',100142)):
        writer=EpisodeWriter(tmp_path/'data',config,seed,source='script_test',split=split)
        for i in range(20):
            action=noop(config)
            if i >= 3:
                action[0]=1
            writer.append(np.full((64,64,3),i+10,np.uint8),action,before={},after={},timing={})
        writer.finish({'is_success':True},accepted=True)
    episodes=load_episodes(tmp_path/'data',config,allow_test_data=True)
    original={p:sha256(p) for p in (tmp_path/'data').rglob('*') if p.is_file()}
    torch.set_num_threads(1)
    model=RehearsalPPO('CnnPolicy',OfflineSpaces(config),n_steps=2,batch_size=2,policy_kwargs=policy_kwargs('normalized'),device='cpu',seed=42)
    options=dict(updates=1,batch_size=8,seed=42,reset_prefix_fraction=.25)
    model.configure_rehearsal(episodes,config,**options)
    arrays=dict(native=np.zeros((2,12,64,64),np.uint8),replayed=np.full((2,12,64,64),35,np.uint8),actions=np.tile(noop(config),(2,1)))
    identity=dict(schema='valorant-paired-replay-v1',npz_sha256='frozen-test',samples=2)
    arrays['actions'][1,4]=0
    model.configure_paired_replay(arrays,identity,variant='replayed',pitch_balance_fraction=balance)
    model._rehearse();model.save(tmp_path/'model.zip')
    loaded=RehearsalPPO.load(tmp_path/'model.zip',device='cpu')
    loaded.configure_rehearsal(episodes,config,**options)
    assert not hasattr(loaded,'_paired_replay_bank')
    with pytest.raises(RuntimeError,match='Reattach paired'):loaded.train()
    with pytest.raises(ValueError,match='changed on resume'):loaded.configure_paired_replay(arrays,identity,variant='native',pitch_balance_fraction=balance)
    with pytest.raises(ValueError,match='changed on resume'):loaded.configure_paired_replay(arrays,identity,variant='replayed',pitch_balance_fraction=.5-balance)
    loaded.configure_paired_replay(arrays,identity,variant='replayed',pitch_balance_fraction=balance)
    assert all(torch.equal(a,b) for a,b in zip(model._rehearsal_batch(),loaded._rehearsal_batch()))
    model._rehearse();loaded._rehearse()
    assert all(torch.equal(p,loaded.policy.state_dict()[k]) for k,p in model.policy.state_dict().items())
    assert original=={p:sha256(p) for p in (tmp_path/'data').rglob('*') if p.is_file()}
    assert len(model._rehearsal_dataset)==20
    model.get_env().close()


def test_pitch_balancing_is_bounded_train_index_resampling_and_reproducible():
    labels=np.array([4]*98+[0,8])
    groups={int(v):np.flatnonzero(labels==v) for v in np.unique(labels)}
    counts=np.zeros(9,dtype=int)
    for step in range(100):
        rows,selected=paired_rows(256,100,.25,8042,step)
        balanced=balanced_pair_indices(selected,groups,.5,8042,step)
        assert np.array_equal(balanced,balanced_pair_indices(selected,groups,.5,8042,step))
        assert np.count_nonzero(balanced!=selected)<=32
        assert np.array_equal(selected,balanced_pair_indices(selected,groups,0.,8042,step))
        counts+=np.bincount(labels[balanced],minlength=9)
    assert .13<counts[0]/counts.sum()<.21 and .13<counts[8]/counts.sum()<.21
    assert set(np.flatnonzero(counts))=={0,4,8}


@pytest.mark.parametrize('fraction', [-.1, .6, float('nan')])
def test_invalid_pitch_balance_rejected(fraction):
    with pytest.raises(ValueError):balanced_pair_indices(np.arange(4),{0:np.arange(4)},fraction,42,0)
