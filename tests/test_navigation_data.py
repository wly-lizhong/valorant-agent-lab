import json
import numpy as np
import pytest
from valorant_lab.navigation.data import NavigationDataset,file_sha
from valorant_lab.navigation.observation import HUD,VERSION,NOOP


def make(tmp_path,*,partition='train',bad_prefix=False,bad_alignment=False):
    a=np.tile(NOOP,(3,1));a[0,0]=1;prev=np.vstack([NOOP,a[:-1]])
    if bad_alignment:prev[1]=NOOP
    path=tmp_path/'e.npz';expert=np.array([bad_prefix,True,True])
    np.savez(path,rgb=np.zeros((3,150,280,3),np.uint8),minimap=np.zeros((3,224,224,3),np.uint8),
        actions=a,previous_actions=prev,goals=np.zeros((3,12),np.float32),expert=expert,valid=np.ones(3,bool),
        capture_time=np.array([1.,1.05,1.1]),frame_id=np.arange(3),dt=np.full(3,.05),phase=np.array([0,2,2]))
    manifest={'schema':'navigation-trajectories-v1','hud':HUD,'observation':VERSION,'episodes':[
        {'id':'e','split':partition,'group_id':'origin','family':'turn','approved':True,'source':'human_correction',
        'quality':{'strict_success':True,'false_arrival':False},'file':'e.npz','sha256':file_sha(path),'frames':3,'expert_frames':int(expert.sum())}]}
    p=tmp_path/'manifest.json';p.write_text(json.dumps(manifest));return p


def test_real_prefix_retained_but_not_expert(tmp_path):
    dataset=NavigationDataset(make(tmp_path));data=dataset.episode(0)
    assert data['expert'].tolist()==[False,True,True]
    assert data['previous_actions'][1,0]==1 and len(data['rgb'])==3
    assert list(dataset.windows(1))==[(0,1,2),(0,2,3)]


def test_prefix_and_off_by_one_cannot_enter_bc(tmp_path):
    for name,kwargs in [('prefix',{'bad_prefix':True}),('offset',{'bad_alignment':True})]:
        d=tmp_path/name;d.mkdir()
        with pytest.raises(ValueError):NavigationDataset(make(d,**kwargs)).episode(0)


def test_validation_and_shared_source_group_not_train(tmp_path):
    p=make(tmp_path,partition='validation')
    with pytest.raises(ValueError):NavigationDataset(p,split='train')
    m=json.loads(p.read_text());m['episodes'].append({**m['episodes'][0],'id':'second','split':'train'})
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError):NavigationDataset(p)
