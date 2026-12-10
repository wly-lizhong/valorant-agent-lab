import copy
import json
import numpy as np
import pytest
from valorant_lab.navigation.reference_expansion import merge,certify,sha,validate_transition


def make(root,name,*,split='train'):
    root.mkdir();d=dict(fusion=np.zeros((2,256),np.float32),condition=np.array([[0,0,0,4]]*2),
        phase=np.array([2,2]),eligible=np.ones(2,bool),expert=np.zeros(2,bool),
        owner_navigation=np.ones(2,bool),actual_matches=np.ones(2,bool),valid=np.ones(2,bool),parked=np.zeros(2,bool))
    for j,size in enumerate((3,3,3,9)):d['logits_'+str(j)]=np.zeros((2,size),np.float32)
    file=root/'states.npz';np.savez_compressed(file,**d)
    e=dict(id=name,split=split,strict_success=True,false_arrival=False,max_stall=0.,frames=2,eligible=2,expert_frames=0,file=file.name,sha256=sha(file))
    m=dict(schema='navigation-reference-states-v1',role='reference-consistency-only',train_eligible=False,admitted=True,parent_sha256='a'*64,base_sha256='b'*64,episodes=[e])
    p=root/'manifest.json';p.write_text(json.dumps(m));return p


def test_expansion_keeps_old_bytes_and_never_adds_experts(tmp_path):
    a=make(tmp_path/'a','old');b=make(tmp_path/'b','new');original=a.read_bytes()
    p,c=merge(a,sha(a),b,sha(b),tmp_path/'merged')
    assert a.read_bytes()==original and c['old_states']==2 and c['new_states']==4
    assert c['added_ids']==['new'] and c['expert_labels_added']==0
    m=json.loads(p.read_text());assert m['train_eligible'] is False
    old=dict(manifest_sha256=sha(a),base_sha256='b'*64,states=2,reference_plan_sha256='c'*64,coefficient=.5)
    new={**old,'manifest_sha256':sha(p),'states':4,'reference_plan_sha256':'d'*64}
    validate_transition(old,new,c)
    for key,value in [('coefficient',.6),('states',5),('reference_plan_sha256','c'*64)]:
        bad={**new,key:value}
        with pytest.raises(ValueError):validate_transition(old,bad,c)
    m['episodes'][0]['max_stall']=1.;p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='removed or relabelled'):certify(a,sha(a),p,sha(p))


@pytest.mark.parametrize('bad',['validation','duplicate','different-base'])
def test_invalid_sources_fail_before_creating_output(tmp_path,bad):
    a=make(tmp_path/'a','old');b=make(tmp_path/'b','old' if bad=='duplicate' else 'new',split='validation' if bad=='validation' else 'train')
    if bad=='different-base':
        m=json.loads(b.read_text());m['base_sha256']='e'*64;b.write_text(json.dumps(m))
    target=tmp_path/'merged'
    with pytest.raises(ValueError):merge(a,sha(a),b,sha(b),target)
    assert not target.exists()
