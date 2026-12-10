import copy
import pytest
import torch
from torch import nn
from valorant_lab.navigation.residual_continuation import apply_continuation,validate_stage_accounting,RECIPE_KEYS
from valorant_lab.navigation.state_action_residual import VERSION
from valorant_lab.navigation.travel import frozen_digest


class Tiny(nn.Module):
    schema='navigation-direct-goal-v16'
    architecture={'navigation_state_action_residual':VERSION}
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(31)
            self.fixed=nn.Parameter(torch.randn(3),requires_grad=False)
            self.state_action_residual=nn.Linear(2,3)
    def forward(self,x):return self.state_action_residual(x)+self.fixed


def fixture():
    m=Tiny();opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    cfg={k:0 for k in RECIPE_KEYS}
    cfg.update(parent_sha256='a'*64,manifest_sha256='b'*64,learning_rate=.001,weight_decay=.01,
        transfer={'trainable':[n for n,p in m.named_parameters() if p.requires_grad]})
    return m,opt,cfg


def update(m,opt):
    opt.zero_grad(set_to_none=True)
    loss=m(torch.tensor([[.2,-.7],[1.3,.5]])).square().sum();loss.backward();opt.step()


def snapshot(m,opt,cfg):
    return copy.deepcopy(dict(schema=m.schema,architecture=m.architecture,model=m.state_dict(),optimizer=opt.state_dict(),
        config=cfg,parent_sha256=cfg['parent_sha256'],data_sha256=cfg['manifest_sha256'],updates=2,
        travel_training={'frozen_sha256':frozen_digest(m),'raw_expert_presentations':10}))


def test_split_run_matches_uninterrupted_parameters_and_adam_state():
    m,opt,cfg=fixture()
    for _ in range(2):update(m,opt)
    saved=snapshot(m,opt,cfg);other,new_opt,new_cfg=fixture()
    receipt=apply_continuation(other,new_opt,saved,new_cfg,'c'*64)
    assert receipt['previous_updates']==2 and receipt['optimizer_restored']
    for _ in range(2):update(m,opt);update(other,new_opt)
    assert all(torch.equal(v,other.state_dict()[n]) for n,v in m.state_dict().items())
    for i,state in opt.state_dict()['state'].items():
        assert all(torch.equal(v,new_opt.state_dict()['state'][i][k]) for k,v in state.items())
    assert all(float(s['step'])==2 for s in saved['optimizer']['state'].values())


@pytest.mark.parametrize('change',['manifest','plan','optimizer','base','step','order'])
def test_changed_inputs_fail_before_mutating_candidate(change):
    m,opt,cfg=fixture()
    for _ in range(2):update(m,opt)
    saved=snapshot(m,opt,cfg);other,new_opt,new_cfg=fixture();before=copy.deepcopy(other.state_dict())
    if change=='manifest':saved['data_sha256']='d'*64
    elif change=='plan':saved['config']['batch_plan_sha256']='new-plan'
    elif change=='optimizer':saved['optimizer']['param_groups'][0]['lr']=.1
    elif change=='base':saved['model']['fixed'][0]+=1
    elif change=='step':saved['optimizer']['state'][0]['step']+=1
    elif change=='order':saved['config']['transfer']['trainable'].reverse()
    with pytest.raises(ValueError):apply_continuation(other,new_opt,saved,new_cfg,'c'*64)
    assert all(torch.equal(v,other.state_dict()[n]) for n,v in before.items())
    assert not new_opt.state_dict()['state']


def test_stage_counters_are_distinct_from_cumulative_age():
    m,opt,cfg=fixture()
    for _ in range(2):update(m,opt)
    saved=snapshot(m,opt,cfg);other,new_opt,new_cfg=fixture()
    continuation=apply_continuation(other,new_opt,saved,new_cfg,'c'*64)
    r=dict(continuation=continuation,updates=2,stage_updates=2,cumulative_updates=4,
        raw_expert_presentations=10,stage_expert_presentations=10,cumulative_expert_presentations=20)
    validate_stage_accounting(r)
    for key in ('updates','cumulative_updates','raw_expert_presentations','cumulative_expert_presentations'):
        bad=copy.deepcopy(r);bad[key]+=1
        with pytest.raises(ValueError):validate_stage_accounting(bad)


def test_explicit_reference_expansion_restores_same_adam_but_cannot_change_loss():
    from valorant_lab.navigation.reference_expansion import VERSION as REF_VERSION
    from valorant_lab.navigation.residual_continuation import EXPANSION_VERSION
    m,opt,cfg=fixture()
    cfg['state_reference']=dict(manifest_sha256='d'*64,base_sha256='e'*64,states=2,reference_plan_sha256='f'*64,coefficient=.5)
    for _ in range(2):update(m,opt)
    saved=snapshot(m,opt,cfg);other,new_opt,_=fixture();new_cfg=copy.deepcopy(cfg)
    new_cfg['state_reference'].update(manifest_sha256='1'*64,states=4,reference_plan_sha256='2'*64)
    c=dict(version=REF_VERSION,old_manifest_sha256='d'*64,new_manifest_sha256='1'*64,base_sha256='e'*64,parent_sha256='a'*64,old_states=2,new_states=4,added_ids=['additional-train'],all_original_entries_preserved=True,expert_labels_added=0,split='train')
    with pytest.raises(ValueError,match='recipe changed'):
        apply_continuation(other,new_opt,saved,new_cfg,'c'*64)
    bad=copy.deepcopy(new_cfg);bad['state_reference']['coefficient']=.6
    with pytest.raises(ValueError,match='sampling budget changed'):
        apply_continuation(other,new_opt,saved,bad,'c'*64,reference_expansion=c)
    assert not new_opt.state_dict()['state']
    receipt=apply_continuation(other,new_opt,saved,new_cfg,'c'*64,reference_expansion=c)
    assert receipt['version']==EXPANSION_VERSION and receipt['reference_expansion']==c
    assert all(torch.equal(v,other.state_dict()[n]) for n,v in saved['model'].items())
    for i,state in saved['optimizer']['state'].items():
        assert all(torch.equal(v,new_opt.state_dict()['state'][i][k]) for k,v in state.items())
    validate_stage_accounting(dict(continuation=receipt,updates=2,stage_updates=2,cumulative_updates=4,
        raw_expert_presentations=10,stage_expert_presentations=10,cumulative_expert_presentations=20))
