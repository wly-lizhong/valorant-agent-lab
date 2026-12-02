"""No engine/model files. Verify bounded orchestration and real-execution metrics."""
import copy
from dataclasses import asdict
import time
import pytest

from valorant_lab.sequence.plan_evaluation import (default_plan, validate_plan, validate_candidate_provenance,
    run_episode, aggregate, policy_frame, require_engineering_gate, comparison_execution_validity)
from valorant_lab.sequence.plan_training import PlanTrainConfig, DATASET_SCHEMA, RUN_SCHEMA
from valorant_lab.sequence.source_plan import SCHEMA, LABEL_VERSION
from valorant_lab.sequence.source_runtime import boundary
from valorant_lab.scenario import digest


def test_pair_budget_and_dev_seed_contract():
    plan=default_plan();validate_plan(plan)
    assert len(plan['cases'])*2==24 and plan['max_simulation_seconds']==30 and plan['max_seconds']==1200
    for key,value in [('split','test'),('max_seconds',1201),('max_simulation_seconds',31)]:
        bad=copy.deepcopy(plan);bad[key]=value
        with pytest.raises(ValueError):validate_plan(bad)
    for cases in [plan['cases']+[plan['cases'][0]], [plan['cases'][0]]*2,
                  [dict(scene='lotus_route',seed_index=100000)], [dict(scene='../private',seed_index=1)]]:
        bad=copy.deepcopy(plan);bad['cases']=cases
        with pytest.raises(ValueError):validate_plan(bad)


def provenance():
    clip=dict(clip_id='plan-0123456789abcdef',split='train',engine_seed=27001,expert_windows=20,
              capture_sha256='1'*64,request_sha256='2'*64,scenario_hash='3'*64)
    data=dict(schema=DATASET_SCHEMA,manifest_sha256='4'*64,clips={'train':[clip],'validation':[]})
    data['sha256']=digest(data)
    frozen=dict(schema=RUN_SCHEMA,protocol=SCHEMA,label_version=LABEL_VERSION,source_artifacts={'weights':'5'*64},
                config=asdict(PlanTrainConfig()),data=data)
    frozen['identity_sha256']=digest(frozen)
    payload=dict(schema='source-plan-checkpoint-v2',protocol=SCHEMA,label_version=LABEL_VERSION,
                 frozen_identity=frozen['identity_sha256'],source_artifacts=frozen['source_artifacts'],
                 updates=32,config=frozen['config'])
    return payload,frozen


@pytest.mark.parametrize('fault',['zero','budget','schema','data_hash','test_seed','qa','request','source'])
def test_candidate_provenance_rejects_wrong_generation_data_and_budget(fault):
    p,f=provenance();assert validate_candidate_provenance(p,f)==f['identity_sha256']
    if fault=='zero':p['updates']=0
    elif fault=='budget':p['updates']=129
    elif fault=='schema':p['schema']='valorant-sequence-checkpoint-v1'
    elif fault=='data_hash':f['data']['sha256']='a'*64
    elif fault=='test_seed':f['data']['clips']['train'][0]['engine_seed']=300001
    elif fault=='qa':f['data']['clips']['train'][0]['clip_id']='source-0123456789abcdef'
    elif fault=='request':f['data']['clips']['train'][0]['request_sha256']=None
    elif fault=='source':p['source_artifacts']={'weights':'6'*64}
    if fault in ('test_seed','qa','request'):
        f['data']['sha256']=digest({k:v for k,v in f['data'].items() if k!='sha256'})
    if fault in ('data_hash','test_seed','qa','request'):
        f['identity_sha256']=digest({k:v for k,v in f.items() if k!='identity_sha256'})
        p['frozen_identity']=f['identity_sha256']
    with pytest.raises(ValueError):validate_candidate_provenance(p,f)


class FakeActor:
    def __init__(self):self.observations=[]
    def reset(self,slot,frame,seed):
        assert 'info' not in frame and set(frame['view'])=={'horizontal_fov'}
        self.observations=[]
    def act(self,slots,frames):
        f=frames[0];self.observations.append(f['observation'])
        assert 'info' not in f and 'targets' not in f['view']
        start,end=boundary(f['observation']+1),boundary(f['observation']+2)
        return [dict(schema=SCHEMA,episode=f['episode'],epoch=f['epoch'],observation=f['observation'],
                     decision=f['observation'],start=start,end=end,valid=[i<end-start for i in range(4)],
                     keys=[[True,False,False,False,False,False,True] if i<end-start else [False]*7 for i in range(4)],
                     yaw=.1,pitch=0.)]


class FakeEnv:
    def __init__(self,terminal_tick=None, omit_event=False, mismatched=False):
        self.terminal_tick=terminal_tick;self.omit_event=omit_event;self.mismatched=mismatched;self.calls=[]
    def reset(self,seed):self.tick=0;self.pending=[];self.calls=[];return self.frame([])
    def frame(self,events):
        ended=self.terminal_tick is not None and self.tick>=self.terminal_tick
        return dict(protocol=SCHEMA,episode='e',epoch=1,observation=next(i for i in range(30) if boundary(i)>=self.tick),
                    tick=self.tick,sample_wall=100+self.tick/60,terminated=ended,truncated=False,
                    info=dict(position=[self.tick*.02,0,0],shots=int(self.tick>=5),hits=int(self.tick>=5),
                              kills=int(self.tick>=5),enemies_spawned=1,is_success=ended,pitch=0.),
                    view=dict(horizontal_fov=103.,targets=[]),events=events)
    def call(self,command,**kw):
        self.calls.append((command,kw));receipt=None
        if command=='source_plan_step':
            c=kw['action'];assert c['start']>self.tick;self.pending.append(c);end=c['start']
            receipt=dict(disposition='accepted',started_wall=100,submit_wall=100+self.tick/60)
        elif command=='source_advance':end=self.tick+kw['ticks']
        else:raise AssertionError(command)
        if self.terminal_tick is not None:end=min(end,self.terminal_tick)
        events=[]
        for tick in range(self.tick,end):
            plan=next((p for p in self.pending if p['start']<=tick<p['end']),None)
            n=plan['end']-plan['start'] if plan else 1
            events.append(dict(epoch=1,decision=plan['decision'] if plan else -1,tick=tick,
                               keys=plan['keys'][tick-plan['start']] if plan else [False]*7,
                               requested_yaw=plan['yaw']/n if plan else 0.,requested_pitch=0.,wall=100+(tick+1)/60))
        self.tick=end
        if self.mismatched:
            for e in events:
                if e['decision']>=0:e['requested_yaw']=99.
        if self.omit_event and events:events.pop()
        return dict(receipt=receipt,frame=self.frame(events))


def case():return dict(scene='lotus_shooting',case_key='test-fixture',engine_seed=227081)


def test_actual_future_execution_flushes_last_plan_once_and_scores_counters(tmp_path):
    env=FakeEnv();actor=FakeActor()
    result=run_episode(env,actor,case(),tmp_path/'run',max_ticks=15,deadline=time.monotonic()+10)
    assert actor.observations==[0,1,2]
    assert env.calls[-1][0]=='source_advance' and env.calls[-1][1]['ticks']==4
    assert result['total_ticks']==15 and result['execution']['full_execution']==3
    assert result['shots']==result['hits']==result['kills']==1
    assert result['no_visible_head_target_shots']==1
    assert result['post_last_kill_move_seconds'] is not None
    assert result['completed_diagnostic'] and not result['strict_success']
    with pytest.raises(FileExistsError):run_episode(env,actor,case(),tmp_path/'run',max_ticks=15,deadline=time.monotonic()+10)


def test_terminal_does_not_flush_beyond_success_or_hide_pending_plan(tmp_path):
    env=FakeEnv(terminal_tick=7);actor=FakeActor()
    r=run_episode(env,actor,case(),tmp_path/'terminal',max_ticks=15,deadline=time.monotonic()+10)
    assert r['strict_success'] and r['total_ticks']==7
    assert r['pending_cancelled_at_terminal']==1 and r['execution']['accepted_unexecuted']==1
    assert r['valid_for_comparison'] and len(r['execution_validity']['terminal_cancellations'])==1
    assert all(c[0]!='source_advance' for c in env.calls)


def test_missing_physics_events_fail_instead_of_claiming_accepted_execution(tmp_path):
    with pytest.raises(ValueError,match='coverage'):
        run_episode(FakeEnv(omit_event=True),FakeActor(),case(),tmp_path/'bad',max_ticks=15,deadline=time.monotonic()+10)


def test_aggregation_marks_partial_pairs_and_old_ability_regression(tmp_path):
    row=run_episode(FakeEnv(terminal_tick=7),FakeActor(),case(),tmp_path/'one',max_ticks=15,deadline=time.monotonic()+10)
    row['model']='baseline';partial=aggregate([row],1)
    assert not partial['complete'] and partial['paired_cases']==0
    other=copy.deepcopy(row);other.update(model='candidate',strict_success=False)
    both=aggregate([row,other],1)
    assert both['complete'] and both['regressions']==1 and not both['automatic_promotion']


def test_old_or_different_runtime_gate_cannot_authorize_current_comparison():
    identity=dict(schema='source-plan-engineering-identity-v2',runtime_sha256='1'*64,
                  policy_execution_source={'decoder':'2'*64})
    artifacts={'source':'3'*64}
    gate=dict(schema='source-plan-engineering-v2',status='passed_engineering',source_model=artifacts)
    with pytest.raises(ValueError,match='runtime/decoder'):require_engineering_gate(gate,artifacts,identity)
    gate['verification_identity']=copy.deepcopy(identity);require_engineering_gate(gate,artifacts,identity)
    for field in ('runtime_sha256','policy_execution_source'):
        wrong=copy.deepcopy(identity);wrong[field]='changed'
        with pytest.raises(ValueError,match='runtime/decoder'):require_engineering_gate(gate,artifacts,wrong)
    gate['status']='engineering_gate_failed'
    with pytest.raises(ValueError,match='Passed source-plan'):require_engineering_gate(gate,artifacts,identity)


def test_only_unreached_terminal_suffix_may_be_missing():
    r=dict(epoch=1,decision=0,expected_ticks=[3,4,5,6],observed_ticks=[3,4],accepted=True,
           full_execution=False,mismatch_slots=0,expired_ticks=[],rejected_but_executed=False)
    assert comparison_execution_validity({'commands':[r]},final_tick=5,terminal=True)['valid']
    assert not comparison_execution_validity({'commands':[r]},final_tick=5,terminal=False)['valid']
    wrong=copy.deepcopy(r);wrong['observed_ticks']=[4]
    assert not comparison_execution_validity({'commands':[wrong]},final_tick=5,terminal=True)['valid']
    for key,value in [('mismatch_slots',1),('expired_ticks',[3]),('rejected_but_executed',True),('accepted',False)]:
        wrong=copy.deepcopy(r);wrong[key]=value
        assert not comparison_execution_validity({'commands':[wrong]},final_tick=5,terminal=True)['valid']


def test_execution_mismatch_cannot_be_counted_as_valid_strict_success(tmp_path):
    r=run_episode(FakeEnv(terminal_tick=7,mismatched=True),FakeActor(),case(),tmp_path/'mismatch',
                  max_ticks=15,deadline=time.monotonic()+10)
    assert r['raw_engine_success'] and not r['strict_success'] and not r['valid_for_comparison']
    assert r['execution_validity']['faults']
    r['model']='baseline';other=copy.deepcopy(r);other['model']='candidate'
    result=aggregate([r,other],1)
    assert not result['complete'] and result['models']['candidate']['invalid_episodes']==1
    assert result['models']['candidate']['success_rate'] is None and result['pairs'][0]['regression'] is None
