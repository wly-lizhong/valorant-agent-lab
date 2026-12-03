"""Independent temporal streams with an explicit finite optimizer schedule."""
import copy,json
import numpy as np
import pytest
torch=pytest.importorskip('torch')
from test_plan_learning_torch import FakeSource,label
from test_plan_parent import parent
from valorant_lab.sequence.plan_model import PlanPolicy
from valorant_lab.sequence.plan_training import PlanTrainConfig,sequence_chunk,train

def item(values,labels,reset=True):
 return dict(frames=np.stack([np.full((8,8,3),x,np.uint8) for x in values]),labels=labels,
             roles=['human' if x is not None else 'replay_context' for x in labels],reset=reset)

def test_stream_config_defaults_and_valid_bounds():
 assert PlanTrainConfig().parallel_trajectories==1
 PlanTrainConfig(parallel_trajectories=2).validate()

@pytest.mark.parametrize('value',[0,5,True,1.5])
def test_invalid_stream_count_rejected(value):
 with pytest.raises(ValueError):PlanTrainConfig(parallel_trajectories=value).validate()

def test_schedule_keeps_each_history_ordered_complete_and_old_default_exact():
 from valorant_lab.sequence.plan_training import trajectory_rounds
 order=[2,0,1];lengths=[5,3,4]
 assert list(trajectory_rounds(order,lengths,2,1))==[[(2,0)],[(2,2)],[(0,0)],[(0,2)],[(0,4)],[(1,0)],[(1,2)]]
 actual=list(trajectory_rounds(order,lengths,2,2))
 assert actual==[[(2,0),(0,0)],[(2,2),(0,2)],[(0,4)],[(1,0)],[(1,2)]]
 assert len({v for row in actual for v in row})==7
 for ci in order:assert [st for row in actual for idx,st in row if idx==ci]==list(range(0,lengths[ci],2))

def test_round_matches_independent_states_and_window_weighted_gradients():
 from valorant_lab.sequence.plan_training import sequence_round
 torch.manual_seed(91);model=PlanPolicy(FakeSource());reference=copy.deepcopy(model)
 a=item([3,5],[label(),label(2)]);b=item([29],[label()])
 la,sa,na=sequence_chunk(reference,a);lb,sb,nb=sequence_chunk(reference,b)
 expected=(la*na+lb*nb)/(na+nb);expected.backward()
 actual,states,count=sequence_round(model,[(4,a),(8,b)],{})
 actual.backward()
 assert count==3 and torch.equal(actual,expected)
 assert all(torch.equal(v,w) for v,w in zip(states[4],sa))
 assert all(torch.equal(v,w) for v,w in zip(states[8],sb))
 for x,y in zip(model.parameters(),reference.parameters()):
  assert x.grad is None if y.grad is None else torch.equal(x.grad,y.grad)
 old,old_state,n=sequence_chunk(reference,a)
 one,one_state,n1=sequence_round(reference,[(4,a)],{})
 assert torch.equal(old,one) and n==n1
 assert all(torch.equal(x,y) for x,y in zip(old_state,one_state[4]))

def test_context_is_never_expert_and_state_continuity_is_per_trajectory():
 from valorant_lab.sequence.plan_training import sequence_round
 model=PlanPolicy(FakeSource());context=item([9,11],[None,None]);human=item([77],[label()])
 loss,states,count=sequence_round(model,[(0,context),(1,human)],{})
 assert count==1 and loss is not None and all(s.grad_fn is None for s in states[0])
 saved=tuple(s.detach().clone() for s in states[0])
 next_item=item([13],[label()],False)
 expected,carry,n=sequence_chunk(model,next_item,saved)
 got,after,count=sequence_round(model,[(0,next_item)],{0:saved,1:tuple(s.detach() for s in states[1])})
 assert torch.equal(got,expected) and count==n
 assert all(torch.equal(a,b) for a,b in zip(after[0],carry))
 assert all(torch.equal(a,b) for a,b in zip(after[1],states[1]))
 reset=copy.deepcopy(next_item);reset['reset']=True
 _,wrong,_=sequence_chunk(model,reset)
 assert not torch.allclose(after[0][0],wrong[0])
 with pytest.raises(ValueError):sequence_round(model,[(0,human),(0,human)],{})

def test_two_stream_training_obeys_update_cap_and_records_actual_experts(tmp_path,monkeypatch):
 import valorant_lab.sequence.plan_training as pt
 ref,cp,wanted,original,_,_=parent(tmp_path,monkeypatch)
 clips=[dict(rows=[{}]*4,labels=[None,label(),label(2),label(3)],meta={'clip_id':'a'}),
        dict(rows=[{}]*2,labels=[None,label()],meta={'clip_id':'b'})]
 class Tiny:
  identity={'sha256':'synthetic'}
  def __init__(self,*a,**k):self.clips={'train':clips,'validation':[]}
  def chunk(self,split,index,start,length):
   ls=clips[index]['labels'][start:start+length]
   return item([10+index]*len(ls),ls,start==0)
 monkeypatch.setattr(pt,'PlanDataset',Tiny)
 cfg=PlanTrainConfig(chunk_length=2,parallel_trajectories=2,max_updates=1,max_epochs=3,max_seconds=30,
                     checkpoint_interval=1,validation_interval=1)
 out=tmp_path/'child';r=train('synthetic',ref,out,cfg,device='cpu',initial_checkpoint=cp,initial_checkpoint_sha256=wanted)
 assert r['updates']==1 and r['expert_windows']==2 and r['stop_reason']=='updates_limit'
 frozen=json.loads((out/'frozen.json').read_text())
 assert frozen['trajectory_schedule']['parallel_trajectories']==2
 assert frozen['trajectory_schedule']['separate_state_per_clip'] is True
 from valorant_lab.dataset import sha256
 assert sha256(cp)==wanted

