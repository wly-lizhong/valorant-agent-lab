from types import SimpleNamespace
import numpy as np
import pytest
from valorant_lab.retention import protected_training_indices,categorical_retention_loss


def test_protection_uses_only_selected_original_train_histories():
    episodes=[(None,{'split':'train','steps':5,'scenario':{'id':'old'}}),
              (None,{'split':'train','steps':4,'scenario':{'id':'recovery'}}),
              (None,{'split':'train','steps':3,'scenario':{'id':'old'}})]
    assert protected_training_indices(episodes,np.array([2,3,4,7,8,10,11]),{'recovery'}).tolist()==[2,3,4,10,11]


@pytest.mark.parametrize('split',['validation','dev','test'])
def test_holdout_data_is_rejected(split):
    with pytest.raises(ValueError,match='training episodes'):
        protected_training_indices([(None,{'split':split,'steps':5})],np.arange(5),set())


def test_no_usable_pool_or_invalid_indices_fails():
    e=[(None,{'split':'train','steps':5,'scenario':{'id':'recovery'}})]
    for indices in (np.array([1,1]),np.array([-1]),np.array([6])):
        with pytest.raises(ValueError):protected_training_indices(e,indices,set())
    with pytest.raises(ValueError,match='No protected'):
        protected_training_indices(e,np.arange(5),{'recovery'})


def test_kl_scale_gradients_and_teacher_detachment():
    torch=pytest.importorskip('torch')
    logits=torch.tensor([[0.,0.],[0.,0.]],requires_grad=True)
    teacher=torch.tensor([[.8,.2],[.8,.2]],requires_grad=True)
    student=SimpleNamespace(distribution=[torch.distributions.Categorical(logits=logits)])
    loss=categorical_retention_loss(student,[teacher]);loss.backward()
    assert float(loss)==pytest.approx(.8*np.log(1.6)+.2*np.log(.4),abs=1e-7)
    assert teacher.grad is None and (logits.grad[:,0]<0).all() and (logits.grad[:,1]>0).all()
    same=SimpleNamespace(distribution=[torch.distributions.Categorical(probs=teacher.detach())])
    assert float(categorical_retention_loss(same,[teacher]))==pytest.approx(0.,abs=1e-7)
    with pytest.raises(ValueError,match='heads'):
        categorical_retention_loss(student,[])
    with pytest.raises(ValueError,match='shape'):
        categorical_retention_loss(student,[torch.ones(3,2)/2])


def test_chunk_counter_resume_and_cache_are_unchanged():
    torch=pytest.importorskip('torch')
    import copy
    from valorant_lab.retention import rehearse_with_retention
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.net=torch.nn.Linear(2,2);self.optimizer=torch.optim.Adam(self.parameters(),lr=.01)
        def set_training_mode(self,enabled):self.train(enabled)
        def get_distribution(self,x):
            heads=[torch.distributions.Categorical(logits=self.net(x))]
            return SimpleNamespace(distribution=heads)
    class Data:
        def __init__(self):self.frames=torch.arange(20,dtype=torch.float32).reshape(10,2)/20
        def batch(self,i):return self.frames[i].clone(),torch.zeros((len(i),1),dtype=torch.long)
    class Model:
        def __init__(self):
            self.policy=Policy();self.device='cpu';self._rehearsal_weights=[torch.ones(2)]
            self._rehearsal_dataset=Data();self.rehearsal_updates=0
            self.rehearsal_identity={'seed':12,'updates_per_rollout':2};self.max_grad_norm=.5
        def _rehearsal_batch(self):return self._rehearsal_dataset.batch(np.arange(5))
    torch.manual_seed(8);model=Model();protected=np.arange(10);targets=[torch.tensor([[.2,.8]]*10)]
    raw=model._rehearsal_dataset.frames.clone()
    rehearse_with_retention(model,targets,protected,batch_size=4)
    resumed=copy.deepcopy(model)
    a=rehearse_with_retention(model,targets,protected,batch_size=4)
    b=rehearse_with_retention(resumed,targets,protected,batch_size=4)
    assert a==b and model.rehearsal_updates==resumed.rehearsal_updates==4
    assert all(torch.equal(v,resumed.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
    assert torch.equal(raw,model._rehearsal_dataset.frames)
    with pytest.raises(ValueError):rehearse_with_retention(model,targets,[],coefficient=0.)
