import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from valorant_lab.navigation.observation import NOOP


def test_shadow_prediction_cannot_read_the_action_label_or_diagnostic_truth(tmp_path):
    spec=importlib.util.spec_from_file_location('shadow_probe',Path(__file__).parents[1]/'scripts/navigation_expert_path_probe.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    class FakeModel:
        def encode(self,x):return x.float().mean(1,keepdim=True)
        def __call__(self,feature,minimap,goal,previous,dt,state,encoded):
            assert encoded
            n=0 if state is None else state
            return SimpleNamespace(state=n+1,actions=torch.tensor(NOOP)[None,None],
                logits=[torch.tensor([[[1.,0.,0.]]]),None,None,torch.zeros(1,1,9)])
    # CPU-only fixture; real CUDA/model/image parity is covered by cloud probes.
    original=torch.as_tensor
    def cpu_tensor(x,**kwargs):kwargs.pop('device',None);return original(x,**kwargs)
    from unittest.mock import patch
    obs=SimpleNamespace(frame_id=7,previous_action=NOOP,rgb=np.zeros((150,280,3),np.uint8),
        minimap=np.zeros((224,224,3),np.uint8),dt=.05)
    p=tmp_path/'a';q=tmp_path/'b';p.mkdir();q.mkdir()
    a=module.ShadowProbe({'frozen':FakeModel()},p);b=module.ShadowProbe({'frozen':FakeModel()},q)
    with patch.object(torch,'as_tensor',cpu_tensor):
        a.observe(obs,np.zeros(16,np.float32),NOOP,valid=True,label_valid=True)
        altered=(1,0,0,8,4,0,0,0)
        b.observe(obs,np.zeros(16,np.float32),altered,valid=True,label_valid=True)
    assert a.rows[0]['predictions']==b.rows[0]['predictions']
    assert a.rows[0]['actual_action']!=b.rows[0]['actual_action']
    a.finish();import json
    saved=json.loads((p/'shadow.json').read_text())
    assert saved['split']=='dev' and saved['train_eligible'] is False
    assert saved['expert_labels_for_learning'] is False
