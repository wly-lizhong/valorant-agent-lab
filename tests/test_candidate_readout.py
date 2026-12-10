import numpy as np
import pytest
torch=pytest.importorskip('torch')
from valorant_lab.sequence.candidate_readout import candidate_vectors,CandidateReadout,LearnedCandidateDetector,READOUT_INPUTS


def test_vector_has_only_frozen_appearance_pixels_and_box_geometry():
    spatial=torch.ones(2,112,10,18);rgb=torch.full((2,3,144,256),128,dtype=torch.uint8)
    boxes=torch.tensor([[110,60,120,80],[140,70,150,90]])
    v=candidate_vectors(spatial,rgb,boxes)
    assert v.shape==(2,READOUT_INPUTS)
    assert torch.allclose(v[:,:1008],torch.ones(2,1008),atol=1e-6)
    assert torch.allclose(v[:,1008:-4],torch.full((2,192),128/255.),atol=1e-6)
    assert not torch.equal(v[0,-4:],v[1,-4:])


def test_invalid_projection_shape_is_rejected():
    with pytest.raises(ValueError):candidate_vectors(torch.zeros(1,112,8,16),torch.zeros(1,3,144,256),torch.zeros(1,4))


def test_background_does_not_invoke_vision_or_use_labels():
    class NoCall:
        visual_trainable=False
        def eval(self):return self
        def encode(self,rgb):raise AssertionError('No proposal: must not encode')
    detector=LearnedCandidateDetector(NoCall(),CandidateReadout(),'cpu')
    assert detector.predict_batch([np.zeros((144,256,3),np.uint8)])==[None]
    with pytest.raises(TypeError):detector.predict_batch([],enemy_states=[])


def test_normalization_is_frozen_state_and_gradient_stays_in_readout():
    net=CandidateReadout();v=torch.randn(4,READOUT_INPUTS)
    before={k:x.clone() for k,x in net.named_buffers()}
    net(v).square().mean().backward()
    assert all(p.grad is not None for p in net.parameters())
    assert all(torch.equal(before[k],x) and not x.requires_grad for k,x in net.named_buffers())


def test_partial_target_is_classified_before_whole_body_geometry_can_discard_it():
    class Encoder:
        visual_trainable=False
        calls=0
        def eval(self):return self
        def encode(self,rgb):
            self.calls+=1
            return torch.ones(len(rgb),112,10,18)
    class Accept(torch.nn.Module):
        def forward(self,v):return torch.full((len(v),),10.)
    frame=np.zeros((144,256,3),np.uint8);frame[64:91,155:177]=[220,20,20]
    policy=Encoder()
    assert LearnedCandidateDetector(policy,Accept(),'cpu').predict_batch([frame])==[None]
    detector=LearnedCandidateDetector(policy,Accept(),'cpu',proposal_mode='all_components')
    assert detector.predict_batch([frame])[0].box==(155,64,176,90)
    assert policy.calls==1


def test_semantic_rejection_of_all_components_does_not_fall_back_to_nearest():
    class Encoder:
        visual_trainable=False
        def eval(self):return self
        def encode(self,rgb):return torch.zeros(len(rgb),112,10,18)
    class Reject(torch.nn.Module):
        def forward(self,v):return torch.full((len(v),),-10.)
    frame=np.zeros((144,256,3),np.uint8);frame[60:80,100:104]=[220,20,20]
    detector=LearnedCandidateDetector(Encoder(),Reject(),'cpu',proposal_mode='all_components')
    assert detector.predict_batch([frame])==[None]
    assert detector.last[0]['accepted'] is False


def test_checkpoint_paths_from_json_are_accepted_as_strings(tmp_path):
    from valorant_lab.sequence.candidate_readout import load_candidate_detector
    with pytest.raises(FileNotFoundError):
        load_candidate_detector(str(tmp_path/'absent.pt'),'0'*64,None,'cpu')
