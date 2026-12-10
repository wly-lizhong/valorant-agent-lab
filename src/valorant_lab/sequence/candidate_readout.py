"""Small image-only validity readout for a proposed visible mannequin.

Uses the existing frozen spatial encoder and image crops. Offline weak labels
are NOT policy inputs, action labels, or proof of improved gameplay.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .visual_combat_probe import detect_red_mannequin, visible_proposals

READOUT_INPUTS = 112 * 3 * 3 + 3 * 8 * 8 + 4


def candidate_vectors(spatial, rgb, boxes):
    """RGB-derived boxes only; normalized geometry preserves pixel ownership."""
    if spatial.ndim!=4 or spatial.shape[1:]!=(112,10,18):raise ValueError('Frozen spatial encoder contract')
    if rgb.ndim!=4 or rgb.shape[1]!=3 or boxes.shape!=(len(rgb),4) or len(spatial)!=len(rgb):
        raise ValueError('Matched Bx3xHxW RGB and Bx4 image boxes required')
    if spatial.device!=rgb.device or spatial.device!=boxes.device:raise ValueError('One input device')
    h,w=rgb.shape[-2:];box=boxes.float()
    if not torch.isfinite(box).all() or torch.any(box[:,2:]<box[:,:2]):raise ValueError('Finite image boxes required')
    center=(box[:,:2]+box[:,2:])/2
    size=(box[:,2:]-box[:,:2]+1).clamp_min(4)*1.5
    def grid(n):
        t=torch.linspace(-.5,.5,n,device=box.device)
        yy,xx=torch.meshgrid(t,t,indexing='ij')
        offsets=torch.stack((xx,yy),-1)[None]
        points=center[:,None,None]+offsets*size[:,None,None]
        return (points+.5)/box.new_tensor([w,h])*2-1
    visual=F.grid_sample(spatial,grid(3),mode='bilinear',padding_mode='zeros',align_corners=False).flatten(1)
    pixels=F.grid_sample(rgb.float()/255.,grid(8),mode='bilinear',padding_mode='zeros',align_corners=False).flatten(1)
    geometry=box/box.new_tensor([w,h,w,h])
    return torch.cat((visual,pixels,geometry),1)


class CandidateReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(READOUT_INPUTS))
        self.register_buffer('scale',torch.ones(READOUT_INPUTS))
        self.net=nn.Sequential(nn.Linear(READOUT_INPUTS,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self,vectors):
        if vectors.ndim!=2 or vectors.shape[1]!=READOUT_INPUTS:raise ValueError('Image feature vector shape')
        return self.net((vectors-self.mean)/self.scale).squeeze(-1)


class LearnedCandidateDetector:
    """RGB-only batched proposal acceptance. No world state or action advice."""
    def __init__(self, frozen_policy, readout, device='cuda', *, proposal_mode='legacy', component_backend='python'):
        if frozen_policy.visual_trainable:raise ValueError('Frozen existing vision required')
        self.policy=frozen_policy.eval();self.readout=readout.to(device).eval();self.device=device
        if proposal_mode not in ('legacy','all_components','multiscale_components_v1'):raise ValueError('Explicit proposal protocol')
        self.proposal_mode=proposal_mode
        if component_backend not in ('python','scipy') or (proposal_mode=='legacy' and component_backend!='python'):
            raise ValueError('Component execution backend requires all-components protocol')
        self.component_backend=component_backend
        self.last=[]
        self.retain_current_candidates=False
        self.current_candidates=[]

    def _score_vectors(self, vectors):
        return self.readout(vectors).sigmoid().cpu().tolist(), None

    def _decode_target(self, target, auxiliary, index):
        return target

    @torch.inference_mode()
    def predict_batch(self, frames, *, encoded_rgb=None, encoded_spatial=None):
        shared=encoded_rgb is not None or encoded_spatial is not None
        if shared:
            if len(frames)!=1 or encoded_rgb is None or encoded_spatial is None or encoded_rgb.shape!=(1,3,*frames[0].shape[:2]) or encoded_spatial.shape!=(1,112,10,18):
                raise ValueError('Matched current-frame RGB and spatial features required')
            if encoded_rgb.dtype!=torch.uint8 or encoded_rgb.device!=encoded_spatial.device or encoded_rgb.device!=next(self.readout.parameters()).device:
                raise ValueError('Shared vision must retain original RGB dtype and device')
        if self.proposal_mode=='legacy':
            proposals=[([d] if (d:=detect_red_mannequin(frame)) is not None else []) for frame in frames]
        else:
            # Keep the image region and color definition; remove the assumption
            # that an enemy must expose a tall whole torso. Bound every call.
            proposals=[visible_proposals(f,mode=self.proposal_mode,backend=self.component_backend) for f in frames]
        selected=[i for i,x in enumerate(proposals) if x]
        result=[None]*len(frames);self.last=[dict(proposal=False,probability=None) for _ in frames]
        self.current_candidates=[[] for _ in frames]
        if not selected:return result
        if shared:
            rgb=encoded_rgb[selected];spatial=encoded_spatial[selected]
        else:
            rgb=torch.from_numpy(np.stack([frames[i] for i in selected])).permute(0,3,1,2).to(self.device)
            spatial=self.policy.encode(rgb)
        owners=[j for j,i in enumerate(selected) for _ in proposals[i]]
        boxes=torch.tensor([d.box for i in selected for d in proposals[i]],device=self.device)
        indices=torch.tensor(owners,device=self.device)
        values, auxiliary=self._score_vectors(candidate_vectors(spatial[indices],rgb[indices],boxes))
        offset=0
        for i in selected:
            scores=values[offset:offset+len(proposals[i])];offset+=len(scores)
            best=int(np.argmax(scores));p=scores[best]
            self.last[i]=dict(proposal=True,probability=p,accepted=p>=.5,proposal_count=len(scores),
                              selected_box=list(proposals[i][best].box),proposal_mode=self.proposal_mode)
            if self.retain_current_candidates:
                h,w=frames[i].shape[:2]
                for j,target in enumerate(proposals[i]):
                    current=self._decode_target(target,auxiliary,offset-len(scores)+j)
                    if 0<=current.aim[0]<w and 0<=current.aim[1]<h:
                        self.current_candidates[i].append(current)
            if p>=.5:
                candidate=self._decode_target(proposals[i][best],auxiliary,offset-len(scores)+best)
                h,w=frames[i].shape[:2]
                if 0<=candidate.aim[0]<w and 0<=candidate.aim[1]<h:
                    result[i]=candidate
                else:
                    self.last[i].update(accepted=False,rejection="predicted_aim_outside_rgb")
        return result


def load_candidate_detector(path, expected_sha256, policy, device='cuda', *, proposal_mode='legacy', component_backend='python'):
    from pathlib import Path
    from ..dataset import sha256
    from .cache import encoder_identity
    path=Path(path)
    if sha256(path)!=expected_sha256:raise ValueError('Candidate checkpoint changed')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('schema')!='visible-candidate-readout-v1' or state['encoder']!=encoder_identity(policy):
        raise ValueError('Wrong readout or frozen encoder identity')
    declared=state.get('config',{}).get('proposal_mode')
    if declared is not None and declared!=proposal_mode:
        raise ValueError('Checkpoint declares a different proposal contract')
    head=CandidateReadout();head.load_state_dict(state['readout'],strict=True)
    return LearnedCandidateDetector(policy,head,device,proposal_mode=proposal_mode,component_backend=component_backend)
