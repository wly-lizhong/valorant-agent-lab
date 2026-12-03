"""Full source network plus zero-initialized motor heads, versioned separately."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .full_source import load_source,raw_frame
from .source_runtime import OrderedMemory,boundary
from .plan_observation import LEGACY_PROJECTION,project_observation,validate_projection,checkpoint_projection
from .source_plan import SCHEMA,LABEL_VERSION,PlanDecoder,KEY_COLUMNS

CHECKPOINT_SCHEMA='source-plan-checkpoint-v2'


class PlanPolicy(nn.Module):
    def __init__(self,source,*,observation_projection=LEGACY_PROJECTION):
        super().__init__();self.source=source
        self.observation_projection=validate_projection(observation_projection)
        self.residual=nn.Linear(256,38);self.timing=nn.Linear(256,28)
        for head in (self.residual,self.timing):nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        for p in self.source.vision.parameters():p.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode);self.source.vision.eval();return self

    def forward(self,rgb,state=None):
        original,state,_=self.source(rgb,state)
        return self._heads(original,state)

    def forward_features(self,features,state=None):
        original,state=self.source.forward_features(features,state)
        return self._heads(original,state)

    def _heads(self,original,state):
        pooled=state[0].mean((-2,-1))
        return dict(original=original,residual=self.residual(pooled).tanh(),
                    key_offsets=self.timing(pooled).reshape(-1,4,7)),state


def plan_loss(pred,target):
    """Action labels only; loss never reads game positions, HP or enemy state."""
    p=pred['original'].clamp(1e-7,1-1e-7);device=p.device
    classes=torch.as_tensor(target['classes'],device=device,dtype=torch.long).reshape(-1,2)
    residual=torch.as_tensor(target['residuals'],device=device,dtype=p.dtype).reshape(-1,2)
    angles=torch.as_tensor(target['angle_mask'],device=device,dtype=p.dtype).reshape(-1,2)
    keys=torch.as_tensor(target['keys'],device=device,dtype=p.dtype).reshape(-1,4,7)
    mask=torch.as_tensor(target['key_mask'],device=device,dtype=p.dtype).reshape(-1,4,7)
    losses=[]
    for axis,(lo,hi) in enumerate(((13,36),(36,51))):
        c=classes[:,axis:axis+1]
        categorical=-p[:,lo:hi].gather(1,c).log().squeeze(1)
        correction=pred['residual'][:, :23] if axis==0 else pred['residual'][:, 23:38]
        mse=(correction.gather(1,c).squeeze(1)-residual[:,axis]).square()
        losses.append(((categorical+mse)*angles[:,axis]).sum()/angles[:,axis].sum().clamp_min(1))
    logits=torch.logit(p[:,list(KEY_COLUMNS)])[:,None,:]+pred['key_offsets']
    keyloss=nn.functional.binary_cross_entropy_with_logits(logits,keys,reduction='none')
    losses.append((keyloss*mask).sum()/mask.sum().clamp_min(1))
    return sum(losses)


def load_plan(reference,checkpoint=None,device='cuda',*,observation_projection=None):
    source,receipt=load_source(reference,device=device)
    version=validate_projection(observation_projection if observation_projection is not None else LEGACY_PROJECTION)
    if checkpoint is not None:
        payload=torch.load(checkpoint,map_location=device,weights_only=True)
        if payload.get('schema')!=CHECKPOINT_SCHEMA or payload.get('protocol')!=SCHEMA or payload.get('label_version')!=LABEL_VERSION:
            raise ValueError('Wrong checkpoint generation')
        if payload['source_artifacts']!=receipt['artifacts']:raise ValueError('Source model identity mismatch')
        stored=checkpoint_projection(payload)
        if observation_projection is not None and stored!=version:
            raise ValueError('Cannot override checkpoint observation projection')
        version=stored
    model=PlanPolicy(source,observation_projection=version).to(device)
    if checkpoint is not None:
        model.load_state_dict(payload['model'],strict=True)
    return model.eval(),receipt


def prepare_inference(model, frame, *, device='cuda', passes=4):
    """Prime stateless/stateful kernels outside gameplay; retain no actor history."""
    import time
    if model.training or type(passes) is not int or not 2 <= passes <= 8:
        raise ValueError('Preparation requires eval mode and 2-8 bounded passes')
    began = time.perf_counter()
    cuda = torch.device(device).type == 'cuda'
    devices = [torch.device(device).index or torch.cuda.current_device()] if cuda else []
    rgb, _ = project_observation(raw_frame(frame, protocol=SCHEMA),
                        horizontal_fov=frame['view']['horizontal_fov'],version=model.observation_projection)
    # Do not advance global RNG, a live PlanBatch decoder, or its recurrent state.
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        x = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).unsqueeze(0).to(device)
        scratch = None
        for _ in range(passes):
            prediction, scratch = model(x, scratch)
            for value in prediction.values():
                value.cpu().numpy()
        if cuda:
            torch.cuda.synchronize(device)
    return dict(passes=passes, stateful_passes=passes-1, actions_emitted=0,
                actor_history_retained=False, seconds=time.perf_counter()-began)


class PlanBatch:
    """Independent h/c, RNG and generation for every environment. No expert input."""
    def __init__(self,model,device='cuda'):
        self.model=model;self.device=device;self.memory={};self.decoders={};self.epochs={}

    def reset(self,slot,frame,seed):
        if frame['protocol']!=SCHEMA:raise ValueError('Plan environment required')
        previous=self.memory.get(slot)
        if previous is not None:previous.reset()
        self.memory[slot]=OrderedMemory();self.decoders[slot]=PlanDecoder(seed)
        # New objects must not recycle an old asynchronous inference ticket.
        if previous is not None:self.memory[slot].epoch=previous.epoch
        self.epochs[slot]=(frame['episode'],frame['epoch'])

    def handoff(self,slot,frame):
        """After engine cancellation, retain only already committed visual memory.

        Missing observations are reported, never padded. Use warm_context when
        complete local history is available. Pending inference is invalidated.
        """
        old_episode,old_epoch=self.epochs[slot];memory=self.memory[slot]
        if (frame['protocol']!=SCHEMA or frame['episode']!=old_episode
                or frame['epoch']<=old_epoch or frame['observation']<=memory.last
                or frame['tick']!=boundary(frame['observation'])):
            raise ValueError('Handoff requires a later real observation in a new generation')
        state,last=memory.state,memory.last
        memory.reset();memory.state=state;memory.last=last
        self.epochs[slot]=(frame['episode'],frame['epoch'])
        return {'preserved_through_observation':last,'missing_observations':frame['observation']-last-1,
                'synthetic_frames':0,'pending_invalidated':True}

    @torch.inference_mode()
    def warm_context(self,slot,history,next_frame,seed):
        """Reconstruct memory from real past RGB, without decoding any action."""
        if (next_frame['protocol']!=SCHEMA or next_frame['tick']!=boundary(next_frame['observation'])
                or not 0<=next_frame['observation']<=480 or len(history)!=next_frame['observation']):
            raise ValueError('Complete bounded context from episode start is required')
        previous_epoch=-1
        for index,frame in enumerate(history):
            if (frame['protocol']!=SCHEMA or frame['episode']!=next_frame['episode']
                    or frame['observation']!=index or frame['tick']!=boundary(index)
                    or not previous_epoch<=frame['epoch']<=next_frame['epoch']):
                raise ValueError('Context is out of order, future, or from another episode')
            previous_epoch=frame['epoch']
        self.reset(slot,next_frame,seed)
        for frame in history:
            ticket,state=self.memory[slot].begin(frame['observation'])
            rgb,_=project_observation(raw_frame(frame,protocol=SCHEMA),horizontal_fov=frame['view']['horizontal_fov'],
                                      version=self.model.observation_projection)
            inputs=torch.from_numpy(np.array(rgb,copy=True)).permute(2,0,1).unsqueeze(0).to(self.device)
            _,state=self.model(inputs,state)
            if not self.memory[slot].commit(ticket,tuple(s.clone() for s in state)):
                raise ValueError('Context reconstruction was cancelled')
        return {'frames':len(history),'last_observation':self.memory[slot].last,'actions_emitted':0}

    @torch.inference_mode()
    def act(self,slots,frames):
        if len(set(slots))!=len(slots) or len(slots)!=len(frames):raise ValueError('Unique matching slots required')
        pixels=[];tickets=[];states=[]
        for slot,frame in zip(slots,frames):
            if (frame['episode'],frame['epoch'])!=self.epochs[slot]:raise ValueError('Reset memory after generation change')
            ticket,state=self.memory[slot].begin(frame['observation']);tickets.append(ticket);states.append(state)
            rgb,_=project_observation(raw_frame(frame,protocol=SCHEMA),horizontal_fov=frame['view']['horizontal_fov'],
                                      version=self.model.observation_projection)
            pixels.append(rgb)
        x=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to(self.device)
        combined=None if all(s is None for s in states) else tuple(torch.cat([
            s[k] if s is not None else torch.zeros(1,256,8,16,device=self.device) for s in states]) for k in range(2))
        pred,state=self.model(x,combined);arrays={k:v.cpu().numpy() for k,v in pred.items()};commands=[]
        for i,(slot,frame) in enumerate(zip(slots,frames)):
            if not self.memory[slot].commit(tickets[i],tuple(s[i:i+1].clone() for s in state)):raise ValueError('Stale recurrent completion')
            commands.append(self.decoders[slot].decode(arrays['original'][i],arrays['residual'][i],arrays['key_offsets'][i],frame))
        return commands
