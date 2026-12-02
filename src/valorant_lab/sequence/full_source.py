"""Runnable full-source inference without changing the existing BC evaluator."""
from __future__ import annotations
import base64
import json
from pathlib import Path
import numpy as np
import torch
from ..env import ValorantEnv
from .source_runtime import SourceDecoder, OrderedMemory, projection, boundary
from .initialization import verify_export
from .keras_compat import SourcePolicy


def load_source(reference, device='cuda'):
    reference=Path(reference);receipt,spec=verify_export(reference)
    with np.load(reference/'csgo-weights.npz',allow_pickle=False) as arrays:
        model=SourcePolicy(spec,arrays).to(device).eval()
        # Exact all-head initialization, not just an output-size check.
        for index,head in enumerate(model.heads):
            if not np.array_equal(head.weight.detach().cpu().numpy(),arrays[f'head::{index}::0'].T):
                raise ValueError('Source head weight changed')
            if not np.array_equal(head.bias.detach().cpu().numpy(),arrays[f'head::{index}::1']):
                raise ValueError('Source head bias changed')
    return model,receipt


def raw_frame(frame,*,protocol='csgo-full-v1'):
    if frame['protocol']!=protocol:raise ValueError('Wrong source protocol')
    shape=(frame['height'],frame['width'],3)
    if frame.get('rgb_transport') == 'raw-bytes-v1':
        data=frame.get('_rgb_bytes')
        if not isinstance(data, bytes):raise ValueError('Missing raw RGB bytes')
    else:data=base64.b64decode(frame['rgb'],validate=True)
    if len(data)!=np.prod(shape):raise ValueError('Wrong raw frame length')
    return np.frombuffer(data,np.uint8).reshape(shape)


class FullSourceEnv:
    """Launch reuse only: never send an eight-head action to a source session."""
    def __init__(self,scenario,*,root,realtime=False,binary_rgb=True,verify_rgb=False):
        self.env=ValorantEnv(scenario,root=root,realtime=realtime)
        self.env.client.measure_timing = True
        self.env.client.allow_binary_rgb = binary_rgb
        self.binary_rgb=binary_rgb;self.verify_rgb=verify_rgb
        self.seed=None;self.initial_frame=None
        self.last_transport = None
    def call(self,command,**kwargs):
        reply = self.env.client.call(command,**kwargs)
        self.last_transport = reply.get('source_transport')
        return reply
    def reset(self,seed):
        format='raw-bytes-v1' if self.binary_rgb else 'base64-json-v1'
        # Reconnect replaces RpcClient. Re-establish the negotiated transport
        # before requesting its first binary response on the new connection.
        self.env.client.allow_binary_rgb=self.binary_rgb
        self.env.client.measure_timing=True
        frame=self.call('source_reset',seed=seed,rgb_transport=format,verify_rgb=self.verify_rgb)['frame']
        if self.binary_rgb and frame.get('rgb_transport')!=format:raise ValueError('Engine lacks source raw RGB transport')
        self.seed=seed;self.initial_frame=frame
        return frame
    def start(self):
        """Prime protocol/JIT with no ticks, then reset before starting the clock.

        Caller must initialize its recurrent state from the returned fresh epoch.
        Priming commands never become a gameplay prefix or expert label.
        """
        f=self.initial_frame
        if f is None or f['tick']!=0:raise ValueError('Reset before realtime startup')
        command=dict(schema='csgo-full-v1',episode=f['episode'],epoch=f['epoch'],
            decision=0,observation=0,start=0,end=boundary(1),keys=[False]*7,yaw=0.,pitch=0.)
        receipt=self.call('source_submit',action=command)['receipt']
        if receipt['disposition']!='accepted' or receipt['tick']!=0:raise ValueError('Startup priming advanced the world')
        fresh=self.reset(self.seed)
        if fresh['episode']==f['episode'] or fresh['tick']!=0:raise ValueError('Startup epoch not isolated')
        return self.call('source_start')['frame']
    def step(self,command):return self.call('source_step',action=command)
    def close(self):self.env.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()


class FullSourceBatch:
    def __init__(self,model,*,device='cuda'):
        self.model=model;self.device=device;self.memories={};self.decoders={};self.epochs={}
    def reset(self,slot,frame,mode,seed):
        self.memories[slot]=OrderedMemory();self.decoders[slot]=SourceDecoder(mode,seed);self.epochs[slot]=(frame['episode'],frame['epoch'])

    @torch.inference_mode()
    def act(self,slots,frames):
        if len(set(slots))!=len(slots) or len(slots)!=len(frames):raise ValueError('Unique slots required')
        pixels=[];tickets=[];states=[];metadata=[]
        for slot,frame in zip(slots,frames):
            if (frame['episode'],frame['epoch'])!=self.epochs[slot]:raise ValueError('Reset actor after environment epoch changes')
            ticket,state=self.memories[slot].begin(frame['observation']);tickets.append(ticket);states.append(state)
            rgb,meta=projection(raw_frame(frame),horizontal_fov=frame['view']['horizontal_fov']);pixels.append(rgb);metadata.append(meta)
        inputs=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to(self.device)
        combined=None if all(s is None for s in states) else tuple(torch.cat([
            s[k] if s is not None else torch.zeros(1,256,8,16,device=self.device) for s in states]) for k in range(2))
        output,new_state,_=self.model(inputs,combined);values=output.cpu().numpy();commands=[];actions=[]
        for index,(slot,frame) in enumerate(zip(slots,frames)):
            if not self.memories[slot].commit(tickets[index],tuple(s[index:index+1].clone() for s in new_state)):
                raise ValueError('Stale memory completion; command discarded')
            action=self.decoders[slot].decode(values[index]);actions.append(action)
            if action.resets:self.memories[slot].state=None
            commands.append(action.command(episode=frame['episode'],epoch=frame['epoch'],decision=frame['decision'],observation=frame['observation']))
        return commands,actions,metadata
