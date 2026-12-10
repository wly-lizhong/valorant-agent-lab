"""Zero-update inference with per-environment memory and one batched transfer."""
from __future__ import annotations
import numpy as np
import torch


class BatchedSequenceActor:
    def __init__(self, model, device="cuda", *, look_sampling_seed=None, look_active_first=False, share_visual=False,
                 forward_sampling_seed=None, forward_sampling_period=1, forward_confidence=None, packed_outputs=False):
        if type(packed_outputs) is not bool:
            raise ValueError('Output packing is an explicit execution-only option')
        self.packed_outputs = packed_outputs
        if look_sampling_seed is not None and (type(look_sampling_seed) is not int or not 0 <= look_sampling_seed < 2**32):
            raise ValueError("Look sampling seed must be a frozen uint32 or None")
        if type(look_active_first) is not bool or (look_active_first and look_sampling_seed is not None):
            raise ValueError("Choose one explicit look decoding mode")
        if forward_sampling_seed is not None and (type(forward_sampling_seed) is not int
                or not 0 <= forward_sampling_seed < 2**32 or look_sampling_seed is not None or look_active_first):
            raise ValueError('Forward sampling requires an isolated uint32 seed and no look experiment')
        if type(forward_sampling_period) is not int or forward_sampling_period not in (1,3) or (forward_sampling_period!=1 and forward_sampling_seed is None):
            raise ValueError('Choose unchanged or registered three-observation forward quantile')
        if forward_confidence is not None and (type(forward_confidence) is not float
                or forward_confidence != .9 or forward_sampling_seed is None or forward_sampling_period != 1):
            raise ValueError('Isolated 0.9 confidence decoding requires per-observation forward sampling')
        self.forward_confidence = forward_confidence
        self.model = model.to(device).eval()
        self.device = device
        self.states = {}
        self.previous = {}
        self.pending = set()
        self.look_sampling_seed = look_sampling_seed
        self.look_rng = {}
        self.forward_sampling_seed = forward_sampling_seed
        self.forward_rng = {}
        self.forward_sampling_period=forward_sampling_period
        self.forward_draw={};self.forward_draw_step={}
        self.look_active_first = look_active_first
        if type(share_visual) is not bool or (share_visual and (look_active_first or look_sampling_seed is not None)):
            raise ValueError('Shared current-frame vision requires unchanged default decoding')
        self.share_visual=share_visual
        self._visual_context=None

    def reset(self, slot, *, sampling_key=None):
        from .contract import NOOP
        self.states.pop(slot, None)
        self.previous[slot] = np.asarray(NOOP, dtype=np.int64)
        self.pending.discard(slot)
        self._visual_context=None
        if self.look_sampling_seed is not None:
            key = slot if sampling_key is None else sampling_key
            if type(key) is not int or not 0 <= key < 2**32:
                raise ValueError("Per-episode sampling key must be a uint32")
            self.look_rng[slot] = np.random.default_rng(np.random.SeedSequence([self.look_sampling_seed, key]))
        if self.forward_sampling_seed is not None:
            key = slot if sampling_key is None else sampling_key
            if type(key) is not int or not 0 <= key < 2**32:
                raise ValueError('Per-episode sampling key must be a uint32')
            self.forward_rng[slot] = np.random.default_rng(np.random.SeedSequence([self.forward_sampling_seed, key]))
            self.forward_draw.pop(slot,None);self.forward_draw_step[slot]=0

    def _forward_uniform(self,slot):
        step=self.forward_draw_step[slot]
        if step%self.forward_sampling_period==0:
            self.forward_draw[slot]=self.forward_rng[slot].random()
        self.forward_draw_step[slot]=step+1
        return self.forward_draw[slot]

    @torch.inference_mode()
    def act(self, slots, frames):
        if not slots or len(set(slots)) != len(slots) or len(slots) != len(frames):
            raise ValueError("Unique environment slots and aligned frames required")
        if any(s not in self.previous or s in self.pending for s in slots):
            raise ValueError("Reset each slot and acknowledge its last executed action")
        if self.share_visual and len(slots)!=1:
            raise ValueError('Shared vision is currently validated for single-image inference only')
        pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[:, None].to(self.device)
        previous = torch.from_numpy(np.stack([self.previous[s] for s in slots]))[:, None].to(self.device)
        shape = (1, 256, 8, 16)
        state = tuple(torch.cat([self.states[s][i] if s in self.states else
                     torch.zeros(shape,device=self.device) for s in slots], 0) for i in range(2))
        if self.look_sampling_seed is None and not self.look_active_first and self.forward_sampling_seed is None:
            if self.share_visual:
                spatial=self.model.encode(pixels[:,0])
                output=self.model(spatial[:,None],previous,state=state,encoded=True)
                self._visual_context=(tuple(slots),pixels[:,0],spatial)
            else:
                output = self.model(pixels, previous, state=state)
            actions, probabilities = self._host_outputs(output.actions[:, 0], [v[:, 0] for v in output.logits])
            after = output.state
        else:
            # One independent RNG per episode; batching order cannot consume
            # another environment's random draws. No state diagnostics enter.
            uniforms = (torch.from_numpy(np.stack([self.look_rng[s].random(2) for s in slots])).to(self.device)
                        if self.look_sampling_seed is not None else None)
            forward_uniforms = (torch.tensor([self._forward_uniform(s) for s in slots],
                                dtype=torch.float64, device=self.device)
                                if self.forward_sampling_seed is not None else None)
            spatial = self.model.encode(pixels[:, 0])
            if self.share_visual: self._visual_context = (tuple(slots), pixels[:, 0], spatial)
            after = self.model.memory(spatial, state)
            goals = torch.zeros(len(slots), dtype=torch.long, device=self.device)
            decoder_options = {} if self.forward_confidence is None else {'forward_confidence': self.forward_confidence}
            logits, selected = self.model.decoder(after[0], previous[:, 0], goals, look_uniforms=uniforms,
                                                   look_active_first=self.look_active_first, forward_uniforms=forward_uniforms,
                                                   **decoder_options)
            actions, probabilities = self._host_outputs(selected, logits)
        for i, s in enumerate(slots):
            self.states[s] = tuple(x[i:i+1].clone() for x in after)
            self.pending.add(s)
        return actions, [[p[i].tolist() for p in probabilities] for i in range(len(slots))]

    def _host_outputs(self, selected, logits):
        if not self.packed_outputs:
            return selected.cpu().numpy(), [v.softmax(-1).cpu().numpy() for v in logits]
        # Categorical values are small exact integers. Concatenation changes
        # only transport: keep each original softmax kernel/precision, the
        # selected conditional actions, memory and per-episode RNG unchanged.
        probabilities = [v.softmax(-1) for v in logits]
        packed = torch.cat([selected.to(probabilities[0].dtype), *probabilities], -1).cpu().numpy()
        sizes = [v.shape[-1] for v in logits]
        return packed[:, :8].astype(np.int64), np.split(packed[:, 8:], np.cumsum(sizes)[:-1], axis=-1)

    def visual_context(self,slots):
        """Only the current, still-unacknowledged batch; never a history cache."""
        if not self.share_visual or self._visual_context is None or self._visual_context[0]!=tuple(slots) or any(s not in self.pending for s in slots):
            raise ValueError('No matching pending current-frame visual context')
        return self._visual_context[1:]

    def acknowledge(self, slot, action):
        from .contract import ACTION_SIZES
        action=np.asarray(action)
        if slot not in self.pending or action.shape!=(8,) or action.dtype.kind not in 'iu' or np.any(action<0) or np.any(action>=ACTION_SIZES):
            raise ValueError("Invalid actual execution acknowledgement")
        self.previous[slot]=action.copy()
        self.pending.remove(slot)
        if self._visual_context is not None and all(s not in self.pending for s in self._visual_context[0]):
            self._visual_context=None
