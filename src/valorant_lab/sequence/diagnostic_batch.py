"""Zero-update inference with per-environment memory and one batched transfer."""
from __future__ import annotations
import numpy as np
import torch


class BatchedSequenceActor:
    def __init__(self, model, device="cuda"):
        self.model = model.to(device).eval()
        self.device = device
        self.states = {}
        self.previous = {}
        self.pending = set()

    def reset(self, slot):
        from .contract import NOOP
        self.states.pop(slot, None)
        self.previous[slot] = np.asarray(NOOP, dtype=np.int64)
        self.pending.discard(slot)

    @torch.inference_mode()
    def act(self, slots, frames):
        if not slots or len(set(slots)) != len(slots) or len(slots) != len(frames):
            raise ValueError("Unique environment slots and aligned frames required")
        if any(s not in self.previous or s in self.pending for s in slots):
            raise ValueError("Reset each slot and acknowledge its last executed action")
        pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[:, None].to(self.device)
        previous = torch.from_numpy(np.stack([self.previous[s] for s in slots]))[:, None].to(self.device)
        shape = (1, 256, 8, 16)
        state = tuple(torch.cat([self.states[s][i] if s in self.states else
                     torch.zeros(shape,device=self.device) for s in slots], 0) for i in range(2))
        output = self.model(pixels, previous, state=state)
        actions = output.actions[:, 0].cpu().numpy()
        probabilities = [v[:, 0].softmax(-1).cpu().numpy() for v in output.logits]
        for i, s in enumerate(slots):
            self.states[s] = tuple(x[i:i+1].clone() for x in output.state)
            self.pending.add(s)
        return actions, [[p[i].tolist() for p in probabilities] for i in range(len(slots))]

    def acknowledge(self, slot, action):
        from .contract import ACTION_SIZES
        action=np.asarray(action)
        if slot not in self.pending or action.shape!=(8,) or action.dtype.kind not in 'iu' or np.any(action<0) or np.any(action>=ACTION_SIZES):
            raise ValueError("Invalid actual execution acknowledgement")
        self.previous[slot]=action.copy()
        self.pending.remove(slot)
