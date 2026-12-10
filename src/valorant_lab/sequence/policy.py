"""Spatial recurrent policy with public goal and autoregressive eight-head actions."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .keras_compat import SpatialEncoder, ConvLSTMCell
from .contract import ACTION_SIZES, NOOP

PUBLIC_GOAL = {"id": "lotus_a_entry", "name": "莲华古城 A 入口",
               "instruction": "沿通道前往 A 入口；只处理画面中可见的敌人，确认击杀后继续到达目的地。"}


def goal_index(goal_id):
    if goal_id != PUBLIC_GOAL["id"]:
        raise ValueError("Unknown public goal; course/enemy IDs must not be policy intents")
    return 0


def resize_rgb(frames):
    """Full field of view, no classifier crop or duplicate ImageNet normalization."""
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8:
        raise ValueError("Expected actual uint8 RGB observations [N,3,H,W]")
    if frames.shape[-2:] == (150, 280):
        return frames.float()
    return F.interpolate(frames.float(), (150, 280), mode="bilinear", align_corners=False)


class ActionDecoder(nn.Module):
    def __init__(self, memory_features, *, related=True, previous_action_dropout=0.):
        super().__init__()
        if (isinstance(previous_action_dropout, bool) or not isinstance(previous_action_dropout, (int, float))
                or not math.isfinite(previous_action_dropout) or not 0 <= previous_action_dropout <= 1):
            raise ValueError("Previous-action context dropout must be a finite probability")
        self.previous_action_dropout = float(previous_action_dropout)
        self.related = related
        self.previous = nn.ModuleList(nn.Embedding(n, 8) for n in ACTION_SIZES)
        self.goal = nn.Embedding(1, 16)
        self.context = nn.Sequential(nn.Linear(memory_features + 64 + 16, 128), nn.ReLU())
        self.current = nn.ModuleList(nn.Embedding(n, 8) for n in ACTION_SIZES)
        self.heads = nn.ModuleList(nn.Linear(128 + (8*i if related else 0), n) for i, n in enumerate(ACTION_SIZES))

    def forward(self, memory, previous_action, goal, labels=None, *, look_uniforms=None, look_active_first=False,
                forward_uniforms=None, forward_confidence=None):
        if previous_action.shape != (len(memory), 8) or torch.any(goal != 0):
            raise ValueError("Policy context is previous executed action and one public goal only")
        if look_uniforms is not None:
            if (labels is not None or look_uniforms.shape != (len(memory), 2)
                    or not torch.isfinite(look_uniforms).all()
                    or torch.any(look_uniforms < 0) or torch.any(look_uniforms >= 1)):
                raise ValueError("Look sampling requires two uniform draws and no expert labels")
        if type(look_active_first) is not bool or (look_active_first and (look_uniforms is not None or labels is not None)):
            raise ValueError("Active-first look is deterministic inference only")
        if forward_uniforms is not None and (labels is not None or look_uniforms is not None or look_active_first
                or forward_uniforms.shape != (len(memory),) or not forward_uniforms.is_floating_point()
                or not torch.isfinite(forward_uniforms).all()
                or torch.any(forward_uniforms < 0) or torch.any(forward_uniforms >= 1)):
            raise ValueError("Forward sampling requires one uniform draw per row, no labels or look experiment")
        if forward_confidence is not None and (type(forward_confidence) is not float
                or forward_confidence != .9 or forward_uniforms is None or labels is not None):
            raise ValueError('Registered 0.9 forward confidence is inference sampling only')
        return self._decode_validated(memory, previous_action, goal, labels, look_uniforms=look_uniforms,
                                      look_active_first=look_active_first, forward_uniforms=forward_uniforms,
                                      forward_confidence=forward_confidence)

    def _decode_validated(self, memory, previous_action, goal, labels=None, *, look_uniforms=None, look_active_first=False,
                          forward_uniforms=None, forward_confidence=None):
        """Internal path after SequencePolicy validates the entire goal sequence.

        Do not perform the same host-synchronizing goal check for every frame.
        Public decoder calls still validate above; logits/RNG/gradients unchanged.
        """
        flat = memory.permute(0, 2, 3, 1).reshape(len(memory), -1)
        prior = torch.cat([embed(previous_action[:, i]) for i, embed in enumerate(self.previous)], -1)
        if self.training and self.previous_action_dropout:
            # Mask the whole context for a row; never rewrite executed actions or
            # expert labels. No rescaling, RNG draw at p=0, or inference-time mask.
            keep = torch.rand((len(prior), 1), device=prior.device) >= self.previous_action_dropout
            prior = prior * keep.to(prior.dtype)
        context = self.context(torch.cat((flat, prior, self.goal(goal)), -1))
        logits, chosen, condition = [], [], []
        for i, head in enumerate(self.heads):
            value = head(torch.cat([context, *condition], -1))
            logits.append(value)
            if forward_uniforms is not None and i == 0:
                probabilities = value.softmax(-1)
                cdf = probabilities.cumsum(-1)
                action = (cdf <= forward_uniforms[:, None]).sum(-1).clamp_max(value.shape[-1] - 1)
                if forward_confidence is not None:
                    # Suppress rare sampled stops only when the current image/history
                    # strongly supports forward. Uncertain startup still samples;
                    # no held command, extra memory update or current-head mismatch.
                    action = torch.where(probabilities[:, 1] >= forward_confidence,
                                         torch.ones_like(action), action)
            elif look_uniforms is not None and i in (3, 4):
                # Sample the learned look distribution only. Later heads must
                # condition on this selected action, not a discarded argmax.
                cdf = value.softmax(-1).cumsum(-1)
                action = (cdf <= look_uniforms[:, i - 3, None]).sum(-1).clamp_max(value.shape[-1] - 1)
            elif look_active_first and i in (3, 4):
                # Compare total nonneutral probability with neutral (fixed 0.5
                # boundary), then choose the strongest active category. This is
                # an opt-in diagnostic decoding rule, not a new learned head.
                active = value.clone()
                active[:, 4] = -torch.inf
                needs_look = active.logsumexp(-1) > value[:, 4]
                action = torch.where(needs_look, active.argmax(-1), torch.full_like(needs_look, 4, dtype=torch.long))
            else:
                action = value.argmax(-1) if labels is None else labels[:, i]
            chosen.append(action)
            if self.related: condition.append(self.current[i](action))
        return logits, torch.stack(chosen, -1)


@dataclass
class PolicyOutput:
    logits: list[torch.Tensor]
    actions: torch.Tensor
    state: tuple[torch.Tensor, torch.Tensor]


class SequencePolicy(nn.Module):
    def __init__(self, architecture, *, initialization="random", arrays=None, related=True,
                 seed=12042, freeze_visual=True, previous_action_dropout=0.):
        super().__init__()
        if initialization not in ("random", "imagenet", "csgo"):
            raise ValueError("Unknown initialization")
        if initialization != "random" and arrays is None:
            raise ValueError("Pretrained initialization requires verified exported weights")
        self.architecture = architecture
        self.initialization, self.related, self.seed = initialization, related, seed
        self.input_channels = "BGR" if initialization == "csgo" else "RGB"
        self.checkpoint_visual = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.vision = SpatialEncoder(architecture["vision"], arrays)
            self.memory = ConvLSTMCell()
            if initialization == "csgo": self.memory.load_keras(arrays)
            # Same new head initialization for A/B regardless of pretrained memory.
            torch.manual_seed(seed + 1)
            self.decoder = ActionDecoder(256 * 8 * 16, related=related,
                                         previous_action_dropout=previous_action_dropout)
        self.set_visual_trainable(not freeze_visual)

    def set_visual_trainable(self, enabled):
        self.visual_trainable = bool(enabled)
        self.vision.requires_grad_(enabled)
        self.vision.train(self.training and enabled)

    def train(self, mode=True):
        super().train(mode)
        if not self.visual_trainable: self.vision.eval()
        return self

    def encode(self, frames):
        pixels = resize_rgb(frames)
        if self.input_channels == "BGR": pixels = pixels[:, [2, 1, 0]]
        return self.vision(pixels)

    def forward(self, frames, previous_actions, *, state=None, valid=None, reset=None, goals=None,
                labels=None, encoded=False):
        """Chronological B,T; masks preserve state on padding and reset only valid rows.

        Nonexpert frames remain valid state context. The trainer controls no-grad
        warmup and loss masks; they are never converted into stationary labels.
        """
        b, t = frames.shape[:2]
        if t < 1 or previous_actions.shape != (b, t, 8):
            raise ValueError("Empty or misaligned sequence")
        device = frames.device
        valid = torch.ones((b, t), device=device, dtype=torch.bool) if valid is None else valid.bool()
        reset = torch.zeros_like(valid) if reset is None else reset.bool()
        if goals is None:
            goals = torch.zeros((b, t), device=device, dtype=torch.long)
        elif torch.any(goals != 0):
            raise ValueError("Policy context is previous executed action and one public goal only")
        if valid.shape != (b, t) or reset.shape != (b, t) or goals.shape != (b, t):
            raise ValueError("Sequence mask/goal shape mismatch")
        logits, actions = [[] for _ in ACTION_SIZES], []
        for i in range(t):
            if encoded:
                x = frames[:, i]
            elif self.checkpoint_visual and self.visual_trainable and self.training and torch.is_grad_enabled():
                # Recompute the encoder during backward, retaining the exact RNG
                # stream for stochastic depth. Pixels need no input gradients.
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(self.encode, frames[:, i], use_reentrant=False, preserve_rng_state=True)
            else:
                x = self.encode(frames[:, i])
            if state is not None:
                keep = (~(reset[:, i] & valid[:, i]))[:, None, None, None]
                state = tuple(s * keep for s in state)
            proposed = self.memory(x, state)
            prior = tuple(torch.zeros_like(s) for s in proposed) if state is None else state
            mask = valid[:, i, None, None, None]
            state = tuple(torch.where(mask, n, old) for n, old in zip(proposed, prior))
            values, action = self.decoder._decode_validated(state[0], previous_actions[:, i], goals[:, i],
                                                           None if labels is None else labels[:, i])
            for out, v in zip(logits, values): out.append(v)
            actions.append(action)
        return PolicyOutput([torch.stack(v, 1) for v in logits], torch.stack(actions, 1), state)


def expert_loss(output, actions, expert, valid):
    mask = expert.bool() & valid.bool()
    if not mask.any():
        raise ValueError("No expert labels in loss; run context-only chunks as warmup")
    return torch.stack([F.cross_entropy(logit[mask], actions[..., i][mask]) for i, logit in enumerate(output.logits)]).mean()


class StatefulPolicy:
    """One instance per environment; actual applied action must be acknowledged."""
    def __init__(self, model, device="cpu", goal_id=PUBLIC_GOAL["id"]):
        self.model, self.device = model.to(device).eval(), torch.device(device)
        self.reset(goal_id)

    def reset(self, goal_id=PUBLIC_GOAL["id"]):
        self.goal = goal_index(goal_id)
        self.state = None
        self.previous = np.asarray(NOOP, dtype=np.int64)
        self.pending = False

    @torch.no_grad()
    def act(self, rgb):
        if self.pending:
            raise RuntimeError("Acknowledge actual execution before consuming another observation")
        pixels = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1)[None, None].to(self.device)
        prior = torch.as_tensor(self.previous, device=self.device)[None, None]
        output = self.model(pixels, prior, state=self.state)
        self.state = output.state
        self.pending = True
        return output.actions[0, 0].cpu().numpy()

    def observe_executed(self, action):
        action = np.asarray(action)
        if not self.pending or action.shape != (8,) or action.dtype.kind not in "iu" or np.any(action < 0) or np.any(action >= ACTION_SIZES):
            raise ValueError("Actual execution acknowledgment invalid")
        self.previous = action.copy()
        self.pending = False
