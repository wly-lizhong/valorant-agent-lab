"""RGB-only visibility + aim residual, an independent small auxiliary head."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .candidate_readout import CandidateReadout, LearnedCandidateDetector
from .visual_combat_probe import VisibleTarget

RESIDUAL_SCALE = "box-size-plus-margin2-min4-v1"

class CandidateAimReadout(CandidateReadout):
    def __init__(self):
        super().__init__()
        self.aim = nn.Linear(64, 2)
        nn.init.zeros_(self.aim.weight)
        nn.init.zeros_(self.aim.bias)

    def outputs(self, vectors):
        if vectors.ndim != 2 or vectors.shape[1] != len(self.mean):
            raise ValueError("Image feature vector shape")
        hidden = self.net[1](self.net[0]((vectors - self.mean) / self.scale))
        return self.net[2](hidden).squeeze(-1), self.aim(hidden).tanh()

    def forward(self, vectors):
        return self.outputs(vectors)[0]

    def initialize_from_validity(self, old):
        self.load_state_dict(old.state_dict(), strict=False)
        # The extra output starts at zero so pre-adaptation execution retains
        # the old proposal aim, rather than shifting to its box centre.
        nn.init.zeros_(self.aim.weight)
        nn.init.zeros_(self.aim.bias)


def decode_aim(target, residual):
    value = np.asarray(residual, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all() or np.any(np.abs(value) > 1.000001):
        raise ValueError("Bounded finite learned image residual required")
    b = target.box
    # Match the two-pixel association margin used by offline labels, including
    # tiny fragments whose heuristic aim is close to the opposite box edge.
    scale = np.maximum([b[2] - b[0] + 3, b[3] - b[1] + 3], 4.).astype(float)
    point = np.asarray(target.aim) + value * scale
    return VisibleTarget(target.box, tuple(float(x) for x in point), target.red_pixels)


class LearnedAimDetector(LearnedCandidateDetector):
    def _score_vectors(self, vectors):
        logits, residual = self.readout.outputs(vectors)
        combined = torch.cat((logits.sigmoid()[:, None], residual), dim=1).cpu().numpy()
        return combined[:, 0].tolist(), combined[:, 1:]

    def _decode_target(self, target, auxiliary, index):
        return decode_aim(target, auxiliary[index])


def load_aim_detector(path, expected_sha256, policy, device="cuda"):
    from ..dataset import sha256
    from .cache import encoder_identity
    path = Path(path)
    if sha256(path) != expected_sha256:
        raise ValueError("Candidate aim checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != "visible-candidate-aim-v1" or state["encoder"] != encoder_identity(policy):
        raise ValueError("Wrong aim head or frozen encoder identity")
    if (state["config"].get("proposal_mode") != "all_components"
            or state["config"].get("residual_scale") != RESIDUAL_SCALE):
        raise ValueError("Fixed image proposal protocol required")
    head = CandidateAimReadout()
    head.load_state_dict(state["readout"], strict=True)
    return LearnedAimDetector(policy, head, device, proposal_mode="all_components")
