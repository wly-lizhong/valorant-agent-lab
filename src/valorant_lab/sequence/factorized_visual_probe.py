"""Explicit zero-update visual ablation; never a default or expert policy.

Choose one independently frozen validity head and one aim representation.
Both receive only current RGB-derived features. No diagnostic state is read.
"""
import torch
from .candidate_aim import LearnedAimDetector, decode_aim, load_aim_detector
from .candidate_readout import load_candidate_detector

PARTS = ('validity013-aim003', 'validity003-legacy')


class FactorizedVisualProbe(LearnedAimDetector):
    def __init__(self, policy, validity_readout, aim_readout, *, parts, device='cuda', component_backend='python'):
        if parts not in PARTS:
            raise ValueError('Explicit registered visual layer substitution required')
        super().__init__(policy, aim_readout, device, proposal_mode='all_components', component_backend=component_backend)
        self.validity_readout = validity_readout.to(device).eval()
        self.parts = parts

    def _score_vectors(self, vectors):
        aim_logits, residual = self.readout.outputs(vectors)
        logits = self.validity_readout(vectors) if self.parts == 'validity013-aim003' else aim_logits
        combined = torch.cat((logits.sigmoid()[:, None], residual), dim=1).cpu().numpy()
        return combined[:, 0].tolist(), combined[:, 1:]

    def _decode_target(self, target, auxiliary, index):
        if self.parts == 'validity003-legacy':
            return target
        return decode_aim(target, auxiliary[index])


def load_factorized_probe(aim_path, aim_sha256, validity_path, validity_sha256,
                          policy, *, parts, device='cuda', component_backend='python'):
    if parts not in PARTS or not validity_path or not validity_sha256:
        raise ValueError('Both frozen heads and a registered diagnostic are required')
    validity = load_candidate_detector(validity_path, validity_sha256, policy,
                                      device, proposal_mode='all_components')
    aim = load_aim_detector(aim_path, aim_sha256, policy, device)
    return FactorizedVisualProbe(policy, validity.readout, aim.readout,
                                 parts=parts, device=device, component_backend=component_backend)
