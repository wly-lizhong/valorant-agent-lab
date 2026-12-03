"""Explicit, verified parent loading for bounded BC and same-parent comparisons.

No newest-file selection, schema conversion, optimizer resume, or state warmup.
The original model and its immutable provenance remain on the server.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
from ..dataset import sha256
from .plan_observation import checkpoint_projection,validate_projection


def checkpoint_request(checkpoint, expected_sha256):
    if (checkpoint is None) != (expected_sha256 is None):
        raise ValueError('Checkpoint path and exact SHA-256 must be supplied together')
    if checkpoint is None:
        return None
    if not isinstance(expected_sha256,str) or not re.fullmatch('[0-9a-f]{64}',expected_sha256):
        raise ValueError('Explicit checkpoint SHA-256 required')
    path=Path(checkpoint).resolve()
    if sha256(path)!=expected_sha256:
        raise ValueError('Checkpoint does not match the explicit SHA-256')
    return path


def load_verified_plan(reference, checkpoint, expected_sha256, *, device='cuda',
                       observation_projection=None):
    import torch
    from .plan_model import load_plan
    from .plan_evaluation import validate_candidate_provenance
    path=checkpoint_request(checkpoint,expected_sha256)
    if path is None:
        raise ValueError('A verified checkpoint is required')
    frozen_path=path.parent/'frozen.json'
    frozen_sha=sha256(frozen_path)
    frozen=json.loads(frozen_path.read_text(encoding='utf-8-sig'))
    payload=torch.load(path,map_location='cpu',weights_only=True)
    identity=validate_candidate_provenance(payload,frozen)
    projection=checkpoint_projection(payload)
    if observation_projection is not None and projection!=validate_projection(observation_projection):
        raise ValueError('Parent observation projection must match the candidate')
    result=dict(kind='verified_plan_checkpoint',checkpoint_name=path.name,
        checkpoint_sha256=expected_sha256,frozen_sha256=frozen_sha,
        training_identity=identity,data_identity=frozen['data']['sha256'],
        updates=payload['updates'],expert_windows=payload.get('expert_windows'),
        observation_projection=projection,optimizer_resumed=False,recurrent_state_resumed=False)
    del payload
    model,receipt=load_plan(reference,path,device=device,observation_projection=projection)
    if sha256(path)!=expected_sha256 or sha256(frozen_path)!=frozen_sha:
        raise ValueError('Parent changed during loading')
    return model,receipt,result

