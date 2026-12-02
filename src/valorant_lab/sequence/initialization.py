"""Verified external initializations and FP32 source-framework parity."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from ..dataset import sha256, write_json
from .keras_compat import SourcePolicy, SpatialEncoder
from .policy import SequencePolicy


def verify_export(directory):
    directory = Path(directory)
    receipt = json.loads((directory/"receipt.json").read_text(encoding="utf-8"))
    if (not receipt.get("original_loaded") or not receipt.get("stateful_loaded")
            or receipt.get("sequence_step_max_abs", float("inf")) > 2e-4):
        raise ValueError("Original TF source has not passed sequence/stateful verification")
    for name, expected in receipt["artifacts"].items():
        if Path(name).name != name or sha256(directory/name) != expected:
            raise ValueError("Reference artifact identity mismatch")
    return receipt, json.loads((directory/"architecture.json").read_text(encoding="utf-8"))


def verify_torch_parity(directory, output, *, device="cpu"):
    directory, output = Path(directory), Path(output)
    if output.exists(): raise FileExistsError("Preserve parity receipts")
    receipt, spec = verify_export(directory)
    torch.set_num_threads(4)
    with np.load(directory/"csgo-weights.npz", allow_pickle=False) as arrays:
        model = SourcePolicy(spec, arrays).to(device).eval()
    with np.load(directory/"reference-io.npz", allow_pickle=False) as fixture:
        rgb = torch.from_numpy(fixture["rgb"].copy()).permute(0, 1, 4, 2, 3).to(device)
        state, values, hidden, cells, features = None, [], [], [], []
        with torch.no_grad():
            for i in range(rgb.shape[1]):
                value, state, feature = model(rgb[:, i], state)
                values.append(value.cpu().numpy())
                hidden.append(state[0].permute(0, 2, 3, 1).cpu().numpy())
                cells.append(state[1].permute(0, 2, 3, 1).cpu().numpy())
                features.append(feature.permute(0, 2, 3, 1).cpu().numpy())
        actual = {"features": np.stack(features, 1), "hidden": np.stack(hidden, 1),
                  "cells": np.stack(cells, 1), "outputs": np.stack(values, 1)}
        errors = {}
        for name, value in actual.items():
            reference = fixture[name]
            error = float(np.max(np.abs(value-reference)))
            close = bool(np.allclose(value, reference, atol=5e-4, rtol=2e-4))
            errors[name] = {"max_abs": error, "allclose": close, "shape": list(value.shape)}
        if (directory/"imagenet-weights.npz").exists():
            with np.load(directory/"imagenet-weights.npz", allow_pickle=False) as arrays:
                vision = SpatialEncoder(spec["vision"], arrays).to(device).eval()
            with torch.no_grad():
                im = vision(rgb.flatten(0, 1).float()).permute(0, 2, 3, 1).cpu().numpy().reshape(1, rgb.shape[1], 10, 18, 112)
            expected = np.load(directory/"imagenet-features.npy", allow_pickle=False)
            errors["imagenet_features"] = {"max_abs": float(np.max(np.abs(im-expected))),
                                            "allclose": bool(np.allclose(im, expected, atol=5e-4, rtol=2e-4))}
    result = {"schema": "valorant-sequence-parity-v1", "passed": all(v["allclose"] for v in errors.values()),
              "errors": errors, "device": str(device), "torch": torch.__version__, "dtype": "float32",
              "reference_receipt_sha256": sha256(directory/"receipt.json"),
              "architecture_sha256": sha256(directory/"architecture.json"),
              "tolerance": {"atol": 5e-4, "rtol": 2e-4}, "random_probe_steps": receipt["steps"]}
    write_json(output, result)
    if not result["passed"]: raise ValueError("Source conversion parity failed; no training allowed")
    return result


def initialized_policy(directory, initialization, *, related=True, seed=12042, freeze_visual=True):
    directory = Path(directory)
    _, spec = verify_export(directory)
    parity = json.loads((directory/"torch-parity.json").read_text(encoding="utf-8"))
    if not parity["passed"] or parity["reference_receipt_sha256"] != sha256(directory/"receipt.json"):
        raise ValueError("Verified Torch parity is required before using transferred weights")
    if initialization not in ("imagenet", "csgo"):
        raise ValueError("Formal A/B initialization must be ImageNet or CSGO")
    if initialization == "imagenet" and not parity["errors"].get("imagenet_features", {}).get("allclose"):
        raise ValueError("ImageNet preprocessing not numerically verified")
    with np.load(directory/(initialization+"-weights.npz"), allow_pickle=False) as arrays:
        model = SequencePolicy(spec, initialization=initialization, arrays=arrays, related=related,
                               seed=seed, freeze_visual=freeze_visual)
    identity = {"initialization": initialization, "weights_sha256": sha256(directory/(initialization+"-weights.npz")),
                "parity_sha256": sha256(directory/"torch-parity.json"), "architecture_sha256": sha256(directory/"architecture.json"),
                "reference_receipt_sha256": sha256(directory/"receipt.json"), "new_head_seed": seed+1,
                "memory_source": "csgo" if initialization == "csgo" else "new",
                "new_bc_memory_dropout": 0.0, "new_bc_recurrent_dropout": 0.0,
                "batch_norm_statistics": "frozen", "source_training_dropout_reproduced": False,
                "channels": model.input_channels, "geometry": "full_fov_resize_150x280_no_crop"}
    return model, identity
