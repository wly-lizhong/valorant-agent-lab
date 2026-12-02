"""Isolated TF2.15 reference export. Does not import any desktop-control code.

Run with Python3.10+tensorflow-cpu==2.15.1, independently of the PyTorch environment.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--imagenet", action="store_true")
    args = p.parse_args()
    if not 1 <= args.steps <= 8:
        p.error("Use1-8fixed probe frames; not a training run")
    if args.output.exists():
        raise FileExistsError("Preserve reference exports; choose a new output directory")
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    assert tf.__version__.startswith("2.15."), "Pinned Keras2 reference required"
    assert abs(float(tf.keras.backend.hard_sigmoid(tf.constant(2.))) - .9) < 1e-6
    stem = "ak47_sub_55k_drop_d4_dmexpert_28"
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    specs = [json.loads((args.reference / (stem + suffix + ".json")).read_text()) for suffix in ("", "_stateful")]
    allowed = {"InputLayer", "TimeDistributed", "Functional", "Rescaling", "Normalization", "ZeroPadding2D",
               "Conv2D", "BatchNormalization", "Activation", "DepthwiseConv2D", "GlobalAveragePooling2D",
               "Reshape", "Multiply", "Dropout", "Add", "ConvLSTM2D", "Flatten", "Dense", "Concatenate"}
    def check(spec):
        if spec["class_name"] not in allowed:
            raise ValueError("Unexpected serialized layer " + spec["class_name"])
        cfg = spec["config"]
        for layer in cfg.get("layers", []):
            check(layer)
        if "layer" in cfg:
            check(cfg["layer"])
    for spec in specs:
        check(spec)
    original = tf.keras.models.model_from_json(json.dumps(specs[0]))
    original.load_weights(str(args.reference / (stem + ".h5")))
    stateful = tf.keras.models.model_from_json(json.dumps(specs[1]))
    stateful.load_weights(str(args.reference / (stem + "_stateful.h5")))
    # Only shorten the InputLayer's temporal dimension, preserving all weights/ops.
    shorter = json.loads(json.dumps(specs[0]))
    shorter["config"]["layers"][0]["config"]["batch_input_shape"][1] = args.steps
    model = tf.keras.models.model_from_json(json.dumps(shorter))
    model.set_weights(original.get_weights())
    rng = np.random.default_rng(12042)
    rgb = rng.integers(0, 256, (1, args.steps, 150, 280, 3), dtype=np.uint8)
    inputs = rgb[..., ::-1].astype(np.float32)
    begin = time.perf_counter()
    expected = model(inputs, training=False).numpy()
    stateful.reset_states()
    incremental, hidden, cells = [], [], []
    memory = next(l for l in stateful.layers if isinstance(l, tf.keras.layers.ConvLSTM2D))
    for i in range(args.steps):
        incremental.append(stateful(inputs[:, i:i+1], training=False).numpy())
        hidden.append(memory.states[0].numpy().copy())
        cells.append(memory.states[1].numpy().copy())
    incremental = np.concatenate(incremental, axis=1)
    step_error = float(np.max(np.abs(expected - incremental)))
    if not np.allclose(expected, incremental, atol=2e-4, rtol=2e-4):
        raise ValueError(f"Original96-step/stateful source weights disagree: {step_error}")
    vision = model.layers[1].layer
    features = vision(inputs.reshape(-1, 150, 280, 3), training=False).numpy().reshape(1, args.steps, 10, 18, 112)
    arrays = {}
    for layer in vision.layers:
        for i, value in enumerate(layer.get_weights()):
            arrays[f"vision::{layer.name}::{i}"] = value
    recurrent = next(l for l in model.layers if isinstance(l, tf.keras.layers.ConvLSTM2D))
    for i, value in enumerate(recurrent.get_weights()):
        arrays[f"memory::{i}"] = value
    dense_layers = [l.layer for l in model.layers if isinstance(l, tf.keras.layers.TimeDistributed)
                    and isinstance(l.layer, tf.keras.layers.Dense)]
    for index, layer in enumerate(dense_layers):
        for i, value in enumerate(layer.get_weights()):
            arrays[f"head::{index}::{i}"] = value
    args.output.mkdir(parents=True)
    np.savez(args.output / "csgo-weights.npz", **arrays)
    np.savez(args.output / "reference-io.npz", rgb=rgb, features=features,
             hidden=np.stack(hidden, axis=1), cells=np.stack(cells, axis=1), outputs=expected)
    spec = {"schema": "valorant-spatial-reference-v1", "vision": specs[0]["config"]["layers"][1]["config"]["layer"],
            "memory": recurrent.get_config(), "heads": [l.get_config() for l in dense_layers],
            "input_height": 150, "input_width": 280, "channels": "BGR", "scale_location": "inside_vision_graph"}
    (args.output / "architecture.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    receipt = {"tensorflow": tf.__version__, "original_loaded": True, "stateful_loaded": True,
               "source_json_sha256": sha(args.reference / (stem + ".json")),
               "source_h5_sha256": sha(args.reference / (stem + ".h5")),
               "stateful_h5_sha256": sha(args.reference / (stem + "_stateful.h5")),
               "steps": args.steps, "sequence_step_max_abs": step_error,
               "probe_seconds": time.perf_counter() - begin, "normalization": vision.get_layer("normalization").get_weights()[0:2],
               "source_input": "full supplied150x280BGR pixels0..255; internal rescaling/normalization once",
               "original_screen_crop": "The source game runner crops its own client. No center crop is applied to simulator frames."}
    receipt["normalization"] = [v.tolist() for v in receipt["normalization"]]
    if args.imagenet:
        tf.keras.backend.clear_session()
        native = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(150, 280, 3))
        native = tf.keras.Model(native.input, native.get_layer("block5c_add").output)
        target = tf.keras.models.model_from_json(json.dumps(spec["vision"]))
        for layer in target.layers:
            if layer.get_weights():
                layer.set_weights(native.get_layer(layer.name).get_weights())
        # Keras2.15 adds an RGB per-channel rescale after normalization. Fold it
        # into variance to retain the exact shared legacy spatial graph.
        extra = [l for l in native.layers if isinstance(l, tf.keras.layers.Rescaling) and l.name != "rescaling"]
        scale = np.ones(3, np.float32)
        for layer in extra:
            if np.any(np.asarray(layer.offset) != 0):
                raise ValueError("Unexpected ImageNet preprocessing offset")
            scale *= np.asarray(layer.scale)
        norm = target.get_layer("normalization")
        weights = norm.get_weights(); weights[1] = weights[1] / scale**2; norm.set_weights(weights)
        im_input = rgb.reshape(-1, 150, 280, 3).astype(np.float32)
        im_expected = native(im_input, training=False).numpy()
        im_actual = target(im_input, training=False).numpy()
        if not np.allclose(im_actual, im_expected, atol=3e-4, rtol=3e-4):
            raise ValueError("ImageNet affine preprocessing fold is not equivalent")
        values = {f"vision::{layer.name}::{i}": v for layer in target.layers for i, v in enumerate(layer.get_weights())}
        np.savez(args.output / "imagenet-weights.npz", **values)
        np.save(args.output / "imagenet-features.npy", im_expected.reshape(1, args.steps, 10, 18, 112))
        receipt["imagenet_fold_max_abs"] = float(np.max(np.abs(im_actual-im_expected)))
        receipt["imagenet_source"] = "tf.keras.applications.EfficientNetB0 ImageNet weights; RGB, folded affine normalization"
    receipt["artifacts"] = {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
