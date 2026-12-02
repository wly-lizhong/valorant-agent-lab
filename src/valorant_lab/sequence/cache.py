"""Bounded frozen-encoder cache; identity binds weights, pixels and geometry."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from ..dataset import sha256, write_json
from ..scenario import digest


def encoder_identity(model):
    import hashlib
    h = hashlib.sha256()
    for name, value in sorted(model.vision.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return {"sha256": h.hexdigest(), "channels": model.input_channels,
            "geometry": "full_fov_bilinear_150x280_align_corners_false", "augmentation": "none"}


def build_features(dataset, model, output, *, batch_size=16, max_bytes=4*1024**3, device="cpu"):
    if model.visual_trainable:
        raise ValueError("Feature caching forbidden for trainable vision")
    if not 1 <= batch_size <= 256: raise ValueError("Invalid encoding batch")
    output = Path(output)
    if output.exists(): raise FileExistsError("Use a new feature cache")
    if sum(v["steps"] for v in dataset.episodes)*112*10*18*4 > max_bytes:
        raise ValueError("Feature cache disk budget exceeded")
    output.mkdir(parents=True)
    model = model.to(device).eval()
    began = time.perf_counter(); reading = encoding = 0.
    records = {}
    with torch.no_grad():
        for index, episode in enumerate(dataset.episodes):
            source = dataset.arrays(index)["frames"]
            path = output/(episode["id"]+".npy")
            values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                             shape=(episode["steps"], 112, 10, 18))
            for start in range(0, len(source), batch_size):
                at = time.perf_counter()
                pixels = torch.from_numpy(np.array(source[start:start+batch_size])).permute(0, 3, 1, 2).to(device)
                reading += time.perf_counter()-at; at = time.perf_counter()
                features = model.encode(pixels).cpu().numpy()
                if features.shape[1:] != (112, 10, 18) or not np.isfinite(features).all():
                    raise ValueError("Unexpected spatial features")
                values[start:start+len(features)] = features
                encoding += time.perf_counter()-at
            values.flush(); del values
            records[episode["id"]] = {"file": path.name, "sha256": sha256(path)}
    receipt = {"schema": "valorant-sequence-features-v1", "dataset": dataset.manifest["identity_sha256"],
               "encoder": encoder_identity(model), "episodes": records, "seconds": time.perf_counter()-began,
               "read_seconds": reading, "encode_seconds": encoding}
    receipt["identity_sha256"] = digest(receipt)
    write_json(output/"manifest.json", receipt)
    return receipt


class FeatureCache:
    def __init__(self, directory, dataset, model):
        if model.visual_trainable: raise ValueError("Cached features cannot follow vision unfreezing")
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/"manifest.json").read_text(encoding="utf-8"))
        record = self.manifest
        if (digest({k:v for k,v in record.items() if k != "identity_sha256"}) != record["identity_sha256"]
                or record["dataset"] != dataset.manifest["identity_sha256"]
                or record["encoder"] != encoder_identity(model)):
            raise ValueError("Stale feature cache")
        self.arrays = {}
        for episode in dataset.episodes:
            entry = record["episodes"][episode["id"]]
            path = self.directory/entry["file"]
            if Path(entry["file"]).name != entry["file"] or sha256(path) != entry["sha256"]:
                raise ValueError("Changed feature cache")
            self.arrays[episode["id"]] = np.load(path, mmap_mode="r", allow_pickle=False)

    def chunk(self, item):
        result = np.zeros((len(item["valid"]), 112, 10, 18), np.float32)
        result[:item["end"]-item["start"]] = self.arrays[item["episode_id"]][item["start"]:item["end"]]
        return result
