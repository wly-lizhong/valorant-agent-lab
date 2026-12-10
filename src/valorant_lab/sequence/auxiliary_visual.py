"""Train-origin policy rollouts for auxiliary vision, never expert actions.

The existing SequenceDataset schema is deliberately not used here. Geometry is
offline supervision only. The network input consists solely of RGB-derived
features from the frozen encoder and image regions.
"""
from pathlib import Path
import copy
import json, math
import numpy as np
from ..dataset import sha256, validate_seed_split, write_json
from ..scenario import digest
from .candidate_geometry import visible_head_points
from .candidate_readout import READOUT_INPUTS

SCHEMA = "policy-rollout-visual-only-v1"


def approved_origins(recipe):
    from .data import SequenceDataset
    for name, key in (("samples", "samples_sha256"), ("proofs", "proofs_sha256")):
        if sha256(Path(recipe[name])) != recipe[key]:
            raise ValueError("Frozen expert provenance changed")
    samples = json.loads(Path(recipe["samples"]).read_text())
    proofs = json.loads(Path(recipe["proofs"]).read_text())
    raw_by_id = {r["episode"]: r["raw"] for r in samples}
    origins = {}
    for source in recipe["sources"]:
        data = SequenceDataset(source["dataset"], split="train")
        manifest = Path(source["dataset"]) / "manifest.json"
        for episode in data.episodes:
            eid = episode["id"]
            raw = Path(raw_by_id[eid]) / "episode.json"
            metadata = json.loads(raw.read_text())
            proof = next(p for p in proofs if p.get("episode") == eid)
            if sha256(raw) != proof["metadata_sha256"]:
                raise ValueError("Source metadata changed")
            origin = dict(episode=eid, split="train", source_kind=SCHEMA,
                policy_action_supervision=False, role="holdout" if eid in recipe["holdout_episodes"] else "fit",
                metadata=str(raw), metadata_sha256=sha256(raw), dataset_manifest=str(manifest),
                dataset_manifest_sha256=sha256(manifest), source_fingerprint=episode["source_fingerprint"],
                scenario=metadata["scenario"], engine_seed=metadata["engine_seed"])
            verify_origin(origin)
            if eid in origins:
                raise ValueError("Duplicate origin")
            origins[eid] = origin
    return origins


def verify_origin(origin):
    if (origin.get("split") != "train" or origin.get("source_kind") != SCHEMA
            or origin.get("policy_action_supervision") is not False
            or origin.get("role") not in ("fit", "holdout")):
        raise ValueError("Auxiliary train provenance and explicit nonexpert status required")
    raw, manifest = Path(origin["metadata"]), Path(origin["dataset_manifest"])
    if sha256(raw) != origin["metadata_sha256"] or sha256(manifest) != origin["dataset_manifest_sha256"]:
        raise ValueError("Source identity changed")
    m = json.loads(raw.read_text())
    validate_seed_split(m["split"], m["engine_seed"])
    if (m["split"] != "train" or m["source"] != "human" or m.get("accepted") is not True
            or m["episode_id"] != origin["episode"] or m["scenario"] != origin["scenario"]
            or m["engine_seed"] != origin["engine_seed"]):
        raise ValueError("Origin is not the approved train scenario")
    fingerprint = digest({"meta_sha256": sha256(raw), "chunks": m["chunks"]})
    source = json.loads(manifest.read_text())
    entries = [e for e in source["episodes"] if e["id"] == origin["episode"]]
    if (len(entries) != 1 or entries[0]["split"] != "train"
            or entries[0]["source_fingerprint"] != fingerprint or fingerprint != origin["source_fingerprint"]):
        raise ValueError("Origin missing from approved train manifest")
    if "augmentation" in origin:
        a=origin["augmentation"]
        if (a.get("schema") != "train-camera-jitter-v1" or set(a) != {"schema","position_radius","yaw_degrees","engine_seeds"}
                or not 0 < a["position_radius"] <= 1. or not 0 < a["yaw_degrees"] <= 15.
                or len(a["engine_seeds"]) != 4 or len(set(a["engine_seeds"])) != 4):
            raise ValueError("Bounded preregistered train camera augmentation required")
        for seed in a["engine_seeds"]:
            validate_seed_split("train",seed)
        expected=copy.deepcopy(origin["scenario"])
        expected.update(start_jitter=a["position_radius"],yaw_jitter=a["yaw_degrees"])
        if origin.get("collection_scenario") != expected:
            raise ValueError("Augmentation cannot alter enemy, physics, task or weapon")
    elif "collection_scenario" in origin:
        raise ValueError("Undeclared source transform")


def visual_label(view, target, height, width, *, split, source_kind):
    if split != "train" or source_kind != SCHEMA:
        raise ValueError("Only auxiliary train rollouts can be annotated for learning")
    points = visible_head_points(view, height, width)
    b = target.box
    matched = [p for p in points if b[0]-2 <= p[0] <= b[2]+2 and b[1]-2 <= p[1] <= b[3]+2]
    point = min(matched, key=lambda p: math.dist(p, target.aim)) if matched else None
    return dict(label=int(point is not None), target_aim=list(point) if point else None,
                reason="visible_head" if point else "off_head" if points else "no_visible_head")


def validate_rows(rows, origins, vectors):
    if not rows or len(rows) > 40000 or vectors.shape != (len(rows), READOUT_INPUTS):
        raise ValueError("Bounded matched visual features required")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("Finite FP32 RGB-derived features required")
    seen = set()
    for row in rows:
        if (row.get("split") != "train" or row.get("expert") is not False
                or row.get("source_kind") != SCHEMA or row["episode"] not in origins
                or any(k in row for k in ("action", "actions", "expert_action", "previous_action"))):
            raise ValueError("Policy actions are not expert labels")
        if row.get("role") != origins[row["episode"]]["role"]:
            raise ValueError("Whole-origin holdout cannot be reassigned")
        origin=origins[row["episode"]]
        if "augmentation" in origin:
            seeds=origin["augmentation"]["engine_seeds"]
            variant=row.get("variant")
            if type(variant) is not int or not 0<=variant<4 or row.get("engine_seed") != seeds[variant]:
                raise ValueError("Image must bind its declared train reset variant")
        elif "variant" in row or "engine_seed" in row:
            raise ValueError("Unexpected reset variant")
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("Binary visual target required")
        key = (row["episode"], row["rgb_sha256"], tuple(row["box"]))
        if key in seen:
            raise ValueError("Duplicate visual samples in one origin")
        seen.add(key)
    return np.array([r["role"] == "holdout" for r in rows], bool)


def save_bundle(directory, origins, rows, vectors, *, encoder, parent_sha256, actor_sha256):
    directory = Path(directory)
    if (directory / "manifest.json").exists():
        raise FileExistsError("Preserve completed auxiliary bundle")
    for origin in origins.values():
        verify_origin(origin)
    validate_rows(rows, origins, vectors)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "vectors.npy", vectors, allow_pickle=False)
    write_json(directory / "samples.json", rows)
    manifest = dict(schema=SCHEMA, policy_action_supervision=False, encoder=encoder,
                    parent_sha256=parent_sha256, actor_sha256=actor_sha256, origins=origins,
                    files={n: sha256(directory/n) for n in ("vectors.npy", "samples.json")},
                    policy_inputs="RGB spatial features, image crops and image box coordinates only",
                    label_source="Same-frame rendered head LOS/projection; offline geometric proxy")
    write_json(directory / "manifest.json", manifest)
    return sha256(directory / "manifest.json")


def load_bundle(directory, expected_sha256, *, encoder, parent_sha256):
    directory = Path(directory)
    if sha256(directory / "manifest.json") != expected_sha256:
        raise ValueError("Frozen auxiliary bundle changed")
    m = json.loads((directory / "manifest.json").read_text())
    if (m.get("schema") != SCHEMA or m.get("policy_action_supervision") is not False
            or m["encoder"] != encoder or m["parent_sha256"] != parent_sha256):
        raise ValueError("Wrong auxiliary/encoder identity")
    for n in ("vectors.npy", "samples.json"):
        if sha256(directory/n) != m["files"][n]:
            raise ValueError("Auxiliary features or labels changed")
    for origin in m["origins"].values():
        verify_origin(origin)
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    rows = json.loads((directory / "samples.json").read_text())
    holdout = validate_rows(rows, m["origins"], vectors)
    checked = set()
    for row in rows:
        image = (directory / row["image"]).resolve()
        if not image.is_relative_to(directory.resolve()):
            raise ValueError("Image path escaped bundle")
        if image not in checked:
            if sha256(image) != row["image_sha256"]:
                raise ValueError("Actual recorded RGB evidence changed")
            checked.add(image)
    return vectors, rows, holdout

