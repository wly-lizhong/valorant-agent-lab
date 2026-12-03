"""Prepare, never auto-start, two equal-budget B003 coverage candidates.

The new dataset/selection must already have passed raw human-data admission.
No experiment is prepared if that explicit identity is absent or inconsistent.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from valorant_lab.dataset import sha256,write_json
from valorant_lab.sequence.coverage_pair import compose_coverage,compose_features
from valorant_lab.sequence.coverage_runtime import verify_runtime
from valorant_lab.scenario import digest

B003_SHA="66a00c9d5461a9c2ec5af9ddce7f3c714e40c1e46bc00c76f45616768819908a"
OLD_DATA_SHA="74aef44ba337caec26f17c495bfde60235cdeefb7cf4d932e1454cafc654a895"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old-data","new-data","admission","parent","old-features","new-features","output","reference"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    admission=json.loads(a.admission.read_text(encoding="utf-8"))
    if (admission.get("status")!="approved" or admission.get("split")!="train"
            or admission.get("protocol")!="sequence-20hz-9x9-v1"
            or not admission.get("approved_episode_ids") or not admission.get("dataset_identity_sha256")):
        raise ValueError("Explicit audited train admission is required")
    if sha256(a.parent)!=B003_SHA:raise ValueError("Retained sequence B003 identity mismatch")
    if a.output.exists():raise FileExistsError("Preserve previous experiment bundle")
    runtime=verify_runtime(root)
    a.output.mkdir(parents=True)
    write_json(a.output/"runtime-identity.json",runtime)
    mixed=compose_coverage(a.old_data,a.new_data,a.output/"mixed-data",old_sha256=OLD_DATA_SHA,
            new_sha256=admission["dataset_identity_sha256"],approved_new_train_ids=admission["approved_episode_ids"])
    features=compose_features(a.output/"mixed-data",a.old_features,a.new_features,a.output/"mixed-features")
    config=root/"configs/sequence_b003_coverage_pair_v1.json"
    frozen=dict(schema="b003-coverage-pair-v1",status="prepared_not_started",parent_sha256=B003_SHA,
        old_dataset=OLD_DATA_SHA,new_dataset=admission["dataset_identity_sha256"],
        admission_sha256=sha256(a.admission),config_sha256=sha256(config),
        config=json.loads(config.read_text(encoding="utf-8")),mixture=mixed["coverage"],
        mixed_dataset=mixed["identity_sha256"],mixed_features=features["identity_sha256"],
        runtime_sha256=digest(runtime),runtime_identity="runtime-identity.json",
        evaluation_requires="Same frozen runtime and panels for B003, A, B; reject changed executable/build/resource inputs",
        selection="Compare final bounded checkpoint only; intermediate checkpoint is diagnostic, not cherry-picked",
        comparison_gate="Both runs must reach32768expert presentations, else label budget-incomplete; no winner claim",
        learning_recipes=2,learning_started=False,commands={})
    for name,data,cache in [("A-old",a.old_data,a.old_features),("B-coverage",a.output/"mixed-data",a.output/"mixed-features")]:
        frozen["commands"][name]=[sys.executable,str(root/"scripts/sequence_policy.py"),"train",
            "--dataset",str(data.resolve()),"--reference",str(a.reference.resolve()),
            "--output",str((a.output/name).resolve()),"--config",str(config),"--device","cuda",
            "--features",str(cache.resolve()),"--parent-checkpoint",str(a.parent.resolve()),"--parent-sha256",B003_SHA,
            "--objective-dataset",str(a.old_data.resolve()),"--objective-sha256",OLD_DATA_SHA]
    write_json(a.output/"pair.json",frozen)
    print(json.dumps({"status":"prepared_not_started","new_expert_fraction":mixed["coverage"]["new_expert_fraction"],
                      "pair_manifest":str(a.output/"pair.json")}))

if __name__=="__main__":main()
