"""SHA-256 seals for the S3-6 prediction and evaluation phases."""
import hashlib
import json
import os
from pathlib import Path
import sys
from s36_replay import OUT, MANIFEST, check_manifest
from dev_common import ROOT, RUN, PA, PB, save, guard
from token_field.stage3_loop.verify_inputs import RINGS, candidates


def freeze(name, paths):
    guard()
    dest = OUT / name
    with dest.open("x") as stream:
        for p in sorted(set(paths)):
            assert p.is_file() and p.stat().st_size, p
            stream.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n")
        stream.flush()
        os.fsync(stream.fileno())
    for p in paths:
        if OUT in p.parents:
            p.chmod(0o444)
    dest.chmod(0o444)
    check_manifest(dest)


def decide():
    check_manifest(MANIFEST)
    paths = [MANIFEST, Path(__file__).with_name("s36_replay.py")]
    for r in RINGS:
        if not r:
            continue
        ids = []
        for session in ("oq01", "oq02"):
            p = OUT / f"dev_point_{session}_{r}r.json"
            paths.append(p)
            ids.extend(x["id"] for x in json.loads(p.read_text())["scores"])
        assert sorted(ids) == sorted(e["id"] for e in candidates(r))
    freeze("dev_verifier_predictions.sha256", paths)


def trajectories():
    check_manifest(OUT / "dev_verifier_predictions.sha256")
    paths = [MANIFEST, OUT / "dev_verifier_predictions.sha256", OUT / "dev_protected_inputs.sha256",
             Path(__file__), Path(__file__).with_name("s36_pgo.py"), Path(__file__).with_name("s36_score.py")]
    for r in RINGS:
        paths.append(OUT / f"oq02/{r}r.queries.json")
        for s in ("oq01", "oq02"):
            paths.extend([OUT / f"{s}/{r}r.npz", OUT / f"{s}/{r}r.graph.json"])
    freeze("dev_trajectories.sha256", paths)


def finish():
    from integrity_dev import inventory
    check_manifest(OUT / "dev_trajectories.sha256")
    check_manifest(OUT / "dev_protected_inputs.sha256")
    check_manifest(PA / "dev_delivery.sha256")
    check_manifest(PB / "dev_delivery.sha256")
    protected = json.loads((PA / "dev_protected_after.json").read_text())["files"]
    current = {k: v for k, v in inventory().items() if not Path(k).name.startswith("s36_")}
    assert protected == current
    save(OUT / "dev_integrity.json", dict(study="dev", protected_paths_verified=len(current),
         s35_delivery_manifests_verified=True, verifier_manifest_verified=True,
         trajectory_manifest_verified=True))
    paths = [p for p in OUT.rglob("*") if p.is_file()]
    paths.extend(Path(__file__).parent.glob("s36_*.py"))
    freeze("dev_delivery.sha256", paths)
    print("dev protected", len(current), "and all delivery hashes verified")


if __name__ == "__main__":
    {"decide": decide, "trajectories": trajectories, "finish": finish}[sys.argv[1]]()
