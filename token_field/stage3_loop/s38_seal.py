"""Freeze methods, then predictions, then the complete S3-8 dev delivery."""
import hashlib
import os
from pathlib import Path
import sys
from s38_run import ARMS, OUT, RINGS, ROOT, S32, S36, S37, SEAL, VERIFIER, check_manifest, d2_path, guard

HERE=Path(__file__).resolve().parent


def seal(path, paths):
    guard()
    with path.open("x") as f:
        for p in sorted(set(paths)):
            assert p.is_file() and p.stat().st_size, p
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n")
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o444)
    check_manifest(path)
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


def method():
    for prior in (VERIFIER,S36/"dev_verifier_predictions.sha256",S36/"dev_delivery.sha256",S37/"dev_delivery.sha256"):
        check_manifest(prior)
    rules=[OUT/"dev_preregistration.md",OUT/"operator3_v2_rules.md"]
    files=rules+[HERE/n for n in ("s38_kernel.py","s38_run.py","s38_seal.py","s38_score.py","s32_pgo.py","s36_replay.py","s36_verifier.py","verify_inputs.py")]
    files.extend([ROOT/"token_field/oq02/multigraph.py",ROOT/"token_field/oq02/evaluate.py",
                  ROOT/"token_field/stage0_lingbot_v2/math_utils.py",ROOT/"token_field/lidar_corr/dev_common.py",
                  VERIFIER,S36/"dev_verifier_predictions.sha256",S36/"dev_delivery.sha256",S37/"dev_delivery.sha256"])
    for r in RINGS:
        files.extend([d2_path("oq01",r),d2_path("oq02",r),S32/f"oq01_A1_{r}r.odom.npz",S32/f"oq01_A1_{r}r.graph.json",
                      S36/f"oq02/{r}r.queries.json",S36/f"oq01/{r}r.graph.json"])
    seal(SEAL,files)
    for p in rules + [p for p in files if p.name.startswith("s38_")]:
        p.chmod(0o444)


def predictions():
    check_manifest(SEAL)
    files=[SEAL]
    for s in ("oq01","oq02"):
        for r in RINGS:
            for a in ARMS:
                files.extend([OUT/f"dev_{s}_{r}r_{a}.npz",OUT/f"dev_{s}_{r}r_{a}_events.json"])
    seal(OUT/"dev_predictions.sha256",files)
    for p in files:
        p.chmod(0o444)


def finish():
    for p in (SEAL,OUT/"dev_predictions.sha256",VERIFIER,S36/"dev_delivery.sha256",S37/"dev_delivery.sha256"):
        check_manifest(p)
    seal(OUT/"dev_delivery.sha256",list(OUT.iterdir())+list(HERE.glob("s38_*.py")))


if __name__=="__main__":
    {"method":method,"predictions":predictions,"finish":finish}[sys.argv[1]]()
