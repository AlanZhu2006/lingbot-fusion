"""A3 method, replay-input, prediction and delivery receipts, in that order."""
import sys
from pathlib import Path
from s39_run import OUT, SEAL, LAG_SEAL, S38, RINGS, ROOT, S32, S36, RUN, VERIFIER, A2_SEAL, check_manifest, read, d2_path
from s38_run import S37
from s38_seal import seal

HERE=Path(__file__).resolve().parent
PROTECTED=(VERIFIER,S36/"dev_verifier_predictions.sha256",S36/"dev_delivery.sha256",
           S37/"dev_delivery.sha256",A2_SEAL,S38/"dev_delivery.sha256")


def method():
    for receipt in (*PROTECTED,OUT/"dev_extractor.sha256"):check_manifest(receipt)
    new=list(HERE.glob("s39_*.py"))+[OUT/"dev_preregistration.md",OUT/"operator3_v3_rules.md",OUT/"dev_extractor_provenance.md"]
    files=new+list(PROTECTED)+[OUT/"dev_extractor.sha256"]
    files.extend(HERE/n for n in ("s32_pgo.py","s32_graph.py","s36_verifier.py","s36_replay.py","s36_score.py","s38_kernel.py",
                                  "s38_run.py","s38_score.py","s38_score_check.py","s38_seal.py","verify_inputs.py","verify_field.py"))
    pkg=ROOT/"token_field"
    files.extend((pkg/"stage1_diag").glob("*.py"))
    files.extend([pkg/"stage1_diag/first_return.cpp",RUN/"stage1-diag-20261128/first_return.so",
                  pkg/"lidar_corr/dev_common.py",pkg/"stage0_implicit/oq01_io.py",pkg/"stage0_implicit/scalar_field.py",
                  pkg/"stage0_implicit/return_anchors.py",pkg/"stage0_lingbot_v2/math_utils.py",
                  pkg/"oq02/multigraph.py",pkg/"oq02/evaluate.py",RUN/"stage1-diag2-20261128/inputs/visual_calibration.json",
                  RUN/"stage1-diag2-20261128/inputs/oq01_A1.npz",RUN/"oq02-heldout-20261129/artifacts/oq02_A1.npz"])
    for r in RINGS:
        for s in ("oq01","oq02"):
            p=d2_path(s,r)
            files.extend([p,p.with_suffix(".windows.jsonl"),S36/f"dev_point_{s}_{r}r.json"])
        files.extend([S36/f"oq02/{r}r.queries.json",S36/f"oq01/{r}r.graph.json",S32/f"oq01_A1_{r}r.graph.json",S32/f"oq01_A1_{r}r.odom.npz"])
    seal(SEAL,files)
    for p in new:p.chmod(0o444)


def lag_inputs():
    check_manifest(SEAL)
    paths=[SEAL]
    for s in ("oq01","oq02"):
        for r in RINGS:
            path=OUT/f"dev_lag_{s}_{r}r_check.json"
            c=read(path)
            assert c["route"]==s and c["ring"]==r and c["map_live_retirement_clocks_exact"]
            assert c["nodes"]==c["edges"]+1 and c["windows"]>0
            assert c["min_joint_eigenvalue"]>0 and c["min_edge_eigenvalue"]>0
            paths.extend([path,OUT/f"dev_lag_{s}_{r}r.npz"])
    seal(LAG_SEAL,paths)
    for p in paths:p.chmod(0o444)


def predictions():
    for receipt in (SEAL,LAG_SEAL):check_manifest(receipt)
    paths=[SEAL,LAG_SEAL]
    for s in ("oq01","oq02"):
        for r in RINGS:
            paths.extend([OUT/f"dev_{s}_{r}r_A3.npz",OUT/f"dev_{s}_{r}r_A3_events.json"])
    seal(OUT/"dev_predictions.sha256",paths)
    for p in paths:p.chmod(0o444)


def finish():
    for p in (*PROTECTED,SEAL,LAG_SEAL,OUT/"dev_predictions.sha256"):check_manifest(p)
    paths=list(OUT.iterdir())+list(HERE.glob("s39_*.py"))
    seal(OUT/"dev_delivery.sha256",paths)


if __name__=="__main__":
    {"method":method,"lag":lag_inputs,"predictions":predictions,"finish":finish}[sys.argv[1]]()
