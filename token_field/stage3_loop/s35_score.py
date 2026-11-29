"""Seal dev predictions, then join the original evaluator and apply the registered rule."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lidar_corr"))
import numpy as np
from dev_common import ROOT,PB,guard,save
from token_field.stage3_loop.verify_inputs import RINGS,candidates

CASES=(64,16,8,4)
MODELS=("dev_archived_sigma_point_bf","dev_radial_point_bf","dev_log_bf")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    guard()
    ids={e["id"] for r in CASES for e in candidates(r)}
    assert len(ids)==144
    paths=[PB/n for n in ("dev_preregistration.md","dev_numerical_design.md","dev_sign_check_design.md","dev_refinement_design.md","dev_cast.so")]
    for r in CASES:
        for s in ("oq01","oq02"):
            v=PB/f"dev_verified_{s}_{r}.json"
            assert sorted(json.loads(v.read_text())["dev_candidates"])==sorted(e["id"] for e in candidates(r) if e["old_session"]==s)
            paths.extend((v,PB/f"dev_radial_{s}_{r}.json"))
    for prefix in ("dev_candidate_","dev_certificate_"):
        files=list(PB.glob(prefix+"*.json"))
        assert {p.stem[len(prefix):] for p in files}==ids
        paths.extend(files)
    required=[]
    for p in PB.glob("dev_candidate_*.json"):
        row=json.loads(p.read_text())
        if not row["dev_accept"] and not row["dev_value_converged"]:
            required.append(PB/f"dev_refined_{row['id']}.json")
    assert set(required)==set(PB.glob("dev_refined_*.json"))
    paths.extend(required)
    paths.extend((ROOT/"token_field/stage3_loop").glob("s35_*"))
    paths.extend((ROOT/"token_field/lidar_corr").glob("*.py"))
    with (PB/"dev_predictions.sha256").open("x") as f:
        for p in sorted(paths):
            f.write(f"{sha(p)}  {p.relative_to(ROOT)}\n")
def score():
    guard()
    manifest=PB/"dev_predictions.sha256"
    subprocess.run(["sha256sum","--quiet","--strict","-c",str(manifest)],check=True,cwd=ROOT)
    from token_field.stage3_loop.verify_score import labels
    truth=labels({r:candidates(r) for r in RINGS})
    data=[]
    for r in CASES:
        for e in candidates(r):
            k=e["id"]
            rec=json.loads((PB/f"dev_candidate_{k}.json").read_text())
            cert=json.loads((PB/f"dev_certificate_{k}.json").read_text())
            first=rec["dev_log_bf"]
            refined=PB/f"dev_refined_{k}.json"
            if refined.exists():
                rec.update(json.loads(refined.read_text()))
            last=rec["dev_quadrature"][-1]
            cal=rec["dev_prior_calibration"]
            assert rec["dev_accept"]==(rec["dev_log_bf"]>0)
            x=dict(study="dev",id=k,dev_rings=r,query_session=e["query_session"],dev_true=truth[k],
                   dev_initial_log_bf=first,dev_expanded_integration=refined.exists(),
                   dev_n_rays=rec["dev_n_rays"],dev_prior_spins=cal["dev_prior_spins"],dev_prior_crossings=cal["dev_prior_crossings"],
                   dev_sigma_rho_m=rec["dev_radial_sigma_m"],**{m:rec[m] for m in MODELS},
                   dev_decision_stable=rec["dev_decision_stable"],dev_value_converged=rec["dev_value_converged"],
                   dev_scramble_a=last["dev_independent_log_bf"][0],dev_scramble_b=last["dev_independent_log_bf"][1],
                   dev_doubling_delta=last["dev_doubling_delta"],dev_between_delta=last["dev_between_scrambles_delta"],
                   dev_min_numerator_ess=min(last["dev_numerator_ess"]),dev_positive_lower=cert["dev_log_bf_lower_bound"])
            assert all(np.isfinite(x[m]) for m in MODELS)
            data.append(x)
    with (PB/"dev_scored_candidates.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    report={}
    viable=True
    for r in CASES:
        rows=[x for x in data if x["dev_rings"]==r]
        denom=[sum(x["dev_true"]==v for x in rows) for v in (True,False)]
        counts={m:[sum(x["dev_true"]==v and x[m]>0 for x in rows) for v in (True,False)] for m in MODELS}
        ta,fa=counts["dev_log_bf"]
        ok=2*ta>=denom[0] and fa==0
        viable&=ok
        false=[x for x in rows if not x["dev_true"] and x["dev_log_bf"]>0]
        report[str(r)]=dict(dev_true_false_denominators=denom,dev_true_false_accepted=counts,
             dev_meets_criterion=ok,dev_sign_stable=sum(x["dev_decision_stable"] for x in rows),
             dev_magnitude_converged=sum(x["dev_value_converged"] for x in rows),
             dev_false_accepts=[x["id"] for x in false],
             dev_positive_bounds=sum((x["dev_positive_lower"] or 0)>0 for x in rows),
             dev_certified_false_accepts=[x["id"] for x in false if (x["dev_positive_lower"] or 0)>0],
             dev_sigma_range_m=[min(x["dev_sigma_rho_m"] for x in rows),max(x["dev_sigma_rho_m"] for x in rows)])
    result=dict(study="dev",dev_viable=viable,dev_prediction_sha256=sha(manifest),dev_rings=report)
    save(PB/"dev_verifier_results.json",result)
    lines=["# Dev shared-pose verifier", "", (PB/"dev_preregistration.md").read_text().strip(), "",
           f"**Dev decision: {'VIABLE' if viable else 'FAIL'}.** Every number below is dev. Entries show accepted / total from the frozen true or false class.", "",
           "| Dev rings | Archived point true, false | Radial point true, false | Shared-pose radial true, false | Sign stable | Magnitude converged | False accepts with a positive lower bound |",
           "|---|---|---|---|---|---|---|"]
    for r,d in report.items():
        n=d["dev_true_false_denominators"]
        cell=lambda m:", ".join(f"{a}/{b}" for a,b in zip(d["dev_true_false_accepted"][m],n))
        cells=[r,*[cell(m) for m in MODELS],str(d["dev_sign_stable"]),str(d["dev_magnitude_converged"]),str(len(d["dev_certified_false_accepts"]))]
        lines.append("| "+" | ".join(cells)+" |")
    lines.extend(["","The radial scale is estimated separately on each dev route and ring, from strictly earlier spins with finite first-return innovations, before their field update. Scheduled candidate query and source scans are excluded. Raw signed innovations are scaled about zero, matching the zero-centered hit model. This is an empirical predictive scale including field and pose error.",
                  "", "Each dev evidence estimate averages the whole-spin likelihood ratio over one shared right-perturbed SE(3) pose under its archived PnP covariance. Normalized prior/proposal weights correct all proposal adaptation. Ray likelihoods and the frozen zero threshold are unchanged. Independent scrambled integrations and nested budget doubling measure numerical sensitivity. Magnitude convergence also requires a minimum numerator effective sample size. Candidate files contain both integrals, effective sizes, tolerances and changes at every budget.",
                  "", "The supplementary independent Gaussian draws bound the exact integral from below using a simultaneous one-sided 99% dev confidence construction. These lower bounds can certify false-positive signs even when the magnitude accuracy check fails. They do not certify negative signs.","",
                  "Radial scale ranges (dev metres): "+", ".join(f"{r}r [{d['dev_sigma_range_m'][0]:.3f}, {d['dev_sigma_range_m'][1]:.3f}]" for r,d in report.items())+".",
                  "", "The score table includes per-candidate evidence, reference labels, calibration counts, sign stability, magnitude diagnostics and bounds. Duplicate physical frame pairs recur across ring settings."])
    for x in data:
        if x["dev_expanded_integration"]:
            lines.append(f"\nDev expanded integration for {x['id']} gave {x['dev_log_bf']:.2f} nats, compared with {x['dev_initial_log_bf']:.2f} initially. The final independent estimates were {x['dev_scramble_a']:.2f} and {x['dev_scramble_b']:.2f} nats, with minimum numerator ESS {x['dev_min_numerator_ess']:.2f}.")
    if not viable:lines.extend(["","The failed registered dev condition leaves the PGO sanity check and operational freeze untriggered. The prediction manifest records the pre-label estimates."])
    with (PB/"dev_verifier_report.md").open("x") as f:f.write("\n".join(lines)+"\n")
    print(json.dumps(result,indent=1))
if __name__=="__main__":{"freeze":freeze,"score":score}[sys.argv[1]]()
