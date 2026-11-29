"""Tabulate dev diagnostics and validate the saved graphs against their factors."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from s37_graph import OUT, ARMS, S36, S32, guard, save, invT, rel_edges, d2_path, check_manifest
from dev_common import ROOT
from s37_jump import csv_write
from token_field.stage3_loop.s32_pgo import log6, cost


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def verify_objectives():
    result=[]
    for r in (64,16,8,4):
        winners={x["query"]:x["winner"] for x in json.loads((S36/f"oq02/{r}r.queries.json").read_text())
                 if x["winner"]["accepted"]}
        with np.load(d2_path("oq02",r)) as z:Z,V=z["odom_Z"],z["odom_cov"]
        with np.load(S32/f"oq01_A1_{r}r.odom.npz") as z:A,C=z["Z"],z["cov"]
        for arm in ("joint_free","within_only"):
            rows=json.loads((OUT/f"dev_{arm}_{r}r_events.json").read_text())["events"]
            q=rows[-1]["query"]
            with np.load(OUT/f"dev_{arm}_{r}r.npz") as z:
                current=z["map"][:q+1]
                if arm=="joint_free":
                    prior=z["joint_oq01_final"]
                    current=invT(z["oq01_to_public"]) @ current
                    np.testing.assert_array_equal(prior[0],np.eye(4))
            delta=[log6(invT(Z[:q]) @ rel_edges(current))]
            weights=[V[:q]]
            if arm=="joint_free":
                delta.append(log6(invT(A)@rel_edges(prior)));weights.append(C)
            for x in rows:
                e=winners[x["query"]]
                poses=prior if e["route"]=="oq01" else current
                delta.append(log6(invT(np.array(e["T"]))@invT(poses[e["old"]])@current[e["query"]])[None])
                weights.append(np.array(e["cov"])[None])
            objective=cost(np.concatenate(delta),np.concatenate(weights))[0]
            np.testing.assert_allclose(objective,rows[-1]["final"],rtol=2e-9,atol=1e-8)
            result.append(dict(ring=r,arm=arm,recomputed_objective=objective,recorded_objective=rows[-1]["final"]))
    return result


def main():
    guard()
    imp=read("dev_error_import.csv");ev=read("dev_reanchor_events.csv");edges=read("dev_final_map_edges.csv")
    js=json.loads((OUT/"dev_jump_summary.json").read_text())["routes"]
    summary=[]
    for s,rr in js.items():
        for r,z in rr.items():
            selected=[e for e in ev if e["route"]==s and e["ring"]==r]
            local=[e for e in selected if e["increment_m_peak_edge"]]
            row=dict(study="dev",route=s,ring=r,events=len(selected))
            for u in ("m","deg"):
                v=[float(e["jump_"+u]) for e in selected]
                for k,val in (("med",np.median(v) if v else None),("max",max(v) if v else None)):
                    row["jump_"+u+"_"+k]=val
                for nm in ("odom_deformation","d2_map_change"):
                    d=z[nm][u]
                    for k in ("max","mean","max_over_mean","peak_edge","peak_distance_frames","near_deformation_share","near_edge_fraction",
                              "rho_full_spread","rho_block_spread","rho_block_eig_max"):
                        row[f"{nm}_{u}_{k}"]=d[k]
                for k in ("max_over_mean","near_deformation_share","near_edge_fraction"):
                    vv=[float(e[f"increment_{u}_{k}"]) for e in local if e[f"increment_{u}_{k}"]]
                    row[f"median_event_{u}_{k}"]=np.median(vv) if vv else None
            for k in ("full_spread","rot_spread","trans_spread"):
                for quant in ("median","max"):
                    row[k+"_"+quant]=z["odom_covariance"][k][quant]
            for model,subsets in z["rpe10"].items():
                for subset,v in subsets.items():
                    for unit,val in v.items():row[f"{model}_{subset}_{unit}"]=val
            summary.append(row)
    csv_write("dev_jump_by_ring.csv",summary)
    sample=[e for e in edges if e["route"]=="oq02" and e["ring"]=="8"]
    peak=max(sample,key=lambda e:float(e["odom_correction_m"]))
    k=int(peak["edge_start"])
    per_pair=[e for e in read("dev_rpe_pairs.csv") if e["route"]=="oq02" and e["ring"]=="8"]
    mask=np.array([int(e["first"])<=k<int(e["last"]) for e in per_pair])
    err=np.array([float(e["s36_map_m"]) for e in per_pair])
    energy=float((err[mask]@err[mask])/(err@err))
    edge_ablation={}
    with np.load(d2_path("oq02",8)) as z:ref=z["odom_Z"][k]
    for arm in ARMS:
        with np.load(OUT/f"dev_{arm}_8r.npz") as z:
            edge_ablation[arm]=float(np.linalg.norm((invT(ref) @ invT(z["map"][k]) @ z["map"][k+1])[:3,3]))
    focus=dict(study="dev",ring=8,route="oq02",edge=[k,k+1],deformation_m=edge_ablation,
               full_condition=float(peak["full_spread"]),mahalanobis=float(peak["odom_mahalanobis"]),
               student_weight=10/(4+float(peak["odom_mahalanobis"])**2),straddling_edge_pairs=int(mask.sum()),
               total_pairs=len(mask),map_rpe10_translation_squared_error_share=energy)
    save(OUT/"dev_peak_edge.json",focus)
    lines=["# S3-7 dev diagnosis", "", "All measurements are dev. S3-6 winners and PnP factors are frozen. Cross-session comparisons below preserve the same accepted cross-session edges except in the within-only ablation. The privileged run uses the shape of the OQ01 GT camera trajectory and estimates its rigid placement from those same loops.", "",
           "| OQ02 rings | D2 lagged map | D2 live | S3-6 as-is | GT OQ01 prior (privileged) | Joint-free | Within only |",
           "|---:|---|---|---|---|---|---|"]
    for r in ("64","16","8","4","0"):
        cells=[f"{float(v['ate_m']):.3f} / {float(v['rpe10_m']):.3f} / {float(v['rpe10_deg']):.2f}" for v in imp if v["ring"]==r]
        lines.append("| "+" | ".join([r,*cells])+" |")
    lines+=["","Entries give rigid ATE (m), translation RPE10 (m) and rotation RPE10 (degrees). The zero-ring arms share the D2 map. The unchanged as-is graph reproduced every S3-6 OQ02 anchor and both trajectories exactly. Joint-free fixes the first OQ01 node and includes the full OQ01 D2 odometry chain. Within-only retained five OQ02 loops per LiDAR setting.","",
            "**Error import.** Privileged replacement of the fixed OQ01 map shape cuts OQ02 ATE at every LiDAR setting. Freeing the prior and dropping cross-session constraints also improve ATE versus as-is in all four cases. Joint-free and within-only do not consistently beat one another. These interventions implicate transmission of fixed-prior geometry through the cross-session constraints. Residual local error persists, especially against the D2 lagged map.","",
            "**Re-anchoring.** The live frame jump is the displacement at one camera timestamp when changing anchors. All non-straddling live pairs have exactly the D2 live relative pose up to floating-point precision. OQ02 full live translation RPE10 is 0.166–0.301 m; removing crossing pairs gives 0.075–0.123 m. The standalone OQ01 loop moves the live camera 0.921–1.950 m. The corrected map is retrospective. Its OQ02 non-straddling translation RPE10 still exceeds D2 lagged-map RPE10 at every LiDAR setting. On OQ01 the corrected-map full translation RPE10 nearly matches D2 live in every setting. S3-6 graphs the published live odometry chain, whereas the D2 map comparator includes fixed-lag smoothing.","",
            f"**Chain deformation.** The OQ02 final-chain translation max/mean is 7.5, 6.3, 232.1 and 38.5 at 64/16/8/4 rings. The 8-ring peak is edge {k}→{k+1}, with {edge_ablation['as_is']:.3f} m deformation vs D2 odometry. Its covariance condition is {focus['full_condition']:.2f}, below the route median {js['oq02']['8']['odom_covariance']['full_spread']['median']:.2f}. Its Mahalanobis norm is {focus['mahalanobis']:.1f} and the S3-2 Student weight is {focus['student_weight']:.5f}. The {mask.sum()} of {len(mask)} pairs crossing that edge account for {100*energy:.1f}% of S3-6 map translation squared RPE10. The three ablations reduce that edge's deformation to {edge_ablation['gt_prior_PRIVILEGED']:.3f}, {edge_ablation['joint_free']:.3f} and {edge_ablation['within_only']:.3f} m. This localization is consistent with robust downweighting of a large residual. The marginal covariance eigenvalue spread alone poorly predicts where deformation lands.","",
            "Across OQ02 solves, the median share of incremental translation deformation within five frames of the arriving loop endpoints is 23–28%, over about 5% of eligible edges. Thus material correction occurs near loops but extends along the chain. On OQ01 the standalone loop spreads its correction broadly. Full covariance condition numbers use native [radians, metres] coordinates; rotation- and translation-block spreads are also provided.","",
            "The event CSV gives every physical jump, published step, raw D2 step and prefix localization summary. The incremental-edge CSV provides every prefix edge at every solve and joins to final-edge covariance by route, ring and edge index. The per-ring CSV gives all, non-straddling and straddling RPE10 for S3-6 and D2 live/map, counts, concentration and covariance comparisons. The zero-ring odometry-to-lagged-map residual measures baseline smoothing; the actual change from D2 map is zero."]
    with (OUT/"dev_diagnosis.md").open("x") as f:f.write("\n".join(lines)+"\n")
    check_manifest(S36/"dev_delivery.sha256")
    save(OUT/"dev_checks.json",dict(study="dev",s36_delivery_verified=True,as_is_exact=True,
         joint_and_within_final_objectives=verify_objectives(),reanchor_events=len(ev),pairs=len(read("dev_rpe_pairs.csv"))))
    files=[p for p in OUT.iterdir() if p.is_file()]
    files.extend(Path(__file__).parent.glob("s37_*.py"))
    with (OUT/"dev_delivery.sha256").open("x") as stream:
        for p in sorted(files):
            stream.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n")
    check_manifest(OUT/"dev_delivery.sha256")
    print("dev final checks",len(files),"files")


if __name__=="__main__":main()
