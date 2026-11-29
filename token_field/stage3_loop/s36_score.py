"""Join dev references only after the frozen predictions and ten maps are sealed."""
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation
from s36_replay import OUT, MANIFEST, check_manifest
from dev_common import RUN, save, guard
from token_field.oq02.evaluate import SEQ, metric, quarters, reference
from token_field.stage3_loop.s32_pgo import invT
from token_field.stage3_loop.verify_inputs import RINGS, OQ02, d2_path, candidates


def edge_labels(r, gt, valid):
    if r:
        evidence = {x["id"]: x for s in ("oq01", "oq02") for x in
                    json.loads((OUT / f"dev_point_{s}_{r}r.json").read_text())["scores"]}
    else:
        evidence = {}
    rows = []
    decisions = {x["query"]: x["winner"]["accepted"] for x in
                 json.loads((OUT / f"oq02/{r}r.queries.json").read_text())}
    oq01 = json.loads((OUT / f"oq01/{r}r.graph.json").read_text())
    for e in candidates(r):
        s, q = e["old_session"], e["query_session"]
        i, j = e["old"], e["query"]
        assert valid[s][i] and valid[q][j]
        expected = invT(gt[s][i]) @ gt[q][j]
        delta = invT(expected) @ e["T"]
        trans = float(np.linalg.norm(delta[:3, 3]))
        rot = float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        decision = decisions[j] if q == "oq02" else oq01["accepted"]
        score = evidence[e["id"]]["total_log_bf"] if r else None
        assert decision == (score is not None and score > 0.)
        rows.append(dict(study="dev", id=e["id"], ring=r, source=s, query_session=q, old=i, query=j,
                         verifier_defined=bool(r), log_bf=score, accepted=decision, true=trans <= 1. and rot <= 5.,
                         error_m=trans, error_deg=rot))
    return rows


def trajectory_stats(path, d2, G, valid, t):
    distance = np.r_[0., np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1).cumsum()]
    stats = []
    for p in (d2, path):
        with np.load(p) as z:
            np.testing.assert_array_equal(z["t"], t)
            P = z["map"][valid]
        row = metric(P, G)
        row["quarter_rmse_m"] = quarters(P, G, distance)
        assert np.isfinite(row["quarter_rmse_m"]).all()
        stats.append(row)
    base, corrected = stats
    ratio = {u: corrected["rpe10"][u] / base["rpe10"][u] for u in ("m", "deg")}
    return dict(d2=base, corrected=corrected, rpe10_change_pct={u: 100*(v-1.) for u, v in ratio.items()},
                rpe10_ratio=ratio, ate_falls=corrected["rigid_ate_m"] < base["rigid_ate_m"],
                valid_frames=int(valid.sum()), total_frames=len(t))


def numbers(values):
    return " / ".join(f"{v:.3f}" for v in values)


def render(report):
    out = ["# S3-6 dev PGO sanity check", "", (OUT/"dev_preregistration.md").read_text().strip(), "",
           f"**Dev {'PASS' if report['passes'] else 'FAIL'}.** Corrected OQ02 ATE fell in {report['oq02_ate_falls']}/4 LiDAR cases. "
           f"False accepted edge instances across both routes: {report['false_accepts']}.",
           "", "Every number in this report is dev. T/F counts are accepted true/false edge instances. "
           "D2 and corrected ATE and quarter RMSEs are in metres. RPE10 change is translation/rotation relative to the D2 map. "
           "Quarters use equal intervals of reference distance after one whole-route rigid alignment. "
           "The zero-ring verifier is undefined on both routes.", ""]
    for s in ("oq02", "oq01"):
        out.extend([f"## {s.upper()} dev", "", "| Rings | Accepted T/F | Within / cross accepted | D2 → corrected ATE | RPE10 Δ m / deg (%) | D2 quarters | Corrected quarters |",
                    "|---:|---:|---:|---:|---:|---|---|"])
        for r in RINGS:
            row=report["routes"][s][str(r)]
            a=row["accepted"]; b=row["d2"]; c=row["corrected"]; p=row["rpe10_change_pct"]
            out.append(f"| {r} | {a['true']}/{a['false']} | {a['within']}/{a['cross']} | {b['rigid_ate_m']:.3f} → {c['rigid_ate_m']:.3f} | {p['m']:+.2f} / {p['deg']:+.2f} | {numbers(b['quarter_rmse_m'])} | {numbers(c['quarter_rmse_m'])} |")
        out.append("")
    out.append("Dev RPE10 increases above 10%: " + (", ".join(report["rpe10_breaches"]) or "none") + ".")
    out.append("OQ02-only dev reading: " + ("pass." if report["oq02_only_passes"] else "fail."))
    out.extend(["", "Verifier selection was post hoc on S3-5 dev. Its code, radial rule and strict positive log-BF rule were frozen before S3-6 scoring. All LiDAR point scores were reproduced exactly from sealed D2 fields using frozen causal per-route/ring radial scales. The archived query winners, relative transforms and covariances were preserved. OQ02 re-ran its original multi-loop solver with the original D2 OQ01 map as the cross-session prior. OQ01 ran the S3-2 single-edge graph separately. The zero-ring trajectories equal D2 exactly.", "",
                "Per-edge dev decisions, truth labels and transform errors appear in dev_edges.csv. The JSON contains absolute D2 and corrected RPE10 and both sets of quarter errors."])
    with (OUT/"dev_report.md").open("x") as f:
        f.write("\n".join(out)+"\n")


def main():
    guard()
    for p in (MANIFEST, OUT/"dev_verifier_predictions.sha256", OUT/"dev_trajectories.sha256"):
        check_manifest(p)
    refs = {"oq01": RUN/"long-oxford/raw/gt-tum.txt", "oq02": SEQ/"processed/trajectory/gt-tum.txt"}
    t, gt, valid = {}, {}, {}
    for s, path in refs.items():
        with np.load(d2_path(s, 64)) as z:
            t[s] = z["t"]
        gt[s], valid[s] = reference(path, t[s])
    allrows = []
    routes = {s: {} for s in refs}
    breaches = []
    prior = json.loads((OQ02/"oq02_report.json").read_text())
    for r in RINGS:
        edges = edge_labels(r, gt, valid)
        allrows.extend(edges)
        baseline_edges = {(v["source"], v["old"], v["query"]): not v["error"]["false"]
                          for v in prior["p2"][str(r)]["edges"]}
        for v in edges:
            if v["query_session"] == "oq02":
                assert baseline_edges[v["source"], v["old"], v["query"]]==v["true"]
        for s in refs:
            row = trajectory_stats(OUT/f"{s}/{r}r.npz", d2_path(s, r), gt[s][valid[s]], valid[s], t[s])
            selected = [v for v in edges if v["query_session"] == s and v["accepted"]]
            row["accepted"] = dict(true=sum(v["true"] for v in selected), false=sum(not v["true"] for v in selected),
                                   within=sum(v["source"]==s for v in selected), cross=sum(v["source"]!=s for v in selected))
            row["verifier_defined"] = bool(r)
            if not r:
                assert row["d2"]==row["corrected"] and not selected
            if s=="oq02":
                np.testing.assert_allclose(row["d2"]["rigid_ate_m"],prior["p1"][str(r)]["map"]["rigid_ate_m"],rtol=1e-12)
            for unit, ratio in row["rpe10_ratio"].items():
                if ratio > 1.1:
                    breaches.append(f"{s} {r}r {unit}")
            routes[s][str(r)] = row
    falls = sum(routes["oq02"][str(r)]["ate_falls"] for r in RINGS if r)
    false = sum(v["accepted"] and not v["true"] for v in allrows)
    oq02_false = sum(v["accepted"] and not v["true"] and v["query_session"]=="oq02" for v in allrows)
    report = dict(study="dev", candidate_verifier="Operator 3 v1-candidate verifier", routes=routes,
                  oq02_ate_falls=falls, false_accepts=false, rpe10_breaches=breaches,
                  passes=(false==0 and falls>=3 and not breaches),
                  oq02_only_passes=(oq02_false==0 and falls>=3 and not any(x.startswith("oq02") for x in breaches)))
    with (OUT/"dev_edges.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    save(OUT/"dev_results.json",report)
    render(report)
    print("dev passes",report["passes"],"dev ATE wins",falls,"dev false accepts",false,"dev RPE breaches",breaches)


if __name__=="__main__":
    main()
