"""Evaluate the sealed Helmert arm in the original S3-2 gauges."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from token_field.stage1_diag import run_stage1
from token_field.stage3_loop import s32_report
from token_field.stage3_loop.integrity import D2, digest
from token_field.stage3_loop.report import metrics, read, rigid_chart, table
from token_field.stage3_loop.s33_diagnosis import OUT, S32, RINGS, READING
from token_field.stage3_loop.s33_run import array_hash


def verify_single_variable(label, case, receipt, new):
    prior = S32 / "reanchor"
    current = OUT / "helmert"
    scale = case["s_odo"]
    weights = read(current / (label + ".weights.json"))
    assert weights["diagnosis_sha256"] == digest(OUT / "pre_pgo_diagnosis.json")
    assert weights["s_odo"] == scale == max(1.0, case["chi2"] / 6)
    assert weights["odometry_edges_in_solve"] == 300 and weights["pnp_edges_in_solve"] == 1
    with np.load(current / (label + ".odom.npz")) as edges, np.load(prior / (label + ".odom.npz")) as original:
        np.testing.assert_array_equal(edges["native_cov"], original["cov"])
        np.testing.assert_array_equal(edges["cov"], scale * original["cov"])
        for key in ("Z", "native_live", "native_nav"):
            np.testing.assert_array_equal(edges[key], original[key])
        assert weights["raw_odometry_sha256"] == array_hash(original["cov"][:300])
        assert weights["scaled_odometry_sha256"] == array_hash(edges["cov"][:300])
    assert weights["pnp_cov_sha256"] == array_hash(np.array(receipt["loop_cov_right"]))
    baseline_graph = read(prior / (label + ".graph.json"))
    for key in ("pnp", "loop_cov_right", "loop_pose", "root", "old", "current"):
        assert receipt[key] == baseline_graph[key]
    if scale == 1.0:
        assert receipt == baseline_graph
        assert digest(current / (label + ".graph.json")) == digest(prior / (label + ".graph.json"))
        with np.load(prior / (label + ".npz")) as base:
            assert set(base.files) == set(new.files)
            for key in base.files:
                assert base[key].dtype == new[key].dtype and base[key].shape == new[key].shape
                assert base[key].tobytes() == new[key].tobytes(), key
    return dict(weight_receipt=weights, unit_scale_full_output_bitwise=(True if scale == 1.0 else None))


def evaluate():
    assert (OUT / "predeclared_reading.md").read_text().strip() == READING
    diagnosis = read(OUT / "pre_pgo_diagnosis.json")
    control = read(OUT / "bitwise_control.json")
    assert control["all_arrays_bitwise"] and control["window_log_bitwise"]
    integrity = read(OUT / "integrity.json")
    assert integrity["identical"]
    s32_report.TRT = OUT / "helmert"
    previous = read(S32 / "s32_report.json")
    ground, valid = run_stage1.truth("oq01")
    prefix = valid & (np.arange(len(ground)) < 290)
    assert len(ground) == 352 and valid[36] and valid[300]
    cases = {}
    for k in RINGS:
        key = str(k)
        label = f"oq01_A1_{k}r"
        current = s32_report.TRT
        receipt = read(current / (label + ".graph.json"))
        case = diagnosis["cases"][key]
        with np.load(D2 / (label + ".npz")) as d2, np.load(current / (label + ".npz")) as new:
            assert np.array_equal(d2["score_valid"], valid) and np.array_equal(new["score_valid"], valid)
            verified = verify_single_variable(label, case, receipt, new)
            verified.update(s32_report.verify_trajectory(label, d2, new, receipt))
            scores = {"D2": {}, "S32": previous["cases"][key]["scores"]["PGO"], "Helmert": {}}
            for stream in ("map", "live"):
                chart = rigid_chart(d2[stream][prefix, :3, 3], ground[prefix, :3, 3])
                for arm, data in (("D2", d2), ("Helmert", new)):
                    row = metrics(data[stream], ground, valid, chart)
                    independent = s32_report.independent_score(data[stream], ground, valid, d2[stream])
                    s32_report.check_close([row["rigid_ate_m"], row["suffix_fixed_prefix_m"]], independent)
                    scores[arm][stream] = row
                assert scores["D2"][stream] == previous["cases"][key]["scores"]["D2"][stream]
                if case["s_odo"] == 1.0:
                    assert scores["Helmert"][stream] == scores["S32"][stream]
        baseline, treated = scores["D2"]["map"], scores["Helmert"]["map"]
        ate_ratio = treated["rigid_ate_m"] / baseline["rigid_ate_m"]
        cases[key] = dict(scores=scores, diagnosis=case, verification=verified,
                          gn=receipt["gn"], pnp_inliers=receipt["pnp"]["inliers"],
                          map_suffix_improved=treated["suffix_fixed_prefix_m"] < baseline["suffix_fixed_prefix_m"],
                          map_ate_change_pct=100 * (ate_ratio - 1), map_guard=ate_ratio <= 1.05)
    hits = sum(c["diagnosis"]["chi2_per_6"] > 10 for c in cases.values())
    wins = sum(c["map_suffix_improved"] for c in cases.values())
    guards = sum(c["map_guard"] for c in cases.values())
    assert hits == diagnosis["cases_above_10"]
    report = dict(reading=READING, cases=cases, control=control, integrity=integrity,
                  decision=dict(cases_above_10=hits, H_OD_supported=hits >= 4, map_suffix_wins=wins,
                                map_ATE_guard_passes=guards, adopt=bool(wins >= 4 and guards == 5),
                                independent_loop_events=1, ring_cases=5),
                  method=dict(share_definition=diagnosis["shares"], coordinates=diagnosis["coordinates"],
                              suffix="Rigid D2 prefix chart [0,290), separately per ring and stream, applied to [290,352).",
                              route_ate="Each trajectory independently rigid-aligned across the whole route.",
                              graph="S3-2 Student-t nu=4 GN at 300, same PnP and moving anchor, all odometry edge covariances multiplied by the per-case s_odo.",
                              coverage=dict(route=int(valid.sum()), prefix=int(prefix.sum()), suffix=int((valid & ~prefix).sum()))),
                  source_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("s33_*.py"))},
                  s32_manifest_sha256=digest(S32 / "outputs.sha256"),
                  pre_fit_sha256=digest(OUT / "pre_pgo_diagnosis.json"))
    run_stage1.write(OUT / "s33_report.json", report)
    return report


def render(report):
    decision, cases = report["decision"], report["cases"]
    verdict = "ADOPT" if decision["adopt"] else "HOLD"
    support = "supported" if decision["H_OD_supported"] else "unsupported"
    lines = [f"# S3-3 · {verdict} for Operator 3 v1", "",
             f"H-OD is {support} under the predeclared rule. {decision['cases_above_10']}/5 cases exceeded χ²/6 of 10. Corrected-map suffix RMSE fell against D2 in {decision['map_suffix_wins']}/5 cases. {decision['map_ATE_guard_passes']}/5 passed the whole-route map ATE guard. All five ring configurations use the same OQ01 revisit.", "",
             READING, "", "## Pre-PGO closure consistency", ""]
    rows = []
    for k, c in cases.items():
        d = c["diagnosis"]
        chain, pnp = d["shares"]["chain"], d["shares"]["pnp"]
        rows.append([k, f"{d['chi2']:.6f}", f"{d['chi2_per_6']:.6f}", f"{d['s_odo']:.6f}",
                     "yes" if d["unit_floor_applied"] else "no",
                     f"{100*chain['whitened_trace']:.5f} / {100*pnp['whitened_trace']:.5f}",
                     f"{100*chain['along_residual']:.5f} / {100*pnp['along_residual']:.5f}"])
    table(lines, ["Rings", "χ²", "χ²/6", "Applied s_odo", "Floor used", "Chain / PnP share (%)",
                  "Chain / PnP along residual (%)"], rows)
    lines += ["The diagnosis uses the 264 archived consecutive D2 edges from 36 through 300 and the archived PnP observation. For each right-local edge Z, the chain covariance advances as C ← Ad(Z⁻¹) C Ad(Z⁻¹)ᵀ + Σ_edge. At camera 300, e = Log(T_pnp⁻¹ T_chain), S = C + Σ_pnp and χ² = eᵀ S⁻¹ e. The third and fourth columns use six degrees of freedom. Each edge uses its S3-2 endpoint marginal, treating different edges and the loop as independent.", "",
              "The covariance share of each component M is tr(S⁻¹M)/6. Its share along the observed residual is (uᵀMu)/χ² for u = S⁻¹e. Both measures are unit invariant. The JSON records the full matrices and residual. A single closure tests aggregate consistency. It cannot identify how errors are distributed along the chain or establish a common cause with kinetic VCE.", "",
              "## Corrected-map adoption criteria"]
    rows = []
    for k, c in cases.items():
        scores = c["scores"]
        rows.append([k, *[f"{scores[a]['map']['suffix_fixed_prefix_m']:.5f}" for a in ("D2", "S32", "Helmert")],
                     *[f"{scores[a]['map']['rigid_ate_m']:.5f}" for a in ("D2", "Helmert")],
                     f"{c['map_ate_change_pct']:+.3f}%", "pass" if c["map_guard"] else "fail"])
    table(lines, ["Rings", "D2 suffix m", "S3-2 suffix m", "Helmert suffix m", "D2 ATE m", "Helmert ATE m",
                  "ATE change", "Guard"], rows)
    zero = cases["0"]["scores"]
    old_suffix = zero["S32"]["map"]["suffix_fixed_prefix_m"]
    new_suffix = zero["Helmert"]["map"]["suffix_fixed_prefix_m"]
    higher_rpe = sum(c["scores"]["Helmert"]["map"]["rpe10"]["m"] > c["scores"]["D2"]["map"]["rpe10"]["m"]
                     for c in cases.values())
    lines += [f"Only the 0-ring case received a covariance increase. Its corrected-map suffix RMSE rose from {old_suffix:.5f} m with unscaled S3-2 to {new_suffix:.5f} m with Helmert scaling. Corrected-map translational RPE10 exceeded D2 in {higher_rpe}/5 cases.", ""]
    for stream, title in (("live", "Live at publication"), ("map", "Corrected map")):
        lines += ["## " + title]
        rows = []
        for k, c in cases.items():
            for arm in ("D2", "Helmert"):
                m = c["scores"][arm][stream]
                close = m["closure_36_300"]
                rpe = m["rpe10"]
                rows.append([k, arm, *[f"{m[name]:.5f}" for name in ("rigid_ate_m", "suffix_fixed_prefix_m", "suffix_whole_route_gauge_m")],
                             f"{close['m']:.5f}", f"{close['deg']:.5f}", f"{rpe['m']:.5f}", f"{rpe['deg']:.5f}"])
        table(lines, ["Rings", "Arm", "Rigid ATE m", "Prefix-gauge suffix m", "Route-gauge suffix m",
                      "36→300 m", "36→300 °", "RPE10 m", "RPE10 °"], rows)
    coverage = report["method"]["coverage"]
    rpe_n = {s["rpe10"]["n"] for c in cases.values() for arm in c["scores"].values() for s in arm.values()}
    assert len(rpe_n) == 1
    lines += [f"Each arm uses {coverage['route']}/352 valid frames, {coverage['prefix']} frames for the frozen D2 prefix alignment, {coverage['suffix']}/62 suffix frames, one closure and {rpe_n.pop()} 10 m RPE pairs. Each case and stream uses its own D2 prefix chart for the primary suffix. Whole-route rigid ATE and the secondary route-gauge suffix use each trajectory’s whole-route fit.", "",
              "## Replay and integrity", "",
              "The diagnosis was recorded before the fresh D2 control and five treatment replays. Each treatment used the S3-2 solver with the same 300 odometry measurements, node-0 gauge, single PnP edge and Gauss–Newton covariance, Student-t ν=4 and rigid window re-anchor at frame 300. The graph received s_odo times each odometry covariance. All 51 later edges were appended after this single solve. The D2 comparator uses its usual lag-retired map. The treatment map combines the solved publication history through frame 300 with the re-anchored live releases for frames 301–351.", "",
              "The 8-ring D2 control reproduced all 17 arrays and the VCE log bitwise. For all five treatments the raw graph inputs and native D2 trajectory matched S3-2. Checks cover the weighted solver objective, active window poses, rotated velocities and gravity, unchanged biases, pre-300 releases and post-300 relative motion. All four unit-scale treatments reproduced the 17 S3-2 output arrays and entire graph receipt bitwise. An independent rigid fit reproduced the decision metrics.", "",
              f"Before and after SHA-256 inventories matched all {report['integrity']['files']} protected entries, including the S3-2 outputs and code. All replays used the lingbot-map interpreter on CPU, with one BLAS thread per worker and at most two workers."]
    (OUT / "s33_summary.md").write_text("\n".join(lines) + "\n")
    print(decision, flush=True)


if __name__ == "__main__":
    render(evaluate())
