"""Append round 2 to the preserved round-1 report and seal the output set."""
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from collect import OUT, D2, RINGS, collect, load, checksum
from round2 import ROOT, CONTROL, CASE

WORK = OUT/"round2"
FIRST = OUT/"round1_record"
TITLE = "Round 2 (lingbot-map env)"


def write_json(path,data):
    tmp=path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def table(headers,rows):
    def line(cells):
        return "| "+" | ".join(str(v) for v in cells)+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(r) for r in rows])


def metric_cells(r,absent=()):
    def stream(k):
        return f'{r[k]["rigid_ate_m"]:.4f} / {r[k]["rpe10"]["m"]:.4f}'
    scales=" / ".join("—" if i in absent else f"{s:.5g}" for i,s in enumerate(r["final_s"]))
    return [stream("live"),stream("map"),scales,f'{r.get("process_wall_s",r["wall_s"]):.1f}']


METRICS=["Live ATE / RPE10 (m)","Map ATE / RPE10 (m)","Final s, kin / bias / LiDAR / vis","Wall (s)"]


def integrity():
    frozen=load(FIRST/"integrity.json")
    files={str(p.relative_to(ROOT)):checksum(p) for tree in frozen["roots"]
           for p in sorted((ROOT/tree).rglob("*")) if p.is_file()}
    manifest="".join(f"{files[k]}  {k}\n" for k in sorted(files))
    before=(WORK/"protected-before.sha256").read_text()
    after=WORK/"protected-after.sha256"
    after.write_text(manifest)
    assert before==manifest
    # Verify every original round-1 output. Four requested master-file updates
    # have an immutable copy retained alongside the original stop record.
    for line in (FIRST/"outputs.sha256").read_text().splitlines():
        sha,name=line.split("  ",1)
        path=(FIRST/name) if (FIRST/name).exists() else (OUT/name)
        assert checksum(path)==sha,path
    result=dict(identical=before==manifest,before_files=len(files),after_files=len(files),
                roots=frozen["roots"],added=[],removed=[],changed=[],
                before_manifest_sha256=checksum(WORK/"protected-before.sha256"),after_manifest_sha256=checksum(after),
                round1_outputs_verified=True,round1_archive="round1_record/")
    write_json(OUT/"integrity.json",{**frozen,TITLE:result})
    return result


def report():
    control=load(OUT/CONTROL/"control_check.json")
    result=collect()
    d5=load(WORK/"D5_dt0_dynamics.json")
    d5["whole_imu_energy"]=load(WORK/"D5_all_imu_energy.json")
    hilti=load(WORK/"D6_hilti.json")
    check=integrity()
    branches={}
    heads=[f"## {TITLE}"]
    add=heads.append
    exact=control["all_arrays_bitwise"]
    summary=load(OUT/CONTROL/f"{CASE}.json")
    if exact:
        add(f'**Control passed.** All {len(control["arrays"])} arrays in {CASE} reproduced archived D2 byte for byte. Maximum absolute live/map ATE or translational RPE delta was {control["max_abs_ate_rpe_delta_m"]:.3g} m. The tolerance exception was unnecessary.')
    else:
        add(f'**Control deviation.** Array bytes differ. Maximum absolute live/map ATE or translational RPE delta was {control["max_abs_ate_rpe_delta_m"]:.12g} m. The corrected protocol permits continuation; every signed metric delta and per-array comparison is in control_lingbotenv/control_check.json.')
    add(f'The control took {summary["wall_s"]:.1f} s including scoring and serialization. Each replay used the lingbot-map Python executable and its own NumPy 2.2.6, imported before token_field. Seven one-thread CPU workers were allowed concurrently. The initial camera clocks and frozen development calibration match the first-round input protocol. Only the scorer used evaluation ground truth.')
    add('All 22 intervention replays cover 352 exposures and 2,893 spins. Each row reports rigid ATE and translational RPE at the first 10 m distance crossing. The JSON includes angular RPE10 in degrees. Scales are **variance ratios** s. The tables show the last learned s, which would apply at the next solve. Standard-deviation multipliers are √s and nominal precision multipliers are 1/s, before any residual-dependent robust weights. A dash indicates a group with zero rows. Wall times for new intervention cases include process startup, scoring and serialization. Archived wall times cover replay only.')
    add("### D3 · No vision")
    ts=[]
    for r in result["D3"]:
        ts.append([r["case"].removeprefix("oq01_"),*metric_cells(r,(3,)),f'{r["d2_live_ate"]:.4f}',
                   f'{100*r["relative_live_ate_change"]:+.2f}%',r["branch"].split(";")[0]])
    add(table(["Case",*METRICS,"D2 live ATE (m)","Change","Case outcome"],ts))
    add('All ten replays had zero visual-pose and depth rows. The scalar η retained its original initial and random-walk priors. The seven shared visual-error states and their priors disappeared. The unobserved visual VCE slot remained at its neutral value of one, with zero energy and redundancy. The 0-ring case was skipped.')
    pairs=result["D3_pairs"]
    assert all(p["variance_log_identical"] and p["imu_whitened_bitwise"] for p in pairs.values())
    dp=max(p["map_all_max_position_delta_m"] for p in pairs.values())
    dl=max(p["live_frames7_on_max_position_delta_m"] for p in pairs.values())
    de=max(p["live_all_max_position_delta_m"] for p in pairs.values())
    add(f'A1 and A8 also differ in publication time. A8 releases its first eight live poses at exposure 7. All five paired VCE histories and all departing IMU residual arrays match byte for byte. After undoing each output’s first-live-camera chart, the largest A1/A8 map position difference was {dp:.2g} m over all frames. Live positions from frame 7 onward agreed to {dl:.2g} m. The first batch accounts for a maximum {de:.3g} m live difference. There are five underlying graph solutions and ten published live streams. The JSON records byte comparisons and rotation differences for every pair.')
    per={r["case"]:r["branch"] for r in result["D3"]}
    joint={a:all(per[f"oq01_A{a}_{r}"]=="within 5%" for r in ("8r","4r")) for a in (1,8)}
    branches["D3"]=dict(per_case=per,within_5_percent_on_both_8r_and_4r=joint)
    add("The joint 8r-and-4r criterion "+("holds for both A1 and A8." if all(joint.values()) else
        "holds for "+", ".join(f"A{a}" for a in joint if joint[a])+"." if any(joint.values()) else
        "holds for neither A1 nor A8.")+" The last column applies the declared per-case rule. A decrease beyond 5% lies outside its two stated branches.")
    for arm,title in (("D4-a","Ray budget"),("D4-b","Grid spacing")):
        rows=result[arm]
        add(f"### {arm} · {title}")
        ts=[]
        for r in rows:
            line=[r["case"].split("_")[-1],*metric_cells(r),f'{r["d2_live_ate"]:.4f}']
            if arm=="D4-a":
                a=r["available"]
                line+= [f'{a["median"]:,.0f} / {a["min"]:,} / {a["max"]:,}',
                        f'{a["below_budget"]:,}',f'{r["factor_rows"]["physical_returns"]:,}']
            ts.append(line)
        extra=["Available/spin, median / min / max","Spins below 6,144","Sampled total"] if arm=="D4-a" else []
        add(table(["A1 rings",*METRICS,"D2 live ATE (m)",*extra],ts))
        ate=rows[0]["live"]["rigid_ate_m"]
        fired=ate<.20
        branches[arm]=dict(fired=fired,criterion_64r_live_ate_below_m=.20,observed_m=ate)
        if arm=="D4-a":
            add('Available counts are physical returns after ring and 0.7–30 m range selection, measured before sampling in each replay. The deterministic sampler takes the lesser of available returns and 6,144, at 0.20 m grid spacing. The first two scans retain D2’s full-scan velocity bootstrap. On 64r, the 29.895 m live RPE10 and 291.44 m first-pose-aligned endpoint error confirm a trajectory failure. Final s_kin grew from 5,586 to 182,482. Increasing the budget reduced rigid ATE on 16r and 8r, while their live RPE10 rose from 0.0755 to 0.1172 m and from 0.0805 to 0.0874 m. The single run per setting cannot isolate the mechanism of the dense failure.')
        else:
            add('The grid spacing was 0.10 m with 1,536 sampled returns per spin. All three cases completed within the three-hour per-case limit.')
        add(f'The 64r live ATE was {ate:.4f} m. The pre-declared '+("ray-budget" if arm=="D4-a" else "grid-resolution")+ " branch "+("fired." if fired else "did not fire."))
    add("### D5 · IMU timestamps")
    ts=[]
    for r in result["D5"]:
        ts.append([f'{r["dt_ms"]:+d}' if r["dt_ms"] else "0 (D2)",*metric_cells(r),
                   f'{r["variance_reduction_factor"]:.3f}'])
    add(table(["dt (ms)",*METRICS,"s_kin(0) / s_kin(dt)"],ts))
    qualifying=[r["dt_ms"] for r in result["D5"] if r["dt_ms"] and r["variance_reduction_factor"]>=5]
    branches["D5"]=dict(fired=bool(qualifying),qualifying_offsets_ms=qualifying)
    add('The signed offset was added to every raw IMU timestamp before gravity initialization and integration. LiDAR and camera clocks stayed fixed. The zero row comes from archived D2. '+("The fivefold variance-reduction criterion fired. An online time-offset state is indicated by this diagnostic." if qualifying else "None of the six offsets produced the declared fivefold reduction in kinetic variance. This offset range provides no trigger for an online time-offset state."))
    add("#### Zero-offset dynamics")
    add('The zero-offset D2 log contains 3,247 solves. Differencing cumulative kinetic energy gives the per-window energy in nominal units. Dividing by the scale used at that solve recovers the squared norm of its nine-component whitened residuals across all active IMU edges. For each of the 3,245 nonempty windows, raw gyro and accelerometer vector magnitudes were averaged over those same edge intervals, time-weighted using D2’s left-held samples. There were one or two active edges per window. In 2,540 windows all edges departed together; comparing against their independently saved residuals gave a maximum absolute energy difference of '+f'{d5["retirement_check_max_abs_energy_delta"]:.2g}.')
    add(table(["Window motion variable","Pearson r, total energy","Spearman ρ, total energy","Pearson r, energy per residual row","Low / high quartile √(Σ nominal energy / Σ redundancy)"],
              [[name,f'{d5["motion_correlations"][k]["whitened_energy"]["pearson"]:.3f}',f'{d5["motion_correlations"][k]["whitened_energy"]["spearman"]:.3f}',
                f'{d5["motion_correlations"][k]["whitened_energy_per_row"]["pearson"]:.3f}',
                " / ".join(f'{d5["motion_quartiles"][k]["bins"][i]["density_multiplier"]:.1f}×' for i in (0,3))]
               for k,name in (("gyro","Gyro magnitude (rad/s)"),("acc","Raw accelerometer magnitude (m/s²)"),("abs_acc_minus_g","Absolute deviation of acceleration magnitude from g (m/s²)"))]))
    add('Including all 15 IMU residual rows gave the same correlations to three decimals. Bias-walk residuals contributed only 1.05 × 10⁻¹¹ of the summed currently whitened IMU energy.')
    samples=d5["scale_samples"]
    add(table(["Time from first knot (s)"]+[f'{r["time_s"]:.2f}' for r in samples],
              [["Cumulative s_kin"]+[f'{r["s_kin"]:.1f}' for r in samples]]))
    add('The kinetic variance reached 4,858 at 1.899 s, before the first camera at 1.941 s. Its density multiplier was about 77× at 10 s. Across successive quarters of the solve log, the independently pooled multipliers were '+", ".join(f'{r["sqrt_s_kin"]:.1f}×' for r in d5["successive_quarters"])+'. Faster rotation was weakly associated with higher residual energy, yet the slowest angular-rate quartile still required 67.7×. The highest-rate quartile supplied 27.9% of nominal energy. Inflation was widespread across this route. Raw acceleration includes gravity, and magnitude averaging can hide vibration frequencies and direction changes. These overlapping-window associations cannot identify a physical noise-density error or exclude other timing effects.')
    add('![Cumulative kinetic variance versus time](round2/D5_dt0_scale.png)')
    add('The complete solve-by-solve scale, energy, redundancy and raw-motion trace is in [D5 zero-offset windows](round2/D5_dt0_windows.csv).')
    add("### D6 · Hilti archived map regression")
    last_hilti=json.loads((D2/"hilti_f6_run1_A8_0r.windows.jsonl").read_text().splitlines()[-1])
    hilti["final_s_used"]=last_hilti["used"]
    h=hilti["models"]
    ts=[]
    for name,r in h.items():
        ts.append([name,*metric_cells(dict(r,final_s=r["final_scales"]),(2,)),f'{r["map"]["sim3_scale"]:.4f}',f'{r["map"]["sim3_ate_m"]:.4f}'])
    add(table(["Archived run",*METRICS,"Map Sim(3) scale","Map Sim(3) ATE (m)"],ts))
    add('Only visual pose and IMU observations were active. v2 used fixed unit variance ratios. D2’s update at frame 2 (0.67 s) set s_kin to 73.0, s_bias to 0.0152, and s_vis to 0.00871. By frame 8 (2.67 s) they were 296.7, 0.0135, and 0.0361. Each update applies to the next solve. At the end, nominal kinetic precision was about 1/204 of v2, visual precision 14.3×, and bias-walk precision 125×. The final solve actually used 204.363 / 0.008008 / 0.070164 for kin / bias / vis, giving a nominal visual-to-kinetic precision ratio 2,913× its v2 value before robust weighting. The final learned ratio was 2,918×. The bias component had only 0.031 cumulative redundancy.')
    add(table(["Map frames","Exposure time (s)","Rigid-aligned RMSE, v2 / D2 (m)","First-pose-aligned RMSE, v2 / D2 (m)","Share of excess rigid squared error"],
              [[f'{b["first"]}–{b["last"]}',f'{b["start_s"]:.1f}–{b["end_s"]:.1f}',
                f'{b["v2_rigid_rmse_m"]:.3f} / {b["D2_rigid_rmse_m"]:.3f}',f'{b["v2_first_pose_rmse_m"]:.3f} / {b["D2_first_pose_rmse_m"]:.3f}',
                f'{100*b["excess_sse_fraction"]:.1f}%'] for b in hilti["bands"]]))
    add('Each rigid alignment was fitted once over the full run. It shows excess squared error in every quarter. Anchoring both maps at their first poses localizes the drift. By frame 32 (10.7 s) error was 0.527 m in D2 versus 0.326 m in v2. The gap narrowed at frame 109 (36.4 s, 0.908 / 0.895 m) and widened again at frame 164 (54.7 s, 1.819 / 1.217 m). Map poses are labeled by exposure and finalized after the lag. The CSV includes release times.')
    add('D2’s estimated trajectory needed a larger global scale correction, 1.0862 versus 1.0459. Allowing scale in the final alignment removes 65.7% of the excess mean squared error between the runs. A residual shape error remains, and angular map RPE10 improved from 2.491° to 1.582° while translational RPE10 worsened. Together these observations are consistent with weaker metric anchoring as the estimator shifted toward visual pose. All VCE components changed together; these archived runs cannot isolate one group as causal.')
    add('![Hilti variance trajectories and first-pose-aligned map errors](round2/D6_hilti_scales_errors.png)')
    add('All 219 frames are available in the [Hilti scale and position-error trace](round2/D6_hilti_frames.csv).')
    add("### Pre-declared interpretation")
    add(load(FIRST/"diag2_report.json")["predeclared_interpretation"])
    add("The case outcomes and threshold decisions above use the declared settings once each. These are results from one OQ01 route and one archived Hilti route. Numerical identity establishes reproduction of D2 on the 8-ring control. It does not establish generalization to other routes.")
    add(f'Both rounds verified all {check["after_files"]} protected files. The first-round stop record and its original output manifest are preserved in round1_record/. The JSON gives unrounded scores, all four VCE ratios, independent rescoring differences and paired-trajectory checks.')
    data=dict(status="completed",control=control,cases=result,branches=branches,D5_dt0_dynamics=d5,D6_hilti=hilti,
              integrity=check,intervention_replays=22,max_concurrent_estimator_workers=7,
              timestamp_convention="IMU timestamp plus signed offset in milliseconds",
              metrics="live/map SE(3)-aligned ATE and 10 m first-crossing RPE. Scales are variance ratios.")
    original=load(FIRST/"diag2_report.json")
    write_json(OUT/"diag2_report.json",{**original,TITLE:data,"latest_round":TITLE,"latest_status":data["status"]})
    tmp=OUT/"diag2_summary.partial.md"
    tmp.write_text((FIRST/"diag2_summary.md").read_text().rstrip()+"\n\n"+"\n\n".join(heads)+"\n")
    tmp.replace(OUT/"diag2_summary.md")
    manifest=OUT/"outputs.sha256"
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and p!=manifest)
    tmp=OUT/"outputs.partial.sha256"
    tmp.write_text("".join(f"{checksum(p)}  {p.relative_to(OUT)}\n" for p in paths))
    tmp.replace(manifest)


if __name__=="__main__":
    report()
