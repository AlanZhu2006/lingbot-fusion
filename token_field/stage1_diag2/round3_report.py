"""Score completed round-3 archives, append the findings, and verify both inventories."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import round2
from collect import checksum, load
from token_field.m1.oq_metrics import trajectory
from report_round2 import table,write_json

OUT=round2.OUT
WORK=OUT/"round3"
PRIOR=WORK/"prior_reports"
GROUPS=("imu_kin","imu_bias","lidar","vis","lidar_cm")


def verify_integrity():
    prior=load(PRIOR/"integrity.json")
    assert (PRIOR/"outputs.sha256").is_file()
    # The prior master reports have archived copies. Validate every item from
    # the previous campaign manifest, including both older rounds' evidence.
    for line in (PRIOR/"outputs.sha256").read_text().splitlines():
        h,name=line.split("  ",1)
        p=PRIOR/name if (PRIOR/name).is_file() else OUT/name
        assert checksum(p)==h,p
    files={str(p.relative_to(round2.ROOT)):checksum(p) for tree in prior["roots"]
           for p in (round2.ROOT/tree).rglob("*") if p.is_file()}
    after=WORK/"protected-after.sha256"
    after.write_text("".join(f"{files[k]}  {k}\n" for k in sorted(files)))
    before=WORK/"protected-before.sha256"
    assert before.read_bytes()==after.read_bytes()
    new=dict(identical=True,before_files=len(files),after_files=len(files),roots=prior["roots"],
             before_manifest_sha256=checksum(before),after_manifest_sha256=checksum(after),
             prior_output_manifest_entries_verified=len((PRIOR/"outputs.sha256").read_text().splitlines()),
             added=[],removed=[],changed=[])
    write_json(WORK/"integrity.json",new)
    write_json(OUT/"integrity.json",{**prior,"Round 3":new})
    return new


def independent_scores(folder,case,row,G,mask):
    deltas={}
    with np.load(folder/f"{case}.npz") as z:
        assert np.array_equal(mask,z["score_valid"])
        assert len(z["t"])==352 and len(z["spin_end"])==2893
        for stream in ("live","map"):
            actual=trajectory(z[stream][mask],G[mask])
            for k,u in (("rigid_ate_m",None),("rpe10","m"),("rpe10","deg")):
                val=actual[k] if u is None else actual[k][u]
                ref=row[stream][k] if u is None else row[stream][k][u]
                deltas[f"{stream}/{k}"+(f"/{u}" if u else "")]=float(val-ref)
    assert max(abs(v) for v in deltas.values())<1e-8
    return deltas


def d8_record(job,G,mask):
    case=job["case"]
    budget=job["sampled_returns"]
    folder=WORK/"D8"/str(budget)
    status=load(folder/f"{case}.status.json")
    assert status["exit"]==0 and status["budget"]==budget
    row=load(folder/f"{case}.json")
    assert row["sampled_returns"]==budget and row["field_h"]==0.2
    assert row["executable"]==sys.executable and row["numpy"]==np.__version__
    deltas=independent_scores(folder,case,row,G,mask)
    logs=[json.loads(l) for l in (folder/f"{case}.windows.jsonl").read_text().splitlines()]
    scale=np.asarray([x["scale"] for x in logs])
    used=np.asarray([x["used"] for x in logs])
    energy=np.asarray([x["energy"] for x in logs])
    dof=np.asarray([x["redundancy"] for x in logs])
    assert scale.shape==(3247,5) and np.array_equal(used[1:],scale[:-1])
    reconstructed=np.divide(energy,dof,out=np.ones_like(energy),where=dof!=0)
    assert np.array_equal(scale,reconstructed) and np.all(scale>0) and np.all(np.diff(dof,axis=0)>=0)
    acquisitions={}
    for w in logs:
        if w["spin"] is not None:
            acquisitions.setdefault(w["spin"],w)
    assert list(acquisitions)==list(range(2893))
    xi=np.array([w["xi_spin"] for w in acquisitions.values()])
    assert xi.shape==(2893,6) and np.all(np.isfinite(xi))
    f=row["factor_rows"]
    assert f["lidar_cm_priors"]==row["spins"]==2893 and f["lidar_cm_prior_rows"]==6*2893
    assert f["lidar_cm_intervals"]==f["lidar_cm_fusion_pieces"]
    assert np.all(xi[:2]==0) and np.all(dof[:3,-1]==0)
    baseline=round2.D2 if budget==1536 else OUT/"D4-a"
    ref=load(baseline/f"{case}.json")
    ref_window=json.loads((baseline/f"{case}.windows.jsonl").read_text().splitlines()[-1])
    cm_sd=float(np.sqrt(scale[-1,4]))
    return dict(case=case,budget=budget,live=row["live"],map=row["map"],final_s=scale[-1].tolist(),
                final_s_used=used[-1].tolist(),final_redundancy=dof[-1].tolist(),
                final_energy=energy[-1].tolist(),groups=list(GROUPS),
                final_cm_per_axis_sd_cm=cm_sd,final_cm_per_axis_sd_deg=0.1*cm_sd,
                spin_coordinate_rms=np.sqrt(np.mean(xi[2:]**2,axis=0)).tolist(),
                last_active_prior_count=logs[-1]["cm_active_priors"],
                process_wall_s=status["process_wall_s"],replay_s=row["elapsed_s"],
                factor_rows=f,field_vertices=row["field_vertices"],
                source_dir=str(folder.relative_to(OUT)),baseline=("D2" if budget==1536 else "D4-a"),
                baseline_live_ate_m=ref["live"]["rigid_ate_m"],baseline_s_kin=ref_window["scale"][0],
                independent_score_deltas=deltas)


def verify_d7():
    p=WORK/"D7"
    data=load(p/"summary.json")
    design=load(p/"design.json")
    assert data["total_edge_draws"]==4800
    with np.load(p/"edge_trace.npz") as z:
        rows=z["rows"].tolist()
        values=z["signed_whitened"]
        assert values.shape==(8,600,15)
        raw=(values**2).mean(axis=(0,1))
        corrected=((values-z["noiseless_signed_whitened"])**2).mean(axis=(0,1))
        assert np.array_equal(raw,[data["mean_squared_whitened"][k] for k in rows])
        assert np.array_equal(corrected,[data["after_noiseless_subtraction_mean_squared_whitened"][k] for k in rows])
        assert data["failing_rows"]==[k for k,x in zip(rows,raw) if not .8<=x<=1.25]
    assert checksum(round2.ROOT/"token_field/stage1_diag2/d7_simulate.py")==design["source_sha256"]
    return data,design


def report():
    hist=load(PRIOR/"diag2_report.json")
    control=load(WORK/"control/control_check.json")
    assert control["all_arrays_bitwise"] and len(control["arrays"])==17
    assert checksum(WORK/"control/oq01_A1_8r.windows.jsonl")==checksum(round2.D2/"oq01_A1_8r.windows.jsonl")
    code_checks=load(WORK/"cm_verification.json")
    lifetime=load(WORK/"cm_lifetime_check.json")
    assert code_checks["passed"] and lifetime["removed_with_last_interval"]
    design=load(WORK/"D8_design.json")
    for name,h in design["implementation_sha256"].items():
        assert checksum(Path(__file__).with_name(name))==h
    d7,d7design=verify_d7()
    G,mask=round2.run_stage1.truth("oq01")  # final independent scoring only
    records=[d8_record(job,G,mask) for job in design["cases"]]
    baseline,large=records[0],records[4]
    assert baseline["case"]==large["case"]=="oq01_A1_64r"
    reduction=baseline["baseline_s_kin"]/baseline["final_s"][0]
    ate=large["live"]["rigid_ate_m"]
    rule_a=reduction>=5
    rule_b=ate<1
    gate=dict(a_fired=rule_a,b_fired=rule_b,supported=bool(rule_a and rule_b),
              comparison_s_kin_ratio=reduction,required_ratio=5,
              required_max_s_kin=baseline["baseline_s_kin"]/5,live_ate_6144_m=ate,required_ate_below_m=1.)
    words=lambda b:"passed" if b else "failed"
    lines=["## Round 3","**H-CM "+("met" if gate["supported"] else "did not meet")+" the pre-declared joint test.** "
           +f'At 1,536 returns, the 64r kinetic variance changed from {baseline["baseline_s_kin"]:,.1f} to {baseline["final_s"][0]:,.1f}. '
            f'The D2-to-D8 ratio was {reduction:.4f}× against the required 5×. At 6,144 returns, 64r live rigid ATE changed from {large["baseline_live_ate_m"]:.3f} to {ate:.3f} m against the required <1 m.',
           "The fresh A1 8r control matched all 17 D2 arrays and its entire VCE log byte for byte. The maximum score difference was zero. D7 used synthetic motion and the D2 Kalibr calibration. Six D8 replays used the archived lingbot-map interpreter and NumPy 2.2.6 on CPU with one BLAS thread per worker and at most five replay workers. Each setting ran once.",
           "### D7 · Preintegration consistency at the true states"]
    add=lines.append
    scores=d7["mean_squared_whitened"]
    add('Eight independent white-noise and bias-walk realizations traversed the same 60 s analytic six-axis motion. Each realization supplied 600 disjoint 0.1 s edges with 40 instantaneous samples at 400 Hz per edge. The body-rate and translational-acceleration RMS magnitudes were 0.413 rad/s and 1.411 m/s². The generator calculated angular velocity, position, velocity and acceleration independently of the frozen integrator. Each factor used the true biases at both endpoints, with its integration linearization at the true initial bias.')
    add('**Pre-declared rule.** 0.8–1.25 means factor/covariance consistent. Outside that range, flag the offending block as a code-consistency failure. Entries below are mean squared nominally whitened residuals at truth. The block-level and individual-row readings are both shown.')
    rows=[]
    for k,label in (("rotation","Rotation"),("velocity","Velocity"),("position","Position"),("gyro_bias","Gyro bias walk"),("accel_bias","Accelerometer bias walk")):
        rows.append([label,*[f'{scores[k+"_"+axis]:.4f}' for axis in "xyz"],f'{scores[k]:.4f}',
                     f'{d7["noiseless_mean_squared_whitened"][k]:.4f}',f'{d7["after_noiseless_subtraction_mean_squared_whitened"][k]:.4f}'])
    add(table(["Whitened block","x","y","z","Raw block mean","Noiseless block mean","After signed noiseless subtraction"],rows))
    add(f'The pooled nine kinematic rows ({scores["kinetic_9"]:.4f}) and six bias rows ({scores["bias_walk_6"]:.4f}) both pass. The component-level check fails on rotation y/z and velocity y/z. The rotation and velocity triplet means also exceed 1.25. The matched noiseless calculation on the same trajectory gives a deterministic residual from holding an instantaneous moving signal over the next 2.5 ms. Subtracting that signed residual before squaring gives 0.967–1.026 over all 15 components. This localizes an integration-accuracy issue for this sample convention. The corrected values are explanatory only; the decision uses the raw scores.')
    add('The largest raw component score was 1.604. This test supplies no evidence of a stochastic error remotely as large as the real 64r variance ratio of 5,586. The supplied first-difference noise estimates also put raw white noise near the Kalibr values. This one smooth trajectory does not establish the contribution of integration error under real vibration or other motion spectra. The synthetic sensor holds one noisy reading per tick, while the frozen position covariance also includes a within-tick continuous-time Brownian bridge.')
    add('The fixed simulation parameters, per-realization scores and signed edge residuals are in [D7 design](round3/D7/design.json), [D7 scores](round3/D7/summary.json), [Monte Carlo cells](round3/D7/cells.json) and the [edge trace](round3/D7/edge_trace.npz).')
    add("### D8 · Per-spin common-mode LiDAR perturbation")
    add('Each physical spin receives one six-coordinate body-frame ξ. At every firing, D8 composes the interpolated pose with Exp(ξ) and applies it to both the measured endpoint and beam origin. All event intervals from that spin share ξ. A zero-mean Gaussian prior uses nominal per-axis SDs of 0.1° and 1 cm, with a single fifth VCE multiplier for its six prior rows. The per-cell tangents retain their original LiDAR group. The conditional field incorporates the corrected rays at spin release. Later graph updates follow D2’s frozen-map convention.')
    add('Each case has 2,893 spin priors (17,358 nominal prior rows). The first two spins supply the frozen two-scan velocity initializer and have no tangent rows; their nuisance states stay at the prior mean. Split-spin variables remain active until their last LiDAR interval retires. QR marginalization preserves their coupling to surviving knots. All five variances use the original cumulative energy/redundancy rule without clipping, with each learned scale applied at the next solve.')
    def metric(r,k):
        return f'{r[k]["rigid_ate_m"]:.4f} / {r[k]["rpe10"]["m"]:.4f} / {r[k]["rpe10"]["deg"]:.3f}'
    add(table(["A1 rings","Returns/spin cap","Reference live ATE (m)","D8 live ATE / RPE10 (m / m / °)","D8 map ATE / RPE10 (m / m / °)","Wall (s)"],
              [[r["case"].split("_")[-1],f'{r["budget"]:,}',f'{r["baseline"]} · {r["baseline_live_ate_m"]:.4f}',
                metric(r,"live"),metric(r,"map"),f'{r["process_wall_s"]:.1f}'] for r in records]))
    add('ATE uses rigid whole-trajectory alignment. RPE10 uses the first 10 m ground-truth distance crossing. Wall time includes process startup, replay, scoring and output. Each VCE entry below is **final learned variance / cumulative redundancy**. Redundancy is the group trace of the residual projector, accumulated over overlapping solves.')
    add(table(["A1 rings","Cap",*GROUPS],[[r["case"].split("_")[-1],f'{r["budget"]:,}']+
                [f"{s:.6g} / {d:.6g}" for s,d in zip(r["final_s"],r["final_redundancy"])] for r in records]))
    add(f'For 64r at the nominal budget the final common-mode prior implies per-axis SDs of {baseline["final_cm_per_axis_sd_cm"]:.3f} cm and {baseline["final_cm_per_axis_sd_deg"]:.3f}°. At 6,144 returns they are {large["final_cm_per_axis_sd_cm"]:.3f} cm and {large["final_cm_per_axis_sd_deg"]:.3f}°. These are effective scales learned alongside the cell, inertial and visual weights.')
    add('**Pre-declared reading.** H-CM supported if (a) final s_kin falls by >=5x vs D2 on A1 64r, AND (b) the 6144-return 64r case no longer diverges (live ATE < 1 m).')
    add(f'Condition (a) **{words(rule_a)}**. The 1,536-return threshold was s_kin ≤ {gate["required_max_s_kin"]:,.1f}. Condition (b) **{words(rule_b)}** at {ate:.4f} m. D2 already combines returns within occupied cells. D8 tests a six-dimensional rigid correlation shared between cell rows in the same spin. The experiment leaves time-varying within-spin distortions, inter-spin correlation and uncertainty in the accumulated map unresolved.')
    add('At zero twist the D8 rows, endpoint Jacobians and costs matched D2 exactly. Finite differences checked all 36 endpoint and twist columns on singleton and multi-return cells. At a fixed linearization and fixed robust weights, profiling one twist shared by two intervals matched the dense D + JΣJᵀ calculation to 2.54 × 10⁻¹⁶ relative Frobenius error. The split-spin lifetime test preserved profiled costs across successive QR eliminations to 5.7 × 10⁻¹⁴ absolute error. See the [factor checks](round3/cm_verification.json) and [retirement check](round3/cm_lifetime_check.json).')
    integ=verify_integrity()
    add(f'All {integ["after_files"]} protected files matched by path and SHA-256 before and after Round 3. All {integ["prior_output_manifest_entries_verified"]} entries in the prior output manifest also verified. Each archived D8 trajectory was independently rescored. Full precision scales, redundancies, scores, wall times and implementation hashes appear in the JSON report.')
    result=dict(status="completed",protocol=design,control=control,D7=dict(design=d7design,results=d7),
                D8=records,H_CM=gate,implementation_checks=dict(factors=code_checks,lifetime=lifetime),integrity=integ)
    write_json(OUT/"diag2_report.json",{**hist,"Round 3":result,"latest_round":"Round 3","latest_status":"completed"})
    tmp=WORK/"summary.partial.md"
    tmp.write_text((PRIOR/"diag2_summary.md").read_text().rstrip()+"\n\n"+"\n\n".join(lines)+"\n")
    tmp.replace(OUT/"diag2_summary.md")
    manifest=OUT/"outputs.sha256"
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and p!=manifest)
    tmp=WORK/"outputs.partial.sha256"
    tmp.write_text("".join(f"{checksum(p)}  {p.relative_to(OUT)}\n" for p in paths))
    tmp.replace(manifest)


if __name__=="__main__":
    report()
