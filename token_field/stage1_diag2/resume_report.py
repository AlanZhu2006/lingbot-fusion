"""Publish the completed, memory-supervised Round 3 after independent checks."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round3_report import (
    GROUPS, OUT, PRIOR, WORK, checksum, d8_record, load, round2, table,
    verify_d7, verify_integrity, write_json
)
from resume_domain import check as check_field_domain
from resume_d7 import angular_state, translation


def verify_resume(job):
    case, budget = job["case"],str(job["sampled_returns"])
    folder = WORK/"D8"/budget
    partial = WORK/"partial"/budget/f"{case}.windows.jsonl"
    full = folder/f"{case}.windows.jsonl"
    old = partial.read_bytes()
    with full.open("rb") as stream:
        assert stream.read(len(old))==old, (case,budget,"archived prefix differs")
    status = load(folder/f"{case}.status.json")
    assert status["exit"]==0 and status["guard"] is None
    assert status["max_sampled_worker_plus_supervisor_rss_bytes"] < 45e9
    assert status["launch_available_bytes"] >= 46e9
    return dict(**status,complete_windows=sum(1 for _ in full.open("rb")),
                archived_prefix_complete_lines=old.count(b"\n"),archived_prefix_bytes=len(old),
                prefix_bitwise_identical=True)

def report():
    prior = load(PRIOR/"diag2_report.json")
    protocol,control = map(load,(WORK/"D8_design.json",WORK/"control/control_check.json"))
    assert control["all_arrays_bitwise"] and len(control["arrays"])==17 and control["max_abs_ate_rpe_delta_m"]==0
    assert checksum(WORK/"control/oq01_A1_8r.windows.jsonl")==checksum(round2.D2/"oq01_A1_8r.windows.jsonl")
    for name,h in protocol["implementation_sha256"].items():
        assert checksum(Path(__file__).with_name(name))==h
    partial_inventory = load(WORK/"partial/inventory.json")
    for original,p in partial_inventory.items():
        dest=WORK/"partial"/Path(original).relative_to("D8")
        assert checksum(dest)==p["sha256"] and dest.stat().st_size==p["bytes"]
    status = [verify_resume(job) for job in protocol["cases"]]
    assert all(row["complete_windows"]==3247 for row in status)
    factors,lifetime,storage = [load(WORK/f) for f in (
        "cm_verification.json","cm_lifetime_check.json","storage_check.json")]
    assert factors["passed"] and lifetime["removed_with_last_interval"] and storage["passed"]
    range_check = load(WORK/"storage_range_check.json")
    assert range_check["passed"]
    d7,design = verify_d7()
    diagnosis = load(WORK/"resume_d7_diagnosis.json")
    ticks = np.arange(design["duration_s"]*design["sample_rate_hz"])/design["sample_rate_hz"]
    _,omega = angular_state(design,ticks)
    _,accel = translation(design,ticks)
    motion = dict(angular_rate_rms_rad_s=float(np.sqrt(np.mean(np.sum(omega**2,axis=1)))),
                  translation_acceleration_rms_m_s2=float(np.sqrt(np.mean(np.sum(accel**2,axis=1)))))
    for name,h in diagnosis["saved_files_sha256"].items():
        assert checksum(WORK/"D7"/name)==h
    G,mask = round2.run_stage1.truth("oq01")
    records = [d8_record(job,G,mask) for job in protocol["cases"]]
    for rec,resource in zip(records,status,strict=True):
        rec["resume"] = resource
        rec["map_key_domain"] = check_field_domain(WORK/"D8"/str(rec["budget"])/(rec["case"]+".npz"))
    base,large = records[0],records[4]
    assert base["case"]==large["case"]=="oq01_A1_64r"
    ratio = base["baseline_s_kin"]/base["final_s"][0]
    ate = large["live"]["rigid_ate_m"]
    passed = (ratio>=5,ate<1)
    gate = dict(a_fired=passed[0],b_fired=passed[1],supported=all(passed),
                comparison_s_kin_ratio=ratio,required_ratio=5,required_max_s_kin=base["baseline_s_kin"]/5,
                live_ate_6144_m=ate,required_ate_below_m=1.)
    assert (WORK/"resume-before.sha256").read_bytes()==(WORK/"protected-before.sha256").read_bytes()
    integrity = verify_integrity()
    assert checksum(WORK/"resume-before.sha256")==checksum(WORK/"protected-after.sha256")
    integrity.update(resume_before_manifest_sha256=checksum(WORK/"resume-before.sha256"),
                     d7_saved_files_verified=len(diagnosis["saved_files_sha256"]),
                     preserved_interrupted_files_verified=len(partial_inventory),
                     resumed_window_prefixes_bitwise_verified=len(status))
    write_json(WORK/"integrity.json",integrity)
    write_json(OUT/"integrity.json",{**load(PRIOR/"integrity.json"),"Round 3":integrity})
    names=("resume_worker.py","resume_dispatch.py","resume_storage.py","resume_d7.py","resume_domain.py","resume_report.py")
    preflight = WORK/"partial/resume_preflight/1536"
    preflight_record = load(preflight/"oq01_A1_16r.status.json")
    assert preflight_record["exit"]==1 and "TypeError" in (preflight/"oq01_A1_16r.log").read_text()
    resume = dict(replay_workers_concurrent=1,thread_limits={"OMP":1,"OPENBLAS":1,"MKL":1},
                  cpu_only=True,restarts=6,completed_replays=6,original_partial_inventory="round3/partial/inventory.json",
                  diagnostic_preflight_failure=dict(**preflight_record,replay_started=False,source="round3/partial/resume_preflight/1536"),
                  source_sha256={n:checksum(Path(__file__).with_name(n)) for n in names},
                  statuses=status,storage_check=storage,storage_range_check=range_check)
    result = dict(status="completed",protocol=protocol,control=control,D7=dict(design=design,results=d7,diagnosis=diagnosis,motion=motion),
                  D8=records,H_CM=gate,implementation_checks=dict(factors=factors,lifetime=lifetime),
                  resume=resume,integrity=integrity)
    sentences = ["## Round 3",f"**H-CM {'met' if all(passed) else 'did not meet'} the pre-declared joint test.** "
        f"At 64 rings and 1,536 returns, kinetic variance changed from {base['baseline_s_kin']:,.1f} to {base['final_s'][0]:,.1f}, a D2/D8 ratio of {ratio:.4f}×. "
        f"At 6,144 returns, the 64-ring live rigid ATE was {ate:,.3f} m, compared with {large['baseline_live_ate_m']:,.3f} m for D4-a.",
        "### D7 · Synthetic IMU factor at the true states",
        f"The four saved D7 artifacts contain eight independent noise realizations of the same 60 s analytic motion. Its angular-rate RMS magnitude is {motion['angular_rate_rms_rad_s']:.3f} rad/s and its translational-acceleration RMS magnitude is {motion['translation_acceleration_rms_m_s2']:.3f} m/s². Each realization has 600 disjoint 0.1 s edges and 40 instantaneous 400 Hz samples per edge. Verification recomputed every replicate table and all 15 raw and centered component means from the signed trace. D7 used the archived Kalibr densities, true endpoint biases and true velocities. The simulation ran once in the original session.",
        "**Pre-declared range.** A mean whitened χ² per component of 0.8–1.25 is consistent. The raw statistic determines the decision. The last column subtracts the signed noiseless error on each edge before squaring and serves only to diagnose the result."]
    score=d7["mean_squared_whitened"]
    centered=d7["after_noiseless_subtraction_mean_squared_whitened"]
    triplets=(("rotation","Rotation"),("velocity","Velocity"),("position","Position"),
              ("gyro_bias","Gyro bias"),("accel_bias","Accel bias"))
    sentences.append(table(["Block","x","y","z","Raw mean","Reading","After noiseless subtraction"],[
        [label,*[f'{score[k+"_"+a]:.4f}' for a in "xyz"],f"{score[k]:.4f}",
         "pass" if d7["within_range"][k] else "**fail**",f"{centered[k]:.4f}"] for k,label in triplets]))
    sentences.append(f"The pooled kinetic and bias-walk means pass at {score['kinetic_9']:.4f} and {score['bias_walk_6']:.4f}. Rotation and velocity fail as triplets, with y and z above range in both. The saved noiseless trace has mean-square errors of 0.5605 on rotation z and 0.4215 on velocity y. Subtracting that signed trace gives 0.9748 and 0.9885 respectively. All 15 centered component means lie between 0.9665 and 1.0263.")
    err=diagnosis["axes"]
    sentences.append(f"The generator samples the exact instantaneous angular rate and specific force of a smooth trajectory. The frozen integrator holds those values and the starting attitude over each 2.5 ms slice. An independent first-order calculation predicts the resulting rotation and velocity integration errors from the analytic motion alone. Across the 600 edges, the correlations with the archived noiseless residuals are {err['rotation_z']['predicted_vs_noiseless_correlation']:.8f} for rotation z and {err['velocity_y']['predicted_vs_noiseless_correlation']:.8f} for velocity y. The relative RMS differences between prediction and saved noiseless residuals are {100*err['rotation_z']['predicted_vs_noiseless_normalized_rms']:.2f}% and {100*err['velocity_y']['predicted_vs_noiseless_normalized_rms']:.2f}%.")
    sentences.append("This identifies deterministic left-endpoint integration error as the source of the D7 excess on this motion. The factor’s state Jacobians do not enter its residual evaluation at truth, and the bias correction uses a zero bias difference. The covariance transports existing rotation noise with the incremental rotation and injects gyro noise using the SO(3) right Jacobian. At this motion’s peak nominal per-tick angle, that Jacobian changes transverse gyro-noise power by less than 2 × 10⁻⁷. The 15 centered marginal powers leave possible errors in cross-covariances and other motion regimes unresolved. The synthetic position samples also omit the frozen covariance’s within-tick Brownian bridge.")
    sentences.append("The Lead Planner’s raw OQ01 first-difference densities are [0.00109, 0.00118, 0.00233] for acceleration and [0.00025, 0.00024, 0.00060] for gyro. Their scale agrees with the Kalibr white densities. D7’s largest raw component mean is 1.604, far below the OQ01 kinetic variance inflation. The evidence localizes the synthetic failure and leaves the real-data inflation unexplained. [Saved trace and simulation design](round3/D7/) · [Analytic diagnosis](round3/resume_d7_diagnosis.json)")
    sentences.extend(["### D8 · Per-spin common-mode LiDAR perturbation",
        "Every physical spin has one six-dimensional twist in body coordinates shared by its firing intervals. The pose exponential changes each ray’s endpoint and origin in the LiDAR factor and when inserting the spin into the map. The first two spins use D2’s frozen velocity initializer and have prior-only twists. Each replay contains 2,893 independent spin priors, 17,358 prior rows and 3,247 solver updates. The fifth VCE group estimates one multiplier for the prior with nominal per-axis SDs of 1 cm and 0.1°. A split spin retires with its last contributing interval. All five groups use D2’s cumulative energy divided by cumulative redundancy, with the new variance applied to the next solve.",
        "ATE uses rigid alignment. RPE10 is reported at the first 10 m GT distance crossing. GT was used for final scoring. The reference is D2 at 1,536 returns and D4-a at 6,144. Wall time includes process initialization, replay and scoring. GB is decimal."])
    def metric(r,stream):
        s=r[stream]
        return f"{s['rigid_ate_m']:,.4f} / {s['rpe10']['m']:,.4f} / {s['rpe10']['deg']:.3f}"
    sentences.append(table(["A1 rings","Returns cap","Ref. live ATE (m)","D8 live ATE / RPE10 (m / m / °)",
                            "D8 map ATE / RPE10 (m / m / °)","Wall (s)","Worker RSS peak (GB)"],
        [[r["case"].split("_")[-1],r["budget"],f'{r["baseline_live_ate_m"]:.4f}',metric(r,"live"),metric(r,"map"),
          f'{r["process_wall_s"]:.1f}',f'{r["resume"]["worker_peak_rss_bytes"]/1e9:.2f}'] for r in records]))
    sentences.append("Each entry below gives the final learned variance multiplier / cumulative redundancy. The redundancy is the group trace of the residual projector summed over overlapping solves.")
    sentences.append(table(["A1 rings","Returns cap",*GROUPS],[[r["case"].split("_")[-1],r["budget"],
        *[f"{s:.6g} / {v:.6g}" for s,v in zip(r["final_s"],r["final_redundancy"])]] for r in records]))
    def verdict(x):
        return "passed" if x else "failed"
    sentences.append("**Pre-declared reading.** H-CM supported if (a) final s_kin falls by >=5x vs D2 on A1 64r, AND (b) the 6144-return 64r case no longer diverges (live ATE < 1 m).")
    sentences.append(f"Condition (a) **{verdict(passed[0])}** against s_kin ≤ {gate['required_max_s_kin']:,.2f}. Condition (b) **{verdict(passed[1])}** at {ate:,.4f} m. The learned per-axis common-mode prior SDs on 64 rings were {base['final_cm_per_axis_sd_cm']:.3f} cm / {base['final_cm_per_axis_sd_deg']:.3f}° at 1,536 and {large['final_cm_per_axis_sd_cm']:.3f} cm / {large['final_cm_per_axis_sd_deg']:.3f}° at 6,144. This test addresses rigid correlation across cell measurements in a spin. Within-spin distortion, inter-spin correlations and uncertainty in the accumulated field remain open.")
    sentences.append(f"The 64-ring nominal-budget bias-walk group accumulated only {base['final_redundancy'][1]:.3g} redundancy. Its final variance ratio therefore has very little independent residual information behind it.")
    crossed=[r for r in records if r["map_key_domain"]["num_spin_origins_outside"]]
    if crossed:
        crossings=", ".join(f"{r['case'].split('_')[-1]}/{r['budget']} at {r['map_key_domain']['first_outside_elapsed_s']:.1f} s" for r in crossed)
        sentences.append(f"The frozen map key has a documented per-axis range of approximately ±104.86 km at 0.20 m spacing. After severe drift, spin origins crossed this range on {crossings}, measured from the first spin end. Beyond that range, different locations can share a key. Late map associations and VCE scales in those cases require caution. The archived scores include the entire trajectory.")
    peak = max(r["max_sampled_worker_plus_supervisor_rss_bytes"] for r in status)/1e9
    prefix_count = sum(r["archived_prefix_complete_lines"] for r in status)
    sentences.append("### Resumption and integrity")
    sentences.append(f"The original parallel run exhausted memory before any case produced a final trajectory. All {len(partial_inventory)} interrupted artifacts were preserved. Each of the six cases restarted at spin zero and completed once in the lingbot-map environment with NumPy 2.2.6, CPU only and one BLAS thread. One replay ran at a time. Available memory was checked before every launch and the highest sampled combined worker/supervisor RSS was {peak:.2f} GB. All six replays match their original log prefixes byte for byte across {prefix_count:,} complete windows. [Preserved files](round3/partial/inventory.json) · [Launch and RSS records](round3/resume_dispatch.log)")
    sentences.append("A separate 16-ring launch stopped in the D7 analytic verification helper before the estimator opened its first window. The type error was corrected and the diagnosis was verified independently. The retained preflight log accounts for the extra process launch. [Preflight record](round3/partial/resume_preflight/1536/oq01_A1_16r.log)")
    sentences.append("The resume wrapper releases retired Python map snapshots. The high-budget replays store cold map slabs and their centroid accumulators losslessly on disk and pass the reachable tiles to the same native ray caster. The storage checks verify full slab bytes, anchors, old snapshot queries and ray roots against the in-memory implementation. They include eviction, reload and ray casting beyond the frozen field’s documented coordinate range. Zero-twist factor checks, finite differences, split-spin retirement and a fixed-weight marginal covariance comparison were also verified. [Storage check](round3/storage_check.json) · [Coordinate-range check](round3/storage_range_check.json) · [Factor checks](round3/cm_verification.json) · [Retirement check](round3/cm_lifetime_check.json)")
    sentences.append(f"The fresh control matched all 17 D2 arrays and its entire window log bit for bit. Independent rescoring verified every final D8 trajectory. All {integrity['after_files']} protected files matched across the original, resumed and final inventories. The {integrity['prior_output_manifest_entries_verified']} prior output manifest entries also verified. [Integrity record](integrity.json)")
    write_json(OUT/"diag2_report.json",{**prior,"Round 3":result,"latest_round":"Round 3","latest_status":"completed"})
    tmp=WORK/"summary.partial.md"
    tmp.write_text((PRIOR/"diag2_summary.md").read_text().rstrip()+"\n\n"+"\n\n".join(sentences)+"\n")
    tmp.replace(OUT/"diag2_summary.md")
    manifest=OUT/"outputs.sha256"
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and p!=manifest)
    assert not list(WORK.glob("slabs-*"))
    tmp=WORK/"outputs.partial.sha256"
    tmp.write_text("".join(f"{checksum(p)}  {p.relative_to(OUT)}\n" for p in paths))
    tmp.replace(manifest)
    print(json.dumps(dict(cases=len(records),windows=sum(s["complete_windows"] for s in status),
                          preserved_prefix_windows=prefix_count,peaks_GB=peak,gate=gate,
                          protected=integrity["after_files"],outputs=len(paths)), indent=2))

if __name__=="__main__":
    report()
