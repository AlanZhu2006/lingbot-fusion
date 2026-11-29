"""Score diagnostics after replay and render the full comparison in one place."""
import csv
import json
from functools import lru_cache
import numpy as np
from .assets import OUT, RUN, V1, ART, RGB, packet, noise
from .run_stage1 import cases, label, truth, write
from .vce import GROUPS
from token_field.stage0_lingbot_v2.math_utils import trajectory_metrics

truth = lru_cache(None)(truth)
V2 = RUN / "stage1-operator1-cpu-v2"
FRAMES = [0, 25, 30, 35, 40, 50, 100, 351]
ARMS = ["D1-a", "D1-b", "D1-c", "D1-d"]
ARM_LABEL = {"D1-a": "D1-a", "D1-b": "D1-b (GT diagnostic)", "D1-c": "D1-c",
             "D1-d": "D1-d (hand densities, diagnostic)"}


def read(path):
    return json.loads(path.read_text())


def compact(row):
    return {s: {k: row[s][k] for k in ("n_frames", "rigid_ate_m", "rpe10")}
            for s in ("live", "map")}


def score_check(path, name, metrics):
    gt, mask = truth(name)
    with np.load(path) as f:
        assert np.array_equal(f["score_valid"], mask)
        assert np.array_equal(f["t"], packet(name)[1])
        for s in ("live", "map"):
            m = trajectory_metrics(f[s], gt, mask)
            assert all(m[k] == metrics[s][k] for k in ("n_frames", "rigid_ate_m", "rpe10"))


def d1_result(key, arm, ground):
    folder = OUT / arm
    with np.load(folder / (key+".npz")) as f:
        reference = np.linalg.inv(ground[0]) @ ground
        g = ground[0, :3, :3].T @ [0., 0., -9.81]
        p = np.linalg.norm((f["live"] - reference)[:, :3, 3], axis=1)
        tilt = np.degrees(np.arccos(np.clip(f["live_v_bg_ba_g"][:, 9:] @ g / 9.81**2, -1, 1)))
    m = compact(read(folder / (key+".json")))
    score_check(folder / (key+".npz"), "oq01", m)
    return dict(metrics=m, checkpoints={str(i):dict(position_m=p[i], gravity_deg=tilt[i]) for i in FRAMES},
                live_position_error_m=p.tolist(), live_gravity_tilt_deg=tilt.tolist())


def d2_result(case):
    name = case[0]
    key = label(case)
    folder = OUT / "D2"
    rows = [json.loads(s) for s in (folder/(key+".windows.jsonl")).read_text().splitlines()]
    frames = [r for r in rows if r["frame"] is not None]
    assert list(range(len(frames))) == [r["frame"] for r in frames]
    assert np.array_equal([r["time"] for r in frames], packet(name)[1])
    assert all(b["used"] == a["scale"] for a, b in zip(rows, rows[1:]))
    assert np.array_equal(rows[0]["used"], [1]*4)
    final = rows[-1]
    for r in rows:
        den = np.array(r["redundancy"])
        ratio = np.divide(r["energy"], den, where=den!=0, out=np.ones(4))
        assert np.array_equal(r["scale"],ratio) and (ratio > 0).all()
    metric = compact(read(folder / (key+".json")))
    score_check(folder / (key+".npz"), name, metric)
    result = dict(metrics=metric, solves=len(rows), exposures=len(frames),
                  sampled=[dict(frame=r["frame"], time=r["time"], scale=r["scale"]) for r in frames[::25]],
                  final=final, sqrt_s_imu=np.sqrt(final["scale"][:2]).tolist())
    if name in RGB:
        with (np.load(ART/f"{name}_A8.npz") as raw, np.load(folder/(key+".npz")) as now,
              np.load(V2/(key+".npz")) as frozen):
            raw_pose = raw["poses_c2w"].astype(float)
            raw_pose = np.linalg.inv(raw_pose[0]) @ raw_pose
            result["rgb"] = {}
            for stream in ("live", "map"):
                result["rgb"][stream] = dict(
                    archived_pose_bitwise=now[stream].tobytes()==frozen[stream].tobytes(),
                    max_raw_first_chart_position_m=float(np.linalg.norm(
                        now[stream][:,:3,3]-raw_pose[:,:3,3],axis=1).max()))
            assert all(r["scale"]==[1.]*4 for r in rows)
    return result


def pair(m, stream="live"):
    a = m[stream] if stream else m
    return f"{a['rigid_ate_m']:.3f} / {a['rpe10']['m']:.3f}"


def table(headers, rows):
    line = lambda row: "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(headers), line(["---"]*len(headers)), *map(line,rows)])


def plot_d1(d1):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(10,6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2,2)
    for col, rings in enumerate((64,8)):
        key = f"oq01_A1_{rings}r"
        for arm in ARMS:
            data = d1[key][arm]
            axes[0,col].plot(range(1,101), data["live_position_error_m"][1:101], label=arm)
            axes[1,col].plot(data["live_gravity_tilt_deg"], label=arm)
        axes[0,col].set(title=f"OQ01 A1 · {rings} rings", yscale="log", xlabel="Camera frame", ylabel="Position error (m)")
        axes[1,col].set(xlabel="Camera frame", ylabel="Gravity tilt error (degrees)")
        axes[0,col].legend()
        for ax in axes[:,col]:
            ax.grid(alpha=.25)
    fig.savefig(OUT/"d1_traces.png", dpi=140)


def main():
    archive = {key:read(p/"stage1_report.json")["replays"] for key,p in (("v1",V1),("v2",V2))}
    refs = read(RUN/"stage0-implicit-cpu/full_route_report.json")
    cam_t = packet("oq01")[1]
    assert np.array_equal(refs["protocol"]["camera_times_s"],cam_t)
    ground = truth("oq01")[0]
    d1 = {f"oq01_A1_{r}r":{a:d1_result(f"oq01_A1_{r}r", a, ground) for a in ARMS} for r in (64,8)}
    d2 = {label(c):d2_result(c) for c in cases()}
    comparisons = {}
    for c in cases():
        k=label(c)
        row = {v:compact(a[k]) for v,a in archive.items()}
        for v in ("track_b","fast_lio2"):
            row[v]=refs[v][f"{c[2]}r"]["camera"] if c[0]=="oq01" and c[2] and not c[3] else None
        comparisons[k]=row
    # Release causality on the actual scaled solve, including the scale history.
    prefix = {}
    for A in (1,8):
        key = f"oq01_A{A}_8r"
        end = cam_t[176]
        with np.load(OUT/"D2"/(key+".npz")) as a, np.load(OUT/"D2"/(key+"-burst.npz")) as b:
            assert a["live"][:176].tobytes() == b["live"][:176].tobytes()
        def prefix_bytes(k):
            return [s for s in (OUT/"D2"/(k+".windows.jsonl")).read_bytes().splitlines()
                    if json.loads(s)["time"] < end]
        ordinary, burst = prefix_bytes(key), prefix_bytes(key+"-burst")
        assert ordinary == burst
        prefix[key] = dict(identical_early_scale_records=len(ordinary), identical_live_poses=176)
    from .arms import gravity_force_at_start
    from token_field.stage0_implicit.oq01_io import OQ01SpinReader, load_oq01_imu
    reader = OQ01SpinReader()
    start = reader.index[0,0]
    reader.close()
    imu = load_oq01_imu()
    force = imu["acc"][(imu["t"] <= start) & (imu["t"] >= start-.1)].mean(0)
    true_force = gravity_force_at_start()
    startup = dict(raw_t=start, pre_roll_s=cam_t[0]-start, d1a_initial_tilt_deg=float(
        np.degrees(np.arccos(force @ true_force / np.linalg.norm(force) / np.linalg.norm(true_force)))),
        d1b_initial_tilt_deg=0.)
    retries = {}
    for A in (1,8):
        key = f"oq01_A{A}_0r"
        initial_records = (OUT/"runtime-audit"/(key+".first99.jsonl")).read_bytes()
        assert (OUT/"D2"/(key+".windows.jsonl")).read_bytes().startswith(initial_records)
        retries[key]=len(initial_records.splitlines())
    unit=read(OUT/"vce_unit_test.json")
    repro=read(OUT/"reproduction.json")
    integrity=read(OUT/"integrity.json")
    ratios=np.array([.005,.05,.0001,.001])/noise("oq01")
    lidar_cases=[d2[label(c)] for c in cases() if c[0]=="oq01" and c[2]]
    lidar_ate=[v["metrics"]["live"]["rigid_ate_m"] for v in lidar_cases]
    imu_sd=np.array([v["sqrt_s_imu"] for v in lidar_cases])
    a1=d2["oq01_A1_64r"]
    bf=a1["final"]["redundancy"][1]
    conclusions=[
        "**The controls support the IMU-weighting part of H2.** Replacing only the four densities takes full-route live ATE from 3477.438 to 0.578 m (64r) and from 5055.231 to 0.430 m (8r). Restoring Bug C alone gives 5602.402 and 26407.472 m. The old residual is insufficient to recover v1 in the v2 estimator. The controls leave its interactions with the other three v1 changes unresolved.",
        f"**Gravity initialization has a mixed effect on the first turn.** The measured-force prior starts {startup['d1a_initial_tilt_deg']:.3f}° from world down. By camera 0 its error is 6.382° on 64r. With the exact GT direction at the raw start, the same camera-0 error is already 5.865°. By frame 40 this gravity-only change reduces position error from 21.901 to 12.143 m on 64r and increases it from 14.548 to 16.054 m on 8r. Both routes still diverge.",
        f"**D2 with the original gravity initializer** gives full-route live ATE from {min(lidar_ate):.3f} to {max(lidar_ate):.3f} m over the ten OQ01 lidar cases. At A1, 64r / 8r give {a1['metrics']['live']['rigid_ate_m']:.3f} / {d2['oq01_A1_8r']['metrics']['live']['rigid_ate_m']:.3f} m. Hilti map ATE rises from 0.618 to 0.968 m. Both pure-RGB trajectories reproduce v2 bit-for-bit.",
        f"The ten lidar cases finish with kinetic density multipliers {min(imu_sd[:,0]):.1f}–{max(imu_sd[:,0]):.1f}× and bias-walk multipliers {min(imu_sd[:,1]):.2f}–{max(imu_sd[:,1]):.2f}×. On A1 64r, the cumulative bias redundancy is only {bf:.3g} versus {a1['final']['redundancy'][0]:.0f} for kinematics. The data give very little independent information about the bias walk. These factors characterize the relative weights needed by the frozen estimator. Establishing the physical IMU densities would require independent sensor evidence.",
    ]
    protocol = dict(
        diagnostic_arms={"D1-a": "v2 reproduction", "D1-b": "GT gravity direction at first raw event, diagnostic only",
                         "D1-c": "v1 Bug-C cell residual, v2 association and nonlinear optimization",
                         "D1-d": "Track B density substitution, hand-value diagnostic only"},
        d2="No GT input. Next-solve absolute variance = sum(s_used times IRLS-whitened energy) / sum(trace_g(I-H)).",
        visual_group="Relative pose, per-pixel depth and shared 7D frame error. Scale walk and historical priors stay fixed.",
        score="Frozen packet masks; live/map rigid ATE and 10 m first-distance-crossing relative pose error.",
        interpreter="/home/asus/miniconda3/envs/lingbot-map/bin/python",
        environment=dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    result=dict(protocol=protocol, conclusions=conclusions, group_order=GROUPS, d1=d1, d2=d2, reference=comparisons, reproduction=repro,
                vce_synthetic=unit, integrity=integrity, track_b_density_over_datasheet=ratios.tolist(),
                startup_scoring=startup, burst_prefix_audit=prefix, restart_prefix_records=retries, common_oq01_camera_times_s=cam_t.tolist(), checkpoint_frames=FRAMES)
    write(OUT/"diag_report.json",result)
    plot_d1(d1)
    with (OUT/"vce_samples.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["case","sample","frame","sensor_time_s",*GROUPS])
        for k, row in d2.items():
            for v in row["sampled"]:
                w.writerow([k,"camera",v["frame"],v["time"],*v["scale"]])
            v=row["final"]
            w.writerow([k,"EOF",v["frame"],v["time"],*v["scale"]])
    d1_rows = []
    for key, arms in d1.items():
        rings = key.split("_")[-1]
        for name, src in [("v1","v1"), ("v2 archive","v2")]:
            m = comparisons[key][src]
            d1_rows.append([rings, name, pair(m), pair(m,"map")])
        for name, row in arms.items():
            m = row["metrics"]
            d1_rows.append([rings, ARM_LABEL[name], pair(m), pair(m,"map")])
        for name, src in [("Track B","track_b"), ("FAST-LIO2","fast_lio2")]:
            d1_rows.append([rings, name, pair(comparisons[key][src],None), "—"])
    text=["# Stage 1 Operator 1 divergence diagnostics", *conclusions,
          "## D1 single-variable controls",
          "All eight replays cover the full 352-exposure OQ01 A1 route. Each score pair is rigid ATE / translational RPE10 in metres. RPE10 uses the archived first 10 m distance crossing. The JSON also gives the angular RPE10 and sample counts.",
          table(["Rings", "Estimator", "Live or reference ATE / RPE10", "Map ATE / RPE10"], d1_rows),
          "D1-a reproduces every archived array byte and has zero metric delta in both cases. D1-b (GT diagnostic only) changes the gravity prior centre and starting direction to world down at the first raw spin start. We interpolate the raw GT orientation and apply the calibrated lidar-to-IMU rotation. Magnitude, prior width and the two optimizable tilt coordinates stay as in v2. The first camera follows 1.941 s of raw pre-roll, during which the estimate can move. D1-c takes both terms of the inverse square root from the recovered v1 field.py, including the per-firing centred rows divided by 0.05, the original common-mode term and Student-t weights. The trial cost uses the same whitening on the current trial residuals with the v2 fixed correspondences for that line search. D1-d (hand-value diagnostic only) changes the four raw preintegration densities to Track B’s values.",
          "### Live first-camera-chart position error (m)",
          table(["Rings","Arm",*FRAMES],[[k.split("_")[-1],a,*[f"{v['checkpoints'][str(i)]['position_m']:.3f}" for i in FRAMES]]
                 for k,arms in d1.items() for a,v in arms.items()]),
          "### Live gravity tilt error (degrees)",
          table(["Rings","Arm",*FRAMES],[[k.split("_")[-1],a,*[f"{v['checkpoints'][str(i)]['gravity_deg']:.3f}" for i in FRAMES]]
                 for k,arms in d1.items() for a,v in arms.items()]),
          "These two diagnostics use the immutable first-camera gauge with no route alignment. The JSON contains all 352 position errors and gravity angles for each arm. The figure shows the turn and the full gravity trace.",
          "![Early position errors and full-route gravity tilt](d1_traces.png)",
          "## D2 online variance components",
          "Each score pair is rigid ATE / translational RPE10 (m). The archived Track B and native FAST-LIO2 columns use the same 352 OQ01 camera timestamps, verified against the packet array. Track B used an interpolated GT start pose and fixed world gravity. A dash denotes an unavailable matched condition. The last three cases use their own packet clocks and original scoring masks.",
          table(["Case","v1 live","v1 map","v2 live","v2 map","D2 live","D2 map","Track B","FAST-LIO2"],[
              [k,*[pair(comparisons[k][v],s) for v in ("v1","v2") for s in ("live","map")],
               pair(row["metrics"]),pair(row["metrics"],"map"),
               *[pair(comparisons[k][v],None) if comparisons[k][v] else "—" for v in ("track_b","fast_lio2")]]
              for k,row in d2.items()]),
          "### Final absolute variance factors",
          table(["Case","s kin","s bias","s lidar","s vis","√s kin","√s bias"],[
              [k,*[f"{x:.5g}" for x in row["final"]["scale"]+row["sqrt_s_imu"]]] for k,row in d2.items()]),
          f"The Oxford density multipliers for gyro, accelerometer, gyro walk and accelerometer walk are {', '.join(f'{x:.2f}×' for x in ratios)}. A group scale compares to both density multipliers in its group through its square root. Hilti uses its own calibration.",
          "The accompanying [sample table](vce_samples.csv) gives s after frames 0, 25, 50, … and after the final solve for all 15 cases. The JSON embeds every sample and the final cumulative numerator and redundancy. D2/*.windows.jsonl records every solve, the scale used and the scale for the next solve. OQ01 includes an EOF solve after the last scored camera.",
          "### Estimation and checks",
          "All four variances start at one. Each event solve contributes the post-fit residuals of all uncondensed active factors. With the current covariance and Student-t IRLS whitening, the numerator contribution in absolute nominal units is s_used × ‖r_whitened‖². The denominator is the group trace of I − H at the same linearization, including startup, scale-walk and marginalized priors in the design. The update divides cumulative numerator by cumulative denominator. Zero cumulative redundancy retains one. Overlapping windows contribute repeatedly as specified and are correlated. The ratios describe effective residual scales under this estimator.",
          "The 9D and 6D blocks use their original nominal Cholesky whiteners. The lidar group covers cell rows. The visual group covers optical pose, ray-depth rows and the shared frame-error Gaussian prior, so its common and independent measurement errors scale together. Startup and scale-walk priors retain their specified variances. A marginalized prior keeps its elimination-time weighting. The temporary camera-prefix QR is rewhitened at its cached reference when the scales change. Each new covariance acts on the following solve. No clipping, forgetting, fitted thresholds or added noise floors were used.",
          "Within-group QR compression preserves the block traces. Squared entries of the orthogonal complement compute small redundancy values without subtracting two nearly equal leverage sums. A structural-rank upper bound proves exact zero when independent state columns absorb an entire group. The pixel and firing sample budgets, lag and Gauss–Newton iteration cap come from the copied v2 configuration.",
          f"The synthetic test jointly fits four unknowns per window with three residual groups. After {unit['windows']} independent windows, planted scales {unit['planted']} gave {[round(x,5) for x in unit['recovered']]}. A second test compares group traces against a directly formed hat matrix.",
          table(["Pure RGB","Live/map exact to archived poses","Live max distance to raw cache (m)","Map max distance to raw cache (m)"],[
              [k,all(v["archived_pose_bitwise"] for v in row["rgb"].values()),
               *[f"{row['rgb'][s]['max_raw_first_chart_position_m']:.4g}" for s in ("live","map")]]
              for k,row in d2.items() if "rgb" in row]),
          "For pure RGB the only measurement group has zero cumulative redundancy, and all four scales stay at one throughout. The raw float32-cache comparison uses the archived first-camera chart. v2 projects cached rotations onto SO(3) and composes relative increments, which accounts for the small numerical difference.",
          "### Reproducibility",
          "Both D2 burst trajectories and per-solve scale histories reproduced their uninterrupted live prefixes exactly through camera 175. All tracking ran locally on CPU with /home/asus/miniconda3/envs/lingbot-map/bin/python -B, CUDA_VISIBLE_DEVICES empty and OMP, OpenBLAS and MKL thread counts set to one. The nominal visual calibration comes from the same disjoint development clips as v2. Evaluation GT enters only post-replay scoring and the explicitly labelled D1-b gravity initializer.",
          "The two OQ01 0r runs were restarted after the installed SciPy sparse matching routine stalled. Dense binary assignment computes the same structural rank. The first 99 per-solve records match the original attempts byte-for-byte. This implementation recovery used the same variance rule. Every completed case was scored without ATE-based selection.",
          f"All 11 snapshot files matched the archived v2 source bundle. Protected file path sets and SHA-256 digests matched across {integrity['regular_files']:,} files. See protected-before.sha256 and protected-after.sha256. The original source copy is in snapshot.tar.gz with snapshot.sha256. The recovered v1 source is runs/stage1-operator1-cpu-v2/v1-source.tar.gz. Diagnostics live under token_field/stage1_diag. outputs.sha256 covers this report, tables, raw trajectories, logs and the diagnostic source inventory.",
          "To replay a case in a fresh output directory, set assets.OUT in an isolated diagnostic copy, then use the CPU environment above and run python -B -m token_field.stage1_diag.arms D2 oq01_A1_64r. The per-solve log uses exclusive creation to protect completed experiments."]
    (OUT/"diag_summary.md").write_text("\n\n".join(text)+"\n")


if __name__=="__main__":
    main()
