"""Run as a module with the CPU-only interpreter. Full verification precedes replay."""

import os

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "token_field.stage1_operator1"
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('set CUDA_VISIBLE_DEVICES=""')
import argparse, hashlib, json, tarfile
import subprocess
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from token_field.stage0_lingbot_v2.math_utils import trajectory_metrics
from token_field.stage0_lingbot_v2.zero_train_gauge import evaluate_turn_errors
from .assets import RUN, OUT, V1, EXTRA, RGB, HNAME, ART, parameters, packet
from .replay import replay
from .verify_operator1 import verify


def write(path, data):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def protected_files():
    root = RUN.parent
    folders = (
        root / "token_field/stage0_implicit",
        root / "token_field/stage0_lingbot_v2",
        V1,
    )
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in folders
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def check_integrity():
    files = protected_files()
    manifest = OUT / "protected.sha256"
    if manifest.exists():
        baseline = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in manifest.read_text().splitlines()
        }
        if baseline != files:
            raise RuntimeError(
                "The protected Stage 0 or archived v1 file set or content changed"
            )
    else:
        manifest.write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))
        )
    root = RUN.parent
    git = ["git", "-c", f"safe.directory={root}", "-C", str(root), "diff"]
    sizes = [
        len(subprocess.check_output(git + options)) for options in ([], ["--cached"])
    ]
    if any(sizes):
        raise RuntimeError("Tracked working-tree or index diff is nonempty")
    return dict(
        protected_files=len(files),
        sha256_manifest=manifest.name,
        protected_paths_and_bytes_identical=True,
        tracked_diff_bytes=sizes[0],
        index_diff_bytes=sizes[1],
    )


def truth(name):
    path = (
        RUN / "token-field-gate-m1/oq01_m1_data.tar"
        if name == "oq01"
        else EXTRA / f"{name}.tar"
    )
    with tarfile.open(path) as tf:
        meta = json.load(tf.extractfile("manifest.json"))
    rows = [meta["frames"][i] for i in meta["cam0"]]
    return np.array([f["T_world_cam"] for f in rows]), np.array(
        [f.get("score_valid", True) for f in rows]
    )


def cases():
    return [
        ("oq01", A, r, b)
        for A in [1, 8]
        for r, b in [
            (64, False),
            (16, False),
            (8, False),
            (4, False),
            (8, True),
            (0, False),
        ]
    ] + [(name, 8, 0, False) for name in [HNAME, *RGB]]


def label(case):
    name, A, r, b = case
    return f"{name}_A{A}_{r}r" + ("-burst" if b else "")


def run(case, destination=OUT):
    name, A, r, b = case
    key = label(case)
    T, summary = replay(name, A, r, b)
    ground, mask = truth(name)
    ids, t = packet(name)
    assert np.array_equal(T["cam0_id"], ids) and np.array_equal(T["t"], t)
    assert np.array_equal(T["release_t"], np.maximum(t, t[A - 1]))
    if name == "oq01":
        assert summary["spins"] == 2893 and len(t) == 352
    if r == 0:
        assert all(
            summary["factor_rows"][k] == 0
            for k in ("lidar", "depth", "physical_returns")
        )
    if b:
        assert (
            summary["excluded_raw_firings"] > 0
            and summary["inserted_burst_firings"] == 0
        )
    summary.update(
        name=name,
        A=A,
        rings=r,
        burst=b,
        score_valid=int(mask.sum()),
        trajectory_file=key + ".npz",
    )
    for stream in ("live", "map"):
        P = T[stream]
        assert (
            np.isfinite(P).all() and np.max(abs(np.linalg.det(P[:, :3, :3]) - 1)) < 1e-6
        )
        summary[stream] = trajectory_metrics(P, ground, mask)
        summary[stream].update(evaluate_turn_errors(P[mask], ground[mask]))
    # Existing H200 cache rotation/translation in its own first-camera chart.
    with np.load(ART / f"{name}_A{A}.npz") as f:
        visual = f["poses_c2w"].astype(float)
    summary["frozen_rgb"] = trajectory_metrics(visual, ground, mask)
    T["score_valid"] = mask
    destination.mkdir(parents=True, exist_ok=True)
    tmp = destination / (key + ".partial.npz")
    np.savez_compressed(tmp, **T)
    tmp.replace(destination / (key + ".npz"))
    write(destination / (key + ".json"), summary)
    return key, summary


def audit_outputs(rows):
    from scipy.spatial.transform import Rotation
    from token_field.m1.oq_metrics import trajectory
    from token_field.stage0_implicit.oq01_io import OQ01SpinReader

    reference = {}
    max_delta = 0.0
    files = {}
    for key, row in rows.items():
        name = row["name"]
        if name not in reference:
            reference[name] = truth(name)
        ground, mask = reference[name]
        ids, t = packet(name)
        path = OUT / row["trajectory_file"]
        files[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as f:
            assert np.array_equal(t, f["t"]) and np.array_equal(f["cam0_id"], ids)
            assert np.array_equal(f["score_valid"], mask)
            assert np.array_equal(f["release_t"], np.maximum(t, t[row["A"] - 1]))
            assert np.all(f["map_release_t"] >= f["release_t"])
            for stream in ("live", "map"):
                estimate = f[stream]
                metrics = trajectory(estimate[mask], ground[mask])
                differences = [
                    abs(metrics[k] - row[stream][k])
                    for k in (
                        "length_m",
                        "sim3_ate_m",
                        "sim3_scale",
                        "rigid_ate_m",
                        "end_m",
                        "max_m",
                    )
                ]
                for length in ("rpe10", "rpe50"):
                    differences.extend(
                        abs(metrics[length][k] - row[stream][length][k])
                        for k in ("m", "deg")
                    )
                assert len(estimate[mask]) == row[stream]["n_frames"]
                for length in ("rpe10", "rpe50"):
                    assert metrics[length]["n"] == row[stream][length]["n"]
                gt_rot = Rotation.from_matrix(ground[mask, :3, :3])
                est_rot = Rotation.from_matrix(estimate[mask, :3, :3])
                rel_gt = gt_rot[:-1].inv() * gt_rot[1:]
                rel_est = est_rot[:-1].inv() * est_rot[1:]
                turn = np.degrees(rel_gt.magnitude()) > 5
                error = np.degrees((rel_gt.inv() * rel_est).magnitude())
                assert int(turn.sum()) == row[stream]["turn_count"]
                for suffix, reduce in [
                    ("mean_deg", np.mean),
                    ("median_deg", np.median),
                ]:
                    differences.append(
                        abs(reduce(error) - row[stream]["all_" + suffix])
                    )
                    if turn.any():
                        differences.append(
                            abs(reduce(error[turn]) - row[stream]["turn_" + suffix])
                        )
                max_delta = max(max_delta, *differences)
                nav = f[stream + "_v_bg_ba_g"]
                if nav.shape[1]:
                    np.testing.assert_allclose(
                        np.linalg.norm(nav[:, 9:], axis=1), 9.81, rtol=0, atol=1e-10
                    )
    assert max_delta < 1e-8
    # Independent raw-firing recount on the original spin file, including
    # partial boundary spins, before any deterministic subsampling.
    _, t = packet("oq01")
    lo, hi = t[[176, 181]]
    reader = OQ01SpinReader()
    dropped = 0
    for s in np.flatnonzero((reader.index[:, 1] >= lo) & (reader.index[:, 0] <= hi)):
        firing = reader.read_spin(int(s), rings=8)["t"]
        dropped += int(np.count_nonzero((firing >= lo) & (firing <= hi)))
    reader.close()
    pre_burst = {}
    for A in [1, 8]:
        key = f"oq01_A{A}_8r"
        burst = rows[key + "-burst"]
        assert (
            burst["excluded_raw_firings"] == dropped
            and burst["inserted_burst_firings"] == 0
        )
        with (
            np.load(OUT / rows[key]["trajectory_file"]) as f,
            np.load(OUT / burst["trajectory_file"]) as b,
        ):
            pre_burst[key] = float(np.max(abs(f["live"][:176] - b["live"][:176])))
            assert pre_burst[key] == 0.0
    return dict(
        trajectory_files=len(files),
        rescored_streams=2 * len(files),
        max_delta_against_track_b_scorer=max_delta,
        rotation_crosscheck="Independent SciPy quaternion composition on all consecutive valid rotations and the >5-degree subset.",
        raw_burst_recount=dropped,
        pre_burst_live_max_delta=pre_burst,
        trajectory_sha256=files,
    )


def repeat_audit(rows):
    """Compare every serialized observation clock, pose, state and diagnostic."""
    records = {}
    for key, row in rows.items():
        other = json.loads((OUT / "repeat" / (key + ".json")).read_text())
        compared = {k for k in row if k != "elapsed_s"}
        assert set(other) == set(row) and all(row[k] == other[k] for k in compared), key
        with (
            np.load(OUT / row["trajectory_file"]) as one,
            np.load(OUT / "repeat" / other["trajectory_file"]) as two,
        ):
            assert set(one.files) == set(two.files)
            for k in one.files:
                a, b = one[k], two[k]
                assert (
                    a.dtype == b.dtype
                    and a.shape == b.shape
                    and a.tobytes() == b.tobytes()
                ), (key, k)
            records[key] = dict(
                arrays=len(one.files),
                first_s=row["elapsed_s"],
                repeat_s=other["elapsed_s"],
            )
    result = dict(
        passed=True,
        cases=len(records),
        array_payloads_bitwise_identical=True,
        metric_max_delta=0.0,
        replays=records,
    )
    write(OUT / "repeatability.json", result)
    return result


def compare_archive(rows):
    archive = json.loads((V1 / "stage1_report.json").read_text())["replays"]
    results = {}
    for key, row in rows.items():
        prior = archive[key]
        streams = {}
        for stream in ("live", "map"):
            entries = {}
            for metric, path in [
                ("rigid_ate_m", ("rigid_ate_m",)),
                ("rpe10_m", ("rpe10", "m")),
            ]:
                a, b = prior[stream], row[stream]
                for part in path:
                    a, b = a[part], b[part]
                entries[metric] = dict(v1=a, v2=b, delta_v2_minus_v1=b - a)
            streams[stream] = entries
        if row["rings"] == 0:
            with (
                np.load(V1 / prior["trajectory_file"]) as v1,
                np.load(OUT / row["trajectory_file"]) as v2,
            ):
                streams["max_pose_delta"] = max(
                    float(np.max(np.abs(v2[s] - v1[s]))) for s in ("live", "map")
                )
            assert streams["max_pose_delta"] == 0, key
        results[key] = streams
    return results


def control_report(rows, comparison):
    controls = {}
    for key in ("oq01_A1_64r", "oq01_A1_8r", HNAME + "_A8_0r"):
        controls[key] = dict(
            scores=comparison[key],
            imu_postfit=rows[key]["imu_postfit"],
            densities=rows[key]["imu_densities"],
        )
    result = dict(
        change="A–D applied together. All physical priors, including IMU calibration and startup model, frozen.",
        residual_definition="One final joint whitened residual per preintegration edge before either endpoint departs. Denominator counts residual components. These are post-fit residuals.",
        likelihood_decision="Retain calibrated Gaussian IMU model. The A1 64r navigation and joint residual ratios are below one. The stipulated high-residual condition is absent.",
        controls=controls,
    )
    write(OUT / "controlled_ablation.json", result)
    return result


def outage_comparison():
    ground, _ = truth("oq01")
    ref = np.linalg.inv(ground[175]) @ ground[181]
    result = {}
    for A in (1, 8):
        versions = {}
        for version, directory in (("v1", V1), ("v2", OUT)):
            values = {}
            for variant, suffix in (("uninterrupted", ""), ("burst", "-burst")):
                with np.load(directory / f"oq01_A{A}_8r{suffix}.npz") as data:
                    pose = data["live"]
                increment = np.linalg.inv(pose[175]) @ pose[181]
                values[variant] = float(np.linalg.norm((increment - ref)[:3, 3]))
            versions[version] = values
        result[f"A{A}"] = versions
    return dict(frame_pair=[175, 181], live_relative_position_error_m=result)


def turn_diagnosis():
    ground, _ = truth("oq01")
    gravity = ground[0, :3, :3].T @ [0.0, 0.0, -9.81]
    ground = np.linalg.inv(ground[0]) @ ground
    frames = {}
    with np.load(V1 / "oq01_A1_64r.npz") as a, np.load(OUT / "oq01_A1_64r.npz") as b:
        for i in (0, 10, 25, 30, 35, 40, 50, 351):
            va = b["live_v_bg_ba_g"][i]
            T = ground[i]
            ang = (np.trace(b["live"][i, :3, :3].T @ T[:3, :3]) - 1) / 2
            frames[str(i)] = dict(
                v1_p=float(np.linalg.norm((a["live"][i] - T)[:3, 3])),
                v2_p=float(np.linalg.norm((b["live"][i] - T)[:3, 3])),
                v2_rot=float(np.degrees(np.arccos(np.clip(ang, -1.0, 1.0)))),
                v2_speed=float(np.linalg.norm(va[:3])),
                v2_g_tilt=float(
                    np.degrees(
                        np.arccos(np.clip(va[9:] @ gravity / 9.81**2, -1.0, 1.0))
                    )
                ),
            )
    # A diagnostic open-loop replay from the states already published at frame 25.
    # Both predictions use identical future raw IMU and receive no subsequent map
    # or camera updates. Scoring poses enter only after each prediction is made.
    from .assets import observations, noise
    from .preintegration import integrate, Node
    from .visual_factors import camera

    data = observations("oq01", 1)
    t, imu, ci = data["t"], data["imu"], data["ci"]
    open_loop = {}
    start, end = 25, 50
    for label, directory in (("v1", V1), ("v2", OUT)):
        with np.load(directory / "oq01_A1_64r.npz") as saved:
            T = saved["live"][start] @ ci
            nav = saved["live_v_bg_ba_g"][start]
        state = Node(T[:3, :3], np.r_[T[:3, 3], nav[:9]])
        values = {}
        for i in range(start + 1, end + 1):
            pim = integrate(
                imu["t"],
                imu["acc"],
                imu["gyr"],
                t[i - 1],
                t[i],
                noise("oq01"),
                nav[3:9],
            )
            state = pim.predict(state, nav[9:])
            if i in (30, 35, 40, 45, 50):
                P = camera(state, np.linalg.inv(ci))
                values[str(i)] = float(np.linalg.norm((P - ground[i])[:3, 3]))
        open_loop[label] = values
    return dict(
        case="oq01_A1_64r",
        chart="first camera, scoring only",
        frames=frames,
        open_loop_position_error_m=open_loop,
        open_loop_start_frame=start,
    )


def report():
    rows = {
        label(c): json.loads((OUT / (label(c) + ".json")).read_text()) for c in cases()
    }
    ref = json.loads((RUN / "stage0-implicit-cpu/full_route_report.json").read_text())
    baseline = {
        k: {r: v["camera"] for r, v in ref[k].items()} for k in ("track_b", "fast_lio2")
    }
    base = RUN / "stage0-lingbot-v2-h200/out"
    baseline["oq01_frozen"] = json.loads((base / "oq01.json").read_text())["routes"]
    for name in [HNAME, *RGB]:
        baseline[name] = json.loads((base / (name + ".json")).read_text())["runs"]["A8"]
    result = dict(
        integrity=check_integrity(),
        parameters=parameters(),
        verification=json.loads((OUT / "verify_operator1.json").read_text()),
        protocol=dict(
            cases=len(rows),
            clock="Packet cam0 timestamp order; IMU is split on sensor clock. Live is immutable at release; first A images are published at exposure A-1.",
            lag="Last eight camera exposures plus connecting spin ends. Interior spin linearizations eliminated by QR. Map publishes on lag exit or at EOF.",
            error="Rigid and Sim(3) ATE are position RMSE. End uses first-pose alignment. RPE uses first GT distance crossing. Turn mean is relative rotation on consecutive GT rotations above 5 degrees.",
            baselines="Track B and native FAST-LIO2 camera rows from full_route_report.json. Frozen RGB arbitrary unit rigid errors; Sim(3) scale is scoring-only. Hilti lag1_deming uses whole-route scale.",
            timing="CPU wall time includes observations, map, graph, and raw integration; excludes scoring and serialization. Parallel processes, one BLAS thread each.",
            source_sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(__file__).parent.glob("*"))
                if p.is_file()
            },
        ),
        output_audit=audit_outputs(rows),
        replays=rows,
        baselines=baseline,
    )
    write(OUT / "double_scorer_audit.json", result["output_audit"])
    result["outage_comparison"] = outage_comparison()
    result["v1_comparison"] = compare_archive(rows)
    result["controlled_ablation"] = control_report(rows, result["v1_comparison"])
    result["lidar_accuracy_targets"] = {
        key: dict(
            threshold_m=threshold,
            comparator="<" if row["rings"] == 4 else "<=",
            **{
                s: (
                    row[s]["rigid_ate_m"] < threshold
                    if row["rings"] == 4
                    else row[s]["rigid_ate_m"] <= threshold
                )
                for s in ("live", "map")
            },
        )
        for key, row in rows.items()
        if row["rings"] and not row["burst"]
        for threshold in [{64: 0.48, 16: 0.48, 8: 0.40, 4: 1.0}[row["rings"]]]
    }
    result["repeatability"] = repeat_audit(rows)
    from .diagnose_cells import compare, compare_prefix

    for name, probe in (
        ("cell_weighting_diagnostic", compare),
        ("prefix_solver_diagnostic", compare_prefix),
    ):
        path = OUT / (name + ".json")
        result[name] = json.loads(path.read_text()) if path.exists() else probe()
    result["turn_diagnosis"] = turn_diagnosis()
    result["protocol"]["inputs"] = {
        "camera_order": "manifest.json cam0 array; exact IDs in each trajectory",
        "oxford_raw": "runs/long-oxford/input/{spins.bin,scan_index.txt,imu.txt}",
        "oxford_imu_calibration": "/home/asus/datasets/oxford_spires/calib/imu.yaml",
        "oxford_extrinsics": "runs/long-oxford/raw/cam-lidar-imu.yaml",
        "hilti_raw": "/home/asus/datasets/hilti_trimble_2026/data/floor_6/2025-07-07/run_1/rosbag/rosbag.db3 /imu/data_raw",
        "hilti_calibration": "/home/asus/datasets/hilti_trimble_2026/camera_calibration/{kalibr_imu_chain.yaml,kalibr_imucam_chain.yaml}",
        "baselines": "runs/stage0-implicit-cpu/full_route_report.json and runs/stage0-lingbot-v2-h200/out/",
        "camera_chart": "Frame zero at its publication; the same fixed chart is used for live, map, spin poses, gravity and velocity.",
        "navigation_arrays": "live_v_bg_ba_g / map_v_bg_ba_g: world velocity, body gyro bias, body accelerometer bias, world gravity. Pure RGB has zero columns.",
    }
    write(OUT / "stage1_report.json", result)
    from .summarize import summary

    summary(result)
    return result


def run_cases(todo, destination, workers):
    # Fresh workers release the map, its pinned snapshots and raw input arrays.
    results = {}
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for key, row in pool.imap_unordered(
            partial(run, destination=destination), todo
        ):
            results[key] = row
            print(
                destination.name,
                key,
                round(row["elapsed_s"], 2),
                row["live"]["rigid_ate_m"],
                row["map"]["rigid_ate_m"],
                flush=True,
            )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--case", choices=[label(c) for c in cases()])
    p.add_argument(
        "--verified",
        action="store_true",
        help="Use a separately completed verification",
    )
    p.add_argument("--report-only", action="store_true")
    p.add_argument(
        "--repeat-only",
        action="store_true",
        help="Replay independently into the repeat subdirectory",
    )
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check_integrity()
    if args.report_only:
        report()
        return
    if args.verified:
        assert json.loads((OUT / "verify_operator1.json").read_text())["passed"]
    else:
        verify()
    todo = [c for c in cases() if not args.case or label(c) == args.case]
    if not args.repeat_only:
        remaining = todo
        if not args.case:
            controls = [
                ("oq01", 1, 64, False),
                ("oq01", 1, 8, False),
                (HNAME, 8, 0, False),
            ]
            measured = run_cases(controls, OUT, args.workers)
            control_report(measured, compare_archive(measured))
            remaining = [c for c in todo if c not in controls]
        run_cases(remaining, OUT, args.workers)
    run_cases(todo, OUT / "repeat", args.workers)
    if not args.case:
        report()


if __name__ == "__main__":
    main()
