"""Generate a reader-facing benchmark from the retained camera trajectories and published rows."""

import json
import numpy as np
from .assets import OUT, HNAME, RGB


def table(columns, rows):
    return [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ] + ["| " + " | ".join(map(str, row)) + " |" for row in rows]


def summary(report):
    rows = report["replays"]
    base = report["baselines"]
    v = report["verification"]
    p = report["parameters"]
    out = [
        "# Stage 1 Operator 1 v2 CPU benchmark",
        "",
        "All 15 replays use the same estimator, prior choices, visual covariance and resource budgets. "
        "Each rig supplies its own extrinsics, clock and measured IMU densities. Camera IDs and timestamps come from the sealed manifests. "
        "The 2,893 spin ends and 352 exposures on OQ01 are distinct navigation events. A1 publishes on exposure. "
        "A8 releases its first eight estimates together at exposure 7 (zero-based).",
        "",
        "## Frozen model",
        "",
    ]
    lidar_map = [r["map"]["rigid_ate_m"] for r in rows.values() if r["rings"]]
    out[2:2] = [
        f"**The OQ01 LiDAR accuracy targets failed.** Map rigid ATE ranged from {min(lidar_map):,.2f} to {max(lidar_map):,.2f} m across the ten LiDAR-enabled replays on the 392.25 m route. Both OQ01 VIO trajectories, Hilti and the two pure-RGB trajectories reproduced their archived poses.",
        "",
    ]
    out[-2:] = ["## Archived v1 versus v2", ""]
    contrasts = report["v1_comparison"]
    cells = []
    for key, streams in contrasts.items():
        line = [key]
        for metric in ("rigid_ate_m", "rpe10_m"):
            for stream in ("live", "map"):
                value = streams[stream][metric]
                line += [f"{value['v1']:.3f}", f"{value['v2']:.3f}"]
        line.append(f"{streams['map']['rigid_ate_m']['delta_v2_minus_v1']:+.3f}")
        cells.append(line)
    out += table(
        [
            "Replay",
            "v1 live ATE",
            "v2 live ATE",
            "v1 map ATE",
            "v2 map ATE",
            "v1 live RPE10",
            "v2 live RPE10",
            "v1 map RPE10",
            "v2 map RPE10",
            "Δ map ATE",
        ],
        cells,
    )
    out += [
        "",
        "Errors and differences are in metres. Positive Δ means v2 had greater error. All five LiDAR-free replays reproduce their archived live and map poses exactly.",
        "",
        "## Controlled A1 ablation and IMU diagnosis",
        "",
        "The controlled comparison changes A–D together on full routes with identical clocks, firing samples, visual caches, IMU densities and priors. It measures their combined effect. The 64r and 8r controls both diverged. Neither reached its Track B target.",
        "",
    ]
    chirows = []
    for key, row in rows.items():
        fit = row["imu_postfit"]
        if fit:
            chirows.append(
                [
                    key,
                    fit["all15"]["dof"] // 15,
                    *[
                        f"{fit[k]['chi2_per_dof']:.6g}"
                        for k in ("navigation9", "bias6", "all15")
                    ],
                ]
            )
    out += table(
        [
            "Replay",
            "IMU edges",
            "Navigation χ² / 9N",
            "Bias walk χ² / 6N",
            "Joint χ² / 15N",
        ],
        chirows,
    )
    out += [
        "",
        "Each IMU edge contributes its whitened residual at the last joint estimate before either endpoint departs. The denominator counts residual components. These post-fit figures measure agreement with the trajectory the IMU helped estimate. They cannot independently characterize raw sensor vibration. The prespecified high-residual condition failed, so all runs use the original calibrated Gaussian measurement model.",
        "",
    ]
    diagnostic = report["turn_diagnosis"]
    out += [
        "### First OQ01 turn on A1 64r",
        "",
        "The scoring-only diagnostic places truth and the immutable live estimates in their own first-camera charts. It uses no post-hoc trajectory alignment. Gravity error assumes the Oxford ground-truth world is z-up.",
        "",
    ]
    out += table(
        [
            "Camera index",
            "v1 position error m",
            "v2 position error m",
            "v2 rotation error °",
            "v2 speed m/s",
            "v2 gravity tilt error °",
        ],
        [
            [
                i,
                *[
                    f"{e[k]:.3f}"
                    for k in ("v1_p", "v2_p", "v2_rot", "v2_speed", "v2_g_tilt")
                ],
            ]
            for i, e in diagnostic["frames"].items()
        ],
    )
    out += [
        "",
        f"Starting from each version’s published frame-25 state, open-loop propagation through the same raw IMU samples gave frame-50 position errors of {diagnostic['open_loop_position_error_m']['v1']['50']:.2f} m for v1 and {diagnostic['open_loop_position_error_m']['v2']['50']:.2f} m for v2. The full v2 estimator reduced the latter to {diagnostic['frames']['50']['v2_p']:.2f} m. The pre-turn navigation estimate already accounts for a substantial part of the later divergence.",
        "",
        "An occupied-cell match compares a firing only with a centroid in its own 20 cm cell. Its absolute point-to-plane discrepancy is bounded by the cell diagonal even when the global trajectory has lost alignment. A scalar residual staying small therefore gives weak evidence for successful global registration. The frozen conditional field also shares pose error with the scans that built it. These mechanisms are consistent with the measured failure. The four-change control does not isolate their contributions.",
        "",
        "## Frozen model",
        "",
    ]
    variants = report["cell_weighting_diagnostic"]
    ix = variants["camera_indices"].index(50)
    controls = variants["first_camera_chart_position_error_m"]
    prefix = report["prefix_solver_diagnostic"]["40"]
    out[-2:] = [
        "### First-turn implementation controls",
        "",
        f"Relinearizing the full active lag at every spin on A1 64r gave {prefix['full_window']:.2f} m of first-camera-chart position error at frame 40. The cached prefix gave {prefix['cached']:.2f} m.",
        "",
        "A separate 54-exposure replay replaced the cell mean with Track B’s per-firing Student-t likelihood weighted by inverse voxel multiplicity. Everything else was held fixed. Frame-50 position errors in metres were as follows.",
        "",
    ]
    out += table(
        ["Rings", "Production cell mean", "Track B 1/count"],
        [
            [
                rings,
                f"{row['cell_mean'][ix]:.3f}",
                f"{row['track_b_weighting'][ix]:.3f}",
            ]
            for rings, row in controls.items()
        ],
    )
    out += [
        "",
        "The two densities respond in opposite directions to that substitution. All 15 reported production trajectories use the same cell mean.",
        "",
        "## Frozen model",
        "",
    ]
    sd = np.sqrt(np.diag(p["visual_joint_second_moment"]))
    out += table(
        ["Quantity", "Value or model"],
        [
            [
                "Gravity",
                "9.81 m/s², two free direction coordinates, 1 rad initial tilt SD around pre-start specific force",
            ],
            [
                "Startup SD",
                "Velocity 3 m/s, gyro bias 0.05 rad/s, accelerometer bias 1 m/s², log scale 10",
            ],
            [
                "Raw IMU noise, Oxford",
                " / ".join(f"{x:.8g}" for x in rows["oq01_A1_0r"]["imu_densities"]),
            ],
            [
                "Raw IMU noise, Hilti",
                " / ".join(f"{x:.8g}" for x in rows[HNAME + "_A8_0r"]["imu_densities"]),
            ],
            [
                "Noise order",
                "Gyro and accelerometer white-noise densities, then gyro and accelerometer bias walks (SI per √Hz). No floor.",
            ],
            [
                "Hilti alignment",
                f"Rectified physical cam1. IMU clock shift {rows[HNAME + '_A8_0r']['clock_shift_s']:.12f} s. Numeric transforms are in the JSON.",
            ],
            [
                "Visual pose marginal SD",
                " / ".join(f"{x:.5f}" for x in sd[:6])
                + " (rad, native translation units)",
            ],
            [
                "Spatial and temporal correlation",
                "One 7D pose/depth error per exposure with covariance M/4. Independent pose edge covariance M₆/2. Full M in JSON.",
            ],
            [
                "Log-depth SD",
                f"{p['depth_log_sd']:.5f} within frame. Variance multiplier (1 + 1/conf)/2 with confidence, unity without. Frame-common depth SD {sd[6] / 2:.5f}.",
            ],
            ["Visual priors", "Student-t ν = 4. Brownian log-scale SD 0.05 per √s."],
            [
                "Geometry",
                "0.20 m grid, declared 0.05 m beam SD, cell-mean variance h²/12 + σ²/minimum corner weight + σ²/return count. Range domain 0.7–30 m.",
            ],
            [
                "Resource budgets",
                "8-camera lag, 1,536 sampled firings per spin, 16 × 12 pixels, up to 3 Gauss–Newton iterations per event. First-return marching uses the Track B 0.10 m step with 40 bisections.",
            ],
        ],
    )
    out += [
        "",
        "Visual calibration uses eight local motion pairs in four independent simulator development clips from the earlier LingBot frontend. "
        "The seven-dimensional covariance uses a block-isotropic shrinkage target. Confidence dependence is a declared monotone model. "
        "Its slope and transfer to LingBot-Map 2.0 have no independent v2 validation. The 5 cm beam SD is a declared likelihood width.",
        "",
        "## Mathematical and replay verification",
        "",
    ]
    out += table(
        ["Test", "Measured result"],
        [
            [
                "IMU state and gravity Jacobians, maximum absolute whitened SI error",
                " / ".join(f"{x['white_SI_absolute']:.3g}" for x in v["preintegration"])
                + " (0.1 s / 49.83 μs)",
            ],
            [
                "Ultra-short covariance condition and whitening error",
                f"{v['preintegration'][1]['covariance_condition']:.4g} / {v['preintegration'][1]['whitening_identity_absolute']:.3g}",
            ],
            *[[k, f"{n:.3g}"] for k, n in v["visual"].items()],
            [
                "Cold-start scales at 1, 100 and 3720",
                " / ".join(
                    f"{x:.4f}" for x in v["cold_start"]["operator_field"]["scales"]
                ),
            ],
            [
                "Round 9 reference replay",
                f"{v['cold_start']['audit_reproduction']['hits']} hits, recovered {v['cold_start']['audit_reproduction']['scales'][0]:.4f}",
            ],
            [
                "Pure RGB raw-cache position error",
                " / ".join(
                    f"{v['rgb_identity'][k]['live']['raw_cache_position_m']:.3g} m"
                    for k in RGB
                ),
            ],
            [
                "Immutable prefix maximum difference",
                str(max(v["prefix_replay"].values())),
            ],
            [
                "QR marginal profiled-cost absolute difference",
                f"{v['qr_profiled_cost_max_abs']:.3g}",
            ],
        ],
    )
    cast = v["first_return_parity"]
    out += [
        "",
        f"The native and Stage 0 casters agreed on {cast['hits']} of {cast['rays']} rays with hits, with {cast['mask_mismatches']} differing mask entries. Range difference at equal bisection depth was {cast['matched_bisections_max_abs_m']:.3g} m. At 40 refinements the maximum difference was {cast['refined_max_abs_m']:.7f} m, within the reference half-bin of {cast['reference_half_bin_m']:.5f} m. The cell-mean tangent Jacobian error was {v['cell_factor']['jacobian']:.3g}, Student-t objective gradient error {v['cell_factor']['student_gradient']:.3g}, and snapshot change after insertion {v['cell_factor']['frozen_after_insert']:.3g}.",
    ]
    if "physical_batch_prefix" in v:
        out += [
            "",
            f"Hilti batch versus incremental QR on the same linearization gave a maximum boundary-step difference of {v['physical_batch_prefix']['max_absolute_boundary_step']:.3g}.",
        ]
    out += [
        "",
        "On the production 192-pixel grid, the actual confidence-weighted Student-t factor had "
        + str(v["cold_start"]["operator_field"]["actual_192_pixel_hits"])
        + " first returns. Its one-step conditional scales were "
        + ", ".join(
            f"{n:.4f}"
            for n in v["cold_start"]["operator_field"]["actual_192_pixel_irls_scales"]
        )
        + " from 1, 100 and 3720.",
        "",
        "The scale test holds pose and deskew fixed with scoring truth, uses five spins at frame 125, and solves one conditional Gaussian scalar subproblem. Tracking gets raw measurements and calibration only.",
        "",
        "## OQ01 comparison at the same 352 exposures",
        "",
        "All ATEs are metres. Track B and FAST-LIO2 use the full-route report’s camera rows. Its Track B run had an interpolated GT start pose and fixed world gravity. Operator 1 estimates gravity in the first-camera chart. Frozen RGB Sim(3) is fitted after tracking. The frozen live gauge integrates increments at their available scales. The frozen map gauge rescales the entire history with the final scale.",
        "",
    ]
    comparison = []
    for key, x in rows.items():
        if x["name"] != "oq01":
            continue
        ring = f"{x['rings']}r"
        A = f"A{x['A']}"
        mode = ring + ("-burst" if x["burst"] else "")
        archive = base["oq01_frozen"][A]
        probes = archive["gauge_probes"]

        def original(k):
            row = base[k].get(ring) if not x["burst"] else None
            return f"{row['rigid_ate_m']:.3f} / {row['rpe10']['m']:.3f}" if row else "—"

        stem = ring + ("_burst" if x["burst"] else "")

        def gauge(stream):
            z = probes.get(stem + "_" + stream)
            return f"{z['rigid_ate_m']:.3f}" if z else "—"

        comparison.append(
            [
                A,
                mode,
                *[f"{x[k]['rigid_ate_m']:.3f}" for k in ("live", "map")],
                original("track_b"),
                original("fast_lio2"),
                f"{archive['raw_rgb']['sim3_ate_m']:.3f}",
                gauge("live"),
                gauge("map"),
                f"{x['elapsed_s']:.1f}",
            ]
        )
    out += table(
        [
            "Cache",
            "Input",
            "Live rigid",
            "Map rigid",
            "Track B rigid / RPE10 m",
            "FAST-LIO2 rigid / RPE10 m",
            "Frozen RGB Sim(3)",
            "Frozen gauge live rigid",
            "Frozen gauge map rigid",
            "CPU wall s",
        ],
        comparison,
    )
    oq = base["oq01_frozen"]
    out += [
        "",
        "OQ01 whole-route Stage 0 VIO rigid ATE was "
        + " / ".join(
            f"{oq[a]['gauge_probes']['0r_vio3_deming']['rigid_ate_m']:.3f} m ({a})"
            for a in ["A1", "A8"]
        )
        + ".",
        "",
        "## All trajectory metrics",
        "",
        "Scale is the fitted Sim(3) multiplier for the emitted trajectory. End error uses first-pose alignment. RPE compares relative poses at the first 10 m GT distance crossing. Sharp turns exceed 5° between adjacent scored exposures.",
        "",
    ]
    metrics = []
    for key, x in rows.items():
        for stream in ["live", "map"]:
            m = x[stream]
            metrics.append(
                [
                    key,
                    stream,
                    x["score_valid"],
                    *[
                        f"{i:.3f}"
                        for i in (
                            m["rigid_ate_m"],
                            m["sim3_ate_m"],
                            m["sim3_scale"],
                            m["end_m"],
                            m["rpe10"]["m"],
                            m["rpe10"]["deg"],
                        )
                    ],
                    m["turn_count"],
                    f"{m['turn_mean_deg']:.3f}" if m["turn_count"] else "—",
                ]
            )
    out += table(
        [
            "Replay",
            "Stream",
            "N",
            "Rigid ATE m",
            "Sim(3) ATE m",
            "Scale",
            "End m",
            "RPE10 m",
            "RPE10 °",
            "Turns",
            "Turn mean °",
        ],
        metrics,
    )
    hilti = rows[HNAME + "_A8_0r"]
    ref = base[HNAME]
    out += ["", "## Cross-dataset baselines", ""]
    old = ref["vio_probes"]["lag1_deming"]
    out += table(
        [
            "Dataset / estimate",
            "Rigid m",
            "Sim(3) m",
            "Scale",
            "End m",
            "RPE10 m",
            "Turn mean °",
        ],
        [
            [
                label,
                *[
                    f"{m[k]:.3f}"
                    for k in ["rigid_ate_m", "sim3_ate_m", "sim3_scale", "end_m"]
                ],
                f"{m['rpe10']['m']:.3f}",
                f"{turn:.3f}",
            ]
            for label, m, turn in [
                (f"Hilti {k}", hilti[k], hilti[k]["turn_mean_deg"])
                for k in ["live", "map"]
            ]
            + [
                ("Hilti frozen RGB", ref["raw_rgb"], ref["raw_turns"]["turn_mean_deg"]),
                (
                    "Hilti whole-route lag1_deming",
                    old,
                    ref["raw_turns"]["turn_mean_deg"],
                ),
            ]
            + [
                (
                    k + " frozen RGB",
                    base[k]["raw_rgb"],
                    base[k]["raw_turns"]["turn_mean_deg"],
                )
                for k in RGB
            ]
        ],
    )
    out += ["", "## Outage, timing and remaining error", ""]
    for A in [1, 8]:
        b = rows[f"oq01_A{A}_8r-burst"]
        measured = report["outage_comparison"]["live_relative_position_error_m"][
            f"A{A}"
        ]
        vals = [
            measured[version][variant]
            for version in ("v1", "v2")
            for variant in ("uninterrupted", "burst")
        ]
        out.append(
            f"- A{A} withheld {b['excluded_raw_firings']:,} range-valid firings over [{b['burst_interval_s'][0]:.9f}, {b['burst_interval_s'][1]:.9f}] s. Insertions in the outage were {b['inserted_burst_firings']}. Frame 175→181 live relative translation error, uninterrupted / burst, was {vals[0]:.3f} / {vals[1]:.3f} m in v1 and {vals[2]:.3f} / {vals[3]:.3f} m in v2."
        )
    out += [
        "",
        f"OQ01 A8 startup delay was {rows['oq01_A8_64r']['startup_delay_s']:.3f} s. Hilti A8 took {hilti['startup_delay_s']:.3f} s. A1 had zero exposure buffering. CPU wall times include loading and the entire estimator. Frozen network inference ran previously on H200.",
        "",
        f"Hilti live and map rigid ATE were {hilti['live']['rigid_ate_m']:.3f} and {hilti['map']['rigid_ate_m']:.3f} m against {old['rigid_ate_m']:.3f} m for the offline global scale. The corresponding endpoint errors were {hilti['live']['end_m']:.3f} and {hilti['map']['end_m']:.3f} m versus {old['end_m']:.3f} m. This distinguishes local shape and endpoint performance.",
        "",
        "Each spin registers to a fixed-world snapshot of the prior field. Correspondences and Student-t weights refresh at each Gauss–Newton linearization. Departing knots leave a QR prior at their final linearization. The ray-depth factor holds the observed surface tangent at its first estimate and recomputes the pose chart derivative and robust weight on each iteration. Stage 0 fusion retains its original free-space, band, grazing and precision-cap conventions. Pure RGB preserves the frozen shape and its arbitrary metric gauge.",
    ]
    dense = rows["oq01_A8_64r"]["live"]
    out += [
        "",
        f"On dense OQ01 A8, allowing a single fitted global scale changed live ATE from {dense['rigid_ate_m']:.3f} to {dense['sim3_ate_m']:.3f} m (fitted scale {dense['sim3_scale']:.3f}). The remaining shape error exceeds Track B’s {base['track_b']['64r']['rigid_ate_m']:.3f} m rigid ATE. The first major turn is a reproducible Stage 2 test for joint gravity and accelerometer-bias estimation and for uncertainty shared by the trajectory and the integrated return cells.",
        "",
        "## Reproduction",
        "",
        "Run from the repository root. The driver verifies the factors and the real-data probes before launching the replays, then independently rescores every serialized stream. The first-return kernel builds a CPU shared library under the output directory.",
        "",
        "```bash",
        'CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\',
        "  /home/asus/miniconda3/envs/lingbot-map/bin/python -B token_field/stage1_operator1/run_stage1.py",
        "```",
    ]
    out += [
        "",
        f"An independent second replay of all {report['repeatability']['cases']} inputs produced bit-identical array payloads and identical scores. The per-case wall times and array counts are in repeatability.json.",
        "",
        "The v2 directory contains v1-source.tar.gz and v2-source.tar.gz with both Stage 1 implementations. To reproduce v1 without writing to its archive, unpack that source into an isolated copy of the repository, set its assets.py OUT to a fresh run directory, and run the same CPU command there.",
    ]
    integrity = report["integrity"]
    out += [
        "",
        f"Both tracked diffs contained {integrity['tracked_diff_bytes']} bytes. The Stage 0 directories and v1 archive matched the initial SHA-256 inventory across all {integrity['protected_files']} files, including the path list.",
    ]
    audit = report.get("output_audit")
    if audit:
        out += [
            "",
            f"The second scorer agreed across {audit['rescored_streams']} saved streams to {audit['max_delta_against_track_b_scorer']:.3g} maximum absolute difference. An independent scan of the raw spin file counted {audit['raw_burst_recount']:,} excluded firings. Both burst and uninterrupted live prefixes agreed byte-for-byte through frame 175.",
        ]
    (OUT / "stage1_summary.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    summary(json.loads((OUT / "stage1_report.json").read_text()))
