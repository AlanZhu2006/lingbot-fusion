"""Score the independent veto and long-range graph after all inference outputs have sealed."""

import argparse
import csv
import hashlib
import json
import subprocess
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score import Reference, trajectory_metrics, check
from poses import interpolate
from visits import Route
import cv2

LABEL = {
    "fast": "FAST-LIO2",
    "pin10_causal": "原生 PIN，10 Hz 在线输出",
    "rgb": "冻结地图，RGB 配准",
    "lidar": "冻结地图，LiDAR 配准",
    "joint": "冻结地图，联合配准",
    "frozen": "冻结 token",
    "shared8": "共享 8 维 TTT",
    "local8": "分区 8 维 TTT",
    "frozen_trained": "冻结 token + 学习式多视图读取",
    "shared_uniform": "共享 8 维 + 多视图等权读取",
    "shared_trained": "共享 8 维 + 学习式多视图读取",
    "reference": "沿用原地图",
    "context": "重读回访上下文，冻结参数",
    "token": "回访时写分区 8 维 token",
    "head": "回访时只改 DPT 权重",
}


def rel_error(a, b):
    e = np.linalg.inv(a) @ b
    return [
        float(np.linalg.norm(e[:3, 3])),
        float(np.rad2deg(Rotation.from_matrix(e[:3, :3]).magnitude())),
    ]


def errors(ref, a, t):
    valid, truth, _ = ref.args(t)
    p = a[valid]
    first = truth[0] @ np.linalg.inv(p[0]) @ p
    return np.linalg.norm((first - truth)[:, :3, 3], axis=1)


def retrieval_audit(time, ref, edges, rows):
    """Score the sealed shortlist using reference proximity, orientation and observed image overlap."""
    route = Route()
    valid = ref.valid(time)
    poses = np.empty((len(time), 4, 4))
    poses[valid] = interpolate(ref.time, ref.wl, time[valid]) @ np.linalg.inv(ref.cl[0])
    anchors = [r["frame"] for r in rows if r["maps"]]
    events = [e for e in edges if e["arm"] == "frozen" and e["shortlist"]]
    cases = []
    for e in events:
        i = e["frame"]
        if not valid[i]:
            continue
        true = []
        for j in anchors:
            if j >= i or not valid[j] or time[i] - time[j] < 35:
                continue
            if (
                np.linalg.norm(poses[j, :3, 3] - poses[i, :3, 3]) > 8
                or poses[j, :3, 2] @ poses[i, :3, 2] < 0.5
            ):
                continue
            if np.max(np.linalg.norm(route.p[j:i] - route.p[j], axis=1)) < 12:
                continue
            u, v = route.match(0, i, 0, j)
            if (
                len(u) >= 18
                and min(cv2.contourArea(cv2.convexHull(p.astype("f4"))) for p in (u, v))
                >= 0.05 * 336 * 252
            ):
                true.append(j)
        if true:
            retrieved = sorted(set(true).intersection(e["shortlist"]))
            cases.append(
                dict(
                    query=i,
                    eligible=true,
                    retrieved=retrieved,
                    at_scan_check=[q["anchor"] for q in e["tested"]],
                    accepted=e["loop"],
                )
            )
    return dict(
        candidate_queries=len(events),
        scorable=sum(bool(valid[r["frame"]]) for r in events),
        overlapping_queries=len(cases),
        hits=sum(bool(r["retrieved"]) for r in cases),
        cases=cases,
    )


def summarize(root, out):
    source = root / "route"
    main = json.loads((out / "scores.json").read_text())
    rows, receipt, _ = check(source)
    fixed = np.load(out / "body-trajectories.npz")
    time = fixed["time"]
    start = receipt["first_scored"]
    t = time[start:]
    ref = Reference()
    args = ref.args(t)
    estimates = {}
    gset = {}
    for name in ("witness", "graph", "conditioned", "return", "return-local8"):
        tracks = np.load(root / name / "tracks.npz")
        assert np.array_equal(time, tracks["time"])
        estimates[name] = {k: tracks[k] @ ref.cl[0] for k in tracks if k != "time"}
        gset[name] = {
            k: trajectory_metrics(p[start:], *args) for k, p in estimates[name].items()
        }
    proof = json.loads((root / "witness/verification.json").read_text())
    assert not set(proof["fit_scan_ids"]).intersection(proof["validation_scan_ids"])
    edges = json.loads((root / "graph/loops.json").read_text())
    retrieval = retrieval_audit(time, ref, edges, rows)
    scan_counts = {}
    loops = {}
    challenges = {}
    assert len(edges) == len(proof["candidates"]) == 3 * len(rows)
    for arm in ("frozen", "shared8", "local8"):
        evidence = [r for r in proof["candidates"] if r["arm"] == arm]
        events = [r for r in edges if r["arm"] == arm]
        scan_counts[arm] = dict(
            proposed=sum(r["proposed"] for r in evidence),
            accepted=sum(r["committed"] for r in evidence),
        )
        pred = [e for r in events for e in r["tested"] if e["accepted"]]
        assert len(pred) == sum(r["loop"] for r in events)
        for e in pred:
            a, b = e["anchor"], e["query"]
            assert (
                e["anchor"] in next(x for x in events if x["frame"] == b)["shortlist"]
                and time[b] - time[a] >= 35
                and proof["fit_scan_ids"][b] != proof["validation_scan_ids"][b]
            )
            if np.all(ref.valid(time[[a, b]])):
                wc = interpolate(ref.time, ref.wl, time[[a, b]]) @ np.linalg.inv(
                    ref.cl[0]
                )
                front = fixed["fast"][[a, b]] @ np.linalg.inv(ref.cl[0])
                e["FAST_relative_error_m_deg"] = rel_error(
                    np.linalg.inv(wc[0]) @ wc[1], np.linalg.inv(front[0]) @ front[1]
                )
                e["TLS_relative_error_m_deg"] = rel_error(
                    np.linalg.inv(wc[0]) @ wc[1], e["factor"]
                )
        loops[arm] = dict(
            queries=sum(bool(r["shortlist"]) for r in events),
            verified=sum(len(r["tested"]) for r in events),
            factors=pred,
        )
        measurements = {k: [] for k in ("init", "raw", "guarded")}
        cases = [r for r in proof["challenge"] if r["arm"] == arm]
        for r in cases:
            a, b = r["anchor"], r["frame"]
            if not np.all(ref.valid(time[[a, b]])):
                continue
            wc = interpolate(ref.time, ref.wl, time[[a, b]]) @ np.linalg.inv(ref.cl[0])
            truth = np.linalg.inv(wc[0]) @ wc[1]
            old = fixed["fast"][a] @ np.linalg.inv(ref.cl[0])
            for k in measurements:
                measurements[k].append(rel_error(truth, np.linalg.inv(old) @ r[k]))
        challenges[arm] = dict(
            tested=len(cases),
            scored=len(measurements["init"]),
            accepted=sum(r["committed"] for r in cases),
            mean_m_deg={
                k: np.mean(v, axis=0).tolist() for k, v in measurements.items()
            },
        )
    training = json.loads((root / "conditional-training/training.json").read_text())
    nearby = json.loads((root / "conditioned/geometry.json").read_text())
    conditioned_loops = json.loads((root / "conditioned/loops.json").read_text())
    learned = {}
    for arm in ("frozen_trained", "shared_uniform", "shared_trained"):
        records = [r for r in nearby if r["arm"] == arm]
        timeline = [r for r in conditioned_loops if r["arm"] == arm]
        assert timeline and len(records) > 0
        learned[arm] = dict(
            frames=len(records),
            rays=sum(r["rays"] for r in records),
            native_depth_mae_m=float(np.mean([r["base_mae"] for r in records])),
            refined_depth_mae_m=float(np.mean([r["refined_mae"] for r in records])),
            loops=sum(r["loop"] for r in timeline),
        )

    def check_return_group(case, bank):
        returns = json.loads((root / case / "events.json").read_text())
        history = json.loads((root / case / "trace.json").read_text())
        rerun = {}
        native = estimates["graph"][bank]
        max_control_delta = float(
            np.linalg.norm(
                (native - estimates[case]["reference"])[:, :3, 3], axis=1
            ).max()
        )
        for arm in ("reference", "context", "shared8", "token", "head"):
            hist = [r for r in history if r["arm"] == arm]
            assert len(hist) == len(rows)
            old = set()
            for rec in hist:
                assert all(
                    j in old and j < rec["frame"] for j in rec["edited_local_refs"]
                )
                for e in returns:
                    if (
                        rec["frame"] == e["frame"]
                        and arm != "reference"
                        and "skipped" not in e
                    ):
                        old.update([e["anchor"], e["frame"]])
            stop = returns[0]["frame"] + 1 if returns else len(time)
            a = estimates[case][arm][:stop]
            baseline = estimates[case]["reference"][:stop]
            assert np.array_equal(a, baseline)
            rerun[arm] = dict(
                accepted=sum(r["local_accepted"] for r in hist),
                post_max_translation_from_control_m=float(
                    np.linalg.norm(
                        (estimates[case][arm] - estimates[case]["reference"])[:, :3, 3],
                        axis=1,
                    ).max()
                ),
                revised_ref_reads=sum(len(r["edited_local_refs"]) for r in hist),
                loops=sum(r["loop_anchor"] is not None for r in hist),
                steps=[r["notes"][arm]["chosen"] for r in returns if "notes" in r]
                if arm in ("token", "head", "shared8")
                else [],
            )
        assert [(r["anchor"], r["frame"]) for r in returns] == [
            (r["anchor"], r["query"]) for r in loops[bank]["factors"]
        ]
        return returns, rerun, max_control_delta

    returns, rerun, max_control_delta = check_return_group("return", "frozen")
    local_returns, local_rerun, local_control_delta = check_return_group(
        "return-local8", "local8"
    )
    audit = root / "return-local8-audit"
    if audit.exists() and (audit / "trace.json").is_file():
        with (
            np.load(root / "return-local8/tracks.npz") as original,
            np.load(audit / "tracks.npz") as duplicate,
        ):
            assert all(
                np.array_equal(original[k], duplicate[k]) for k in original.files
            )
    else:
        audit = root / "return-local8"
    diagnostic = json.loads((audit / "trace.json").read_text())
    byarm = {}
    for arm in local_rerun:
        selected = [r for r in diagnostic if r["arm"] == arm and r.get("observation")]
        values = []
        for r in selected:
            i = r["frame"]
            if not ref.valid(time[[i - 1, i]]).all():
                continue
            o = r["observation"]
            true = interpolate(ref.time, ref.wl, time[[i - 1, i]])
            trel = np.linalg.inv(true[0]) @ true[1]
            previous = np.asarray(o["previous"]) @ ref.cl[0]

            def relative(T):
                return rel_error(trel, np.linalg.inv(previous) @ T @ ref.cl[0])

            values.append(
                dict(
                    frame=i,
                    reason=o["reason"],
                    prior_m_deg=relative(o["prior"]),
                    proposal_m_deg=relative(o["proposal"]),
                    witness=o["witness"],
                )
            )
        if local_returns and local_returns[0].get("notes"):
            assert values, "missing per-query audit for the reproduced return"
        byarm[arm] = dict(
            cases=values,
            proposed=sum(x["reason"] == "accepted" for x in values),
            voted_in=sum(r["local_accepted"] for r in selected),
        )
    (out / "return-pose-proposals.json").write_text(
        json.dumps(byarm, indent=2, allow_nan=False)
    )
    fastlog = np.loadtxt(
        Path(__file__).resolve().parents[1] / "runs/long-oxford/fast/poses.txt"
    )
    ids = np.searchsorted(fastlog[:, 0], time, side="right") - 1
    observed_frontend = dict(
        median_effective_lidar_features=float(np.median(fastlog[ids, 8])),
        effective_feature_tenth_percentile=float(np.quantile(fastlog[ids, 8], 0.10)),
        median_lidar_residual_m=float(np.median(fastlog[ids, 9])),
        median_position_covariance_trace_m2=float(np.median(fastlog[ids, 10])),
    )
    feature_rows = json.loads((root / "spatial-errors.json").read_text())
    split_mad = float(np.median([r["spatial_mad_log"] for r in feature_rows]))
    challenge_by_id = {(r["frame"], r["arm"]): r for r in proof["challenge"]}
    paired = []
    for f in feature_rows:
        i = f["frame"]
        j = i + 8
        if j >= len(time) or not np.all(ref.valid(time[[i, j]])):
            continue
        w = interpolate(ref.time, ref.wl, time[[i, j]])
        relative = np.linalg.inv(w[0]) @ w[1]
        pair = dict(**f, higher_spatial_dispersion=f["spatial_mad_log"] > split_mad)
        for k in ("shared8", "local8"):
            arm = fixed[k]
            pair[k + "_next8_m"] = rel_error(relative, np.linalg.inv(arm[i]) @ arm[j])[
                0
            ]
            c = challenge_by_id.get((i + 1, k))
            if c is not None:
                a = c["anchor"]
                if np.all(ref.valid(time[[a, i + 1]])):
                    cw = interpolate(
                        ref.time, ref.wl, time[[a, i + 1]]
                    ) @ np.linalg.inv(ref.cl[0])
                    anchor = fixed["fast"][a] @ np.linalg.inv(ref.cl[0])
                    pair[k + "_controlled_m"] = rel_error(
                        np.linalg.inv(cw[0]) @ cw[1], np.linalg.inv(anchor) @ c["raw"]
                    )[0]
        paired.append(pair)
    breakdown = []
    for high in (False, True):
        group = [r for r in paired if r["higher_spatial_dispersion"] == high]
        if not group:
            continue
        item = dict(higher_spatial_dispersion=high, count=len(group))
        for field in ("next8_m", "controlled_m"):
            subset = [
                r for r in group if "local8_" + field in r and "shared8_" + field in r
            ]
            if subset:
                diff = np.array(
                    [r["local8_" + field] - r["shared8_" + field] for r in subset]
                )
                item[field] = dict(
                    n=len(subset),
                    local_wins=int(np.sum(diff < -1e-8)),
                    tied=int(np.sum(abs(diff) <= 1e-8)),
                    mean_local_minus_shared_m=float(diff.mean()),
                    median_local_minus_shared_m=float(np.median(diff)),
                )
        breakdown.append(item)
    (out / "write-conditions.json").write_text(
        json.dumps(
            dict(split_mad=split_mad, paired=paired, groups=breakdown),
            indent=2,
            allow_nan=False,
        )
    )
    smoke = json.loads((root / "return-pair/write.json").read_text())
    query = json.loads((root / "return-pair/next-query.json").read_text())
    b, c = query["write_at"], query["query"]
    assert b + 1 == c and smoke["indices"][-1] == b and ref.valid(time[[b, c]]).all()

    def score_cam(obs):
        cam = obs["camera"]
        ts = np.array([time[b], obs["query_time"]])
        assert ref.valid(ts).all()
        wc = interpolate(ref.time, ref.wl, ts) @ np.linalg.inv(ref.cl[[0, cam]])
        truth_bc = np.linalg.inv(wc[0]) @ wc[1]
        prior_rel = np.linalg.inv(query["anchor_pose"])
        result = {"prior": rel_error(truth_bc, prior_rel @ obs["prior"])}
        for k, cc in obs["candidates"].items():
            result[k] = dict(
                proposed=cc["registration"]["accepted"],
                reason=cc["registration"]["reason"],
                raw_m_deg=rel_error(truth_bc, prior_rel @ cc["raw"]),
                guarded_m_deg=rel_error(truth_bc, prior_rel @ cc["guarded"]),
            )
        return result

    probe = score_cam(query)
    overlap_probe = score_cam(query["strongest_overlap"])
    journals = {}
    repeated = 0
    matching = 0
    for attempt in sorted(source.glob("journal-*.jsonl")):
        for line in attempt.read_text().splitlines():
            r = json.loads(line)
            i = r["frame"]
            for stage in ("maps", "revisions"):
                for ob in r.get(stage, {}).values():
                    ob.pop("file", None)
            if i in journals:
                repeated += 1
                matching += int(journals[i] == r)
            journals[i] = r
    (out / "return-writes.json").write_text(
        json.dumps(
            dict(frozen=returns, local8=local_returns), indent=2, allow_nan=False
        )
    )
    shutil.copyfile(
        root / "conditional-training/training.json", out / "reader-training.json"
    )
    shutil.copyfile(root / "conditional-training/reader.pt", out / "reader.pt")
    # Absolute bit comparisons use two independently launched, identically configured CPU containers.
    pilot = np.load(root / "coverage-check/tracks.npz")
    raw = np.load(source / "tracks.npz")
    prefix = {k: bool(np.array_equal(pilot[k], raw[k][: len(pilot[k])])) for k in pilot}
    extra = dict(
        metrics=gset,
        conditioned_readout=learned,
        verified_return_write=rerun,
        local8_return_write=local_rerun,
        after_write_proposals=byarm,
        local8_repeat_max_translation_m=local_control_delta,
        verified_return_pairs=[[v["anchor"], v["frame"]] for v in returns],
        repeat_reference_max_translation_m=max_control_delta,
        manual_pair_smoke=smoke,
        manual_next_query=probe,
        frontend_observations=observed_frontend,
        manual_view_with_overlap=overlap_probe,
        resume_duplicate_frames=[matching, repeated],
        write_conditions=breakdown,
        scan_validation=scan_counts,
        loops=loops,
        controlled_input=challenges,
        retrieval_audit=retrieval,
        identical_pilot_prefix=prefix,
    )
    (out / "validation.json").write_text(json.dumps(extra, indent=2, allow_nan=False))
    (out / "loop-factors.json").write_text(json.dumps(loops, indent=2, allow_nan=False))
    np.savez_compressed(
        out / "validated-trajectories.npz",
        time=time,
        **{f"{m}_{k}": v for m, aa in estimates.items() for k, v in aa.items()},
    )
    with (out / "registration.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "frame",
                "arm",
                "accepted",
                "reason",
                "old_frames",
                "fit_rgb",
                "fit_lidar",
                "val_rgb",
                "val_lidar",
                "proposed_m",
                "proposed_deg",
            ]
        )
        for row in rows:
            for k, d in row["read"].items():
                writer.writerow(
                    [
                        row["frame"],
                        k,
                        int(d["accepted"]),
                        d["reason"],
                        " ".join(map(str, d["references"])),
                        *d["train"],
                        *d["hold"],
                        d.get("correction_m", ""),
                        d.get("correction_deg", ""),
                    ]
                )
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained")
    view = t[args[0]] - t[0]
    for ax, curves in zip(
        axs,
        [
            {
                "FAST-LIO2": fixed["fast"],
                "Frozen": fixed["joint"],
                "Shared 8D": fixed["shared8"],
                "Local 8D": fixed["local8"],
            },
            {
                "FAST-LIO2": fixed["fast"],
                "Frozen + scan check": estimates["witness"]["frozen"],
                "Shared 8D + scan check": estimates["witness"]["shared8"],
                "Spatial 8D + loop graph": estimates["graph"]["local8"],
            },
        ],
    ):
        for label, p in curves.items():
            ax.plot(view, errors(ref, p[start:], t), label=label, lw=1.4)
        ax.set_ylabel("First-pose aligned error (m)")
        ax.grid(alpha=0.2)
        ax.legend(ncol=2, fontsize=8)
    axs[0].set_title("Local token-map tracking")
    axs[1].set_title("Independent scan validation and online loop graph")
    for event in loops["local8"]["factors"]:
        stamp = time[event["query"]] - t[0]
        axs[1].axvline(stamp, color="0.45", ls=":", lw=1)
        axs[1].text(stamp - 2, 0.06, "loop", ha="right", color="0.35", fontsize=8)
    axs[1].set_xlabel("Time since first scored camera frame (s)")
    fig.savefig(out / "drift.png", dpi=160)
    plt.close(fig)

    def trow(k, v, info):
        return f"| {LABEL[k]} | {v['ate_m']:.4f} | {v['end_m']:.4f} | {v['rpe10_m']:.4f} | {info} |"

    overall = main["segments"]["overall"]
    base = overall["metrics"]
    header = "| 方法 | ATE（m） | 终点误差（m） | 10 m RPE（m） | 接受的修正 |\n|---|---:|---:|---:|---:|"
    rawtable = "\n".join(
        [header]
        + [
            trow(
                k,
                base[k],
                main["registration"][k]["accepted"]
                if k in main["registration"]
                else "—",
            )
            for k in (
                "fast",
                "pin10_causal",
                "rgb",
                "lidar",
                "joint",
                "shared8",
                "local8",
            )
        ]
    )
    wtable = "\n".join(
        [header]
        + [
            trow(k, gset["witness"][k], f"{v['accepted']} / {v['proposed']}")
            for k, v in scan_counts.items()
        ]
    )
    ld = "\n".join(
        f"| {LABEL[k]} | {v['queries']} | {len(v['factors'])} | {gset['graph'][k]['ate_m']:.4f} | {gset['graph'][k + '_final']['ate_m']:.4f} | {gset['graph'][k]['end_m']:.4f} |"
        for k, v in loops.items()
    )
    ch = "\n".join(
        f"| {LABEL[k]} | {v['scored']} | "
        + " | ".join(
            f"{v['mean_m_deg'][s][0]:.4f} m / {v['mean_m_deg'][s][1]:.3f}°"
            for s in ("init", "raw", "guarded")
        )
        + " |"
        for k, v in challenges.items()
    )
    cond_rows = "\n".join(
        f"| {LABEL[k]} | {v['native_depth_mae_m']:.3f} → {v['refined_depth_mae_m']:.3f} | {v['loops']} | {gset['conditioned'][k]['ate_m']:.4f} | {gset['conditioned'][k]['end_m']:.4f} |"
        for k, v in learned.items()
    )
    event_rows = "\n".join(
        f"| {LABEL[k]} | {v['revised_ref_reads']} | {v['loops']} | {gset['return'][k]['ate_m']:.4f} | {gset['return'][k]['end_m']:.4f} |"
        for k, v in rerun.items()
    )
    local_event_table = "\n".join(
        f"| {LABEL[k]} | {v['steps']} | {v['revised_ref_reads']} | {v['post_max_translation_from_control_m'] * 1000:.3f} | {gset['return-local8'][k]['ate_m']:.4f} | {gset['return-local8'][k]['end_m']:.4f} |"
        for k, v in local_rerun.items()
    )
    indoor_rows = "\n".join(
        f"| {k} | {len(training['buildings'][k])} | {v['base'][0]:.3f} | {v['uniform'][0]:.3f} | {v['trained'][0]:.3f} | {v['base'][1]:.4f} → {v['trained'][1]:.4f} |"
        for k, v in training["metrics"].items()
        if k in ("test", "hmtest")
    )
    cond_table = "\n".join(
        f"| {'较高' if r['higher_spatial_dispersion'] else '较低'} | {r['count']} | {r['next8_m']['local_wins']} / {r['count']} | {1000 * r['next8_m']['mean_local_minus_shared_m']:+.2f} | {1000 * r['controlled_m']['mean_local_minus_shared_m']:+.2f} |"
        if "controlled_m" in r
        else f"| {'较高' if r['higher_spatial_dispersion'] else '较低'} | {r['count']} | {r['next8_m']['local_wins']} / {r['count']} | {1000 * r['next8_m']['mean_local_minus_shared_m']:+.2f} | — |"
        for r in breakdown
    )
    probetable = "\n".join(
        f"| cam{cam} | {LABEL[k]} | {v['reason']} | {v['raw_m_deg'][0] * 1000:.2f} | {v['raw_m_deg'][1]:.3f} | {v['guarded_m_deg'][0] * 1000:.2f} |"
        for cam, arm in {
            0: probe,
            query["strongest_overlap"]["camera"]: overlap_probe,
        }.items()
        for k, v in arm.items()
        if k != "prior"
    )
    audit_table = "\n".join(
        f"| {LABEL[k]} | {len(v['cases'])} | {v['proposed']} | {v['voted_in']} | {1000 * np.mean([p['prior_m_deg'][0] for p in v['cases']]):.2f} | {1000 * np.mean([p['proposal_m_deg'][0] for p in v['cases']]):.2f} |"
        for k, v in byarm.items()
        if v["cases"]
    )
    confirm = main["writes"]
    dt = np.median(np.diff(time))
    best = min(["joint", "shared8", "local8"], key=lambda k: base[k]["ate_m"])
    bestg = min(loops, key=lambda k: gset["graph"][k]["ate_m"])
    factor_text = ""
    for edge in loops["local8"]["factors"]:
        front = edge["FAST_relative_error_m_deg"]
        measured = edge["TLS_relative_error_m_deg"]
        factor_text += f"第 {edge['anchor']}→{edge['query']} 帧回环相对 TLS 的平移误差为 {100 * measured[0]:.2f} cm，FAST-LIO2 对同一段的误差为 {100 * front[0]:.2f} cm。两者转角误差分别为 {measured[1]:.3f}° 和 {front[1]:.3f}°。"
    page = f"""# 用历史 token 表面做 RGB–LiDAR 联合定位

Oxford Spires Observatory Quarter 01，全段 {len(time)} 个同步相机帧，TLS 评分覆盖 {overall["scored"]} 个关键帧、{overall["distance_m"]:.1f} m。三种直接用 token 地图连续定位的方法中，{LABEL[best]} 的 ATE 最低（{base[best]["ate_m"]:.4f} m），FAST-LIO2 为 {base["fast"]["ate_m"]:.4f} m。通过保留扫描验收并开启全局图后，{LABEL[bestg]} 的在线 ATE 是 {gset["graph"][bestg]["ate_m"]:.4f} m。单条路线上的方法排序不能外推到其他路线。

**对架构的判断。** 历史 token 经 RGB 和激光写入后能改变旧地点的表面，也能改变回环位姿。在分区地图上启用回环，终点误差从 {base["fast"]["end_m"] * 100:.2f} cm 变为 {gset["graph"]["local8"]["end_m"] * 100:.2f} cm，在线 ATE 从 {base["fast"]["ate_m"] * 100:.2f} cm 变为 {gset["graph"]["local8"]["ate_m"] * 100:.2f} cm。{factor_text}传感器对不同运动方向提供的信息不同。回环后再改地图的独立对照中，读过改写表面的后续帧没有发布额外位姿修正。该路线支持保留共享 8 维作为基线，尚无证据支持默认使用分区 TTT 来降低整段漂移。

## 地图与时间顺序

地图保存真实 LingBot 四层解码输入 token。按 FP16 落盘后用原权重以 FP32 解码米制深度、三维点与法向。历史激光提供尺度及有效表面掩码，本帧激光直接到这些解码出的表面做点到平面配准，图像匹配提供三维点到像素重投影约束。每帧先对齐过去最多三个已提交关键帧，再提交本帧地图。采用单路标定相机 cam0，主配准只使用其视场内的激光。未调用 PIN 的地图、SDF、跟踪或优化器。PIN 的 10 Hz 原生在线轨迹仅在评分时作为不同采样率的参考基线。

每 16 个新相机帧以两个已有视角建立局部坐标和尺度。共享或分区 TTT 在局部第五个视角，用已估计的位姿、RGB 重投影及激光深度校正第 12 个全局块的历史 patch token，重建历史 K/V 并重新解码旧锚点。冻结分支对同一旧锚点也做原生双视图重计算。所有持续输入的位姿只使用 FAST-LIO2 估计值和本分支历史输出。共享写入触发 {confirm["shared8"]["chosen"]}/{confirm["shared8"]["opportunities"]} 次，分区 {confirm["local8"]["chosen"]}/{confirm["local8"]["opportunities"]} 次。旧锚点重新解码的深度相对冻结模型分别改变 {confirm["shared8"]["different_anchor_depth"]} 和 {confirm["local8"]["different_anchor_depth"]} 次。共享模式后续查询读取修订版锚点 {main["revised_reference_reads"]["shared8"]} 次。重启后用持久化 token 重新解码的校验与原深度逐位一致。主回放曾达到容器内存限额，从封存窗口接续。两次均算到的 {repeated} 帧中，{matching} 帧的配准、写入和解码校验值完全相同。

## 直接使用 token 表面，关闭回环

{rawtable}

ATE 采用纯刚性对齐，终点仅对齐评测起点。各组在没有足够覆盖、系统退化或留出的 RGB／LiDAR 残差不支持时退回传播位姿。RGB、LiDAR 单模态描述的是当前帧参与优化的残差，两者共用同一个已作米制标定的历史地图。FAST-LIO2 在相机对应最近一次更新中使用的有效激光特征数量中位数为 {observed_frontend["median_effective_lidar_features"]:.0f}，第 10 百分位为 {observed_frontend["effective_feature_tenth_percentile"]:.0f}。融合求解把里程计用作初值。没有独立标定其增量协方差与视觉表面误差的相关性。相机采样中位间隔 {dt:.2f} s。10 Hz 输出按时间使用最近一次已就绪关键帧的 map←odom 校正。将 FAST-LIO2 位姿插值到曝光时刻需要等下一条里程计，等待中位数 {main["high_rate"]["interpolation_wait_seconds"]["median"] * 1000:.1f} ms、最长 {main["high_rate"]["interpolation_wait_seconds"]["maximum"] * 1000:.1f} ms。此处只模拟测量时序，没有将 CPU 运行延时计入上机闭环。

## 同一张地图，加一道物理观测验收

在每个相机时刻预留另一圈物理激光，使用的扫描编号与慢后端拟合和建图的扫描编号全程不相交。比较候选位姿和原里程计初值在过去预留扫描上的几何误差，按方位分区决定是否采纳。验收只做否决，未通过时继续使用传播位姿。FAST-LIO2 本身读过原始激光流，因此这次验收与慢后端的拟合观测分开，但并非独立于 FAST-LIO2。

{wtable}

## 第一次回访和全局图

用局部首次提交的冻结 token 生成固定检索描述符，不使用 TLS。检索限定为已经过 35 秒且中途离开过 12 m 的历史锚点，最多六个候选。用旧 token 表面和本帧 SIFT 对应初始化 PnP，随后调用与普通跟踪相同的 RGB–LiDAR 配准器。经留出对应和另一圈激光验证，才把该关键帧相对位姿加入 iSAM2。全局图更新旧锚位姿，下一帧的局部定位和回环验证读取更新后的坐标。没有使用已有 PIN 回环或先前标注的三次回访事件。回环边标准差取 0.30 m、3°，里程计按时间缩放为 0.04 m、0.2° 每根号秒，属于实验假设。

| 地图 | 查询中有历史候选 | 接受回环 | 在线 ATE（m） | 最后一张图 ATE（m） | 在线终点误差（m） |
|---|---:|---:|---:|---:|---:|
{ld}

冻结检索的独立诊断只在推理结束后打开 TLS。在有候选、也有参考的 {retrieval["scorable"]} 帧中，有 {retrieval["overlapping_queries"]} 帧满足预设的地点机会定义（距旧锚 ≤8 m，朝向夹角 ≤60°，至少 18 个图像匹配且覆盖两幅图各 5%）。其中 {retrieval["hits"]} 帧的前六名里确实有合格旧锚。这个分母强调物理重叠。用相机无法确认的真回访也可能存在。

各组共享同一条已封存地图生成记录。冻结地图与位姿写入无关。两个 TTT 地图的梯度由各自主试验的因果轨迹产生。验收与全局图回放会重新求当前位姿、移动锚点，但不会因图校正再次训练旧 token。本次各轨迹使用同一台工作站的 CPU，未实测 GPU 实时性能。

## 回访触发的写回和下一帧定位

在独立回放中打开回访触发写入。共同的参照分支用冻结地图自主检索和验证，每次确认回访后，将旧锚点、当次 RGB、LiDAR 和图优化位姿交给各组。冻结上下文、共享 8 维、分区 8 维和 DPT 各自重新解码旧锚与到访关键帧，新版本从下一帧起才可用于定位。普通帧继续使用米制地图配准。后续回访的触发时间和候选来自参照分支，各方法用自己的历史几何复核因子并更新自己的轨迹。这样可在同一回访机会下比较写入方式。独立参照重复与上述冻结图的最大平移差 {max_control_delta * 1000:.4f} mm。

自主通过验收 {len(returns)} 次，产生可写上下文 {sum("notes" in v for v in returns)} 次。回访前各轨迹逐元素相同。实际回访时刻、所选步数与旧锚深度变化保存在 [回访写入记录](return-writes.json)。另外用已知同相机重叠帧 36 和 217 逐模块测试写图接口，该对未被强制送入路线的位姿图。零自动回访时，相同的轨迹只能说明写入没有触发。

| 地图操作 | 后续局部查询读到改写锚点的总次数 | 回环边 | 在线 ATE（m） | 终点误差（m） |
|---|---:|---:|---:|---:|
{event_rows}

### 由分区地图验证的真实回访

另一次回放将触发器换成上述分区地图的全部已验证回访，同一规则重新检索、配准、验收和优化。在得到主试验结果后增加这项对照。写入门限、轨迹和候选名单均沿用上面的算法。复现的旧锚和到访帧为 {[(e["anchor"], e["frame"]) for e in local_returns]}。控制组相对原分区图的最大全程平移差 {local_control_delta * 1000:.4f} mm。各组到写入时刻为止的轨迹逐元素相同。写入发生在回环已经入图之后，回环边本身的收益和其后更新地图的收益可以分别查看。这里的冻结比较指在该回访时冻结，所有组都继承之前的分区地图。

| 回访时采取的操作 | 选中梯度步数 | 后续局部读取更新后锚点次数 | 相对同图无写入对照最大轨迹差（mm） | 在线 ATE（m） | 终点误差（m） |
|---|---|---:|---:|---:|---:|
{local_event_table}

在读到回访地图的这些查询上，用 TLS 评价从前一帧到当前帧的相对平移。所有组同一时刻使用相同的初值。未形成候选的帧沿用初值计入均值。逐帧的传感器验收理由及转角误差保存在 [回访后位姿候选](return-pose-proposals.json)。

| 操作 | 评测帧数 | 形成候选 | 激光采纳 | 初值平均误差（mm） | 候选平均误差（mm） |
|---|---:|---:|---:|---:|---:|
{audit_table}

已知重叠帧 36→217 的写入不会读到第 218 帧。封存相应的旧锚点与第 217 帧表面后，在同一张第 218 帧图像、同一圈 LiDAR 及同一个 FAST-LIO2 初值上，各组重新估计位姿。单次 B→C 相对平移的起始误差为 {probe["prior"][0] * 1000:.2f} mm。两次曝光间相机约转过 126°。另用同一曝光组三路物理相机对 A/B 的冻结 SIFT 匹配数（{query["matches"]}）选出仍看得见旧地点的一路，重复相同测试，验证旧地图的可见性。各方法看到的图像、LiDAR 和初值在各自相机组内固定，多相机仅用于这项定点诊断。

| C 的相机 | 第 217 帧的处理 | 配准验收 | C 相对平移误差（mm） | C 相对转角误差（°） | 经保留扫描验收的平移误差（mm） |
|---|---|---|---:|---:|---:|
{probetable}

## 用相对位姿读多视图地图

取已发布的相邻关键帧，按当前估计的相对位姿将它们的三维表面投回目标视角，遮挡时保留近表面。一个 {training["parameters"]} 参数的注意力读出器在本视角与最多两个邻视角间分配权重，用 token 相似度、RGB、视角、深度和激光一致性读取米制表面。位姿图更新后，相对位姿变化会触发重新读取。这里借用了 SLAMFormer-∞ 的位姿条件读图思路，采用独立训练的小网络。未使用该论文的模型权重。地图可按关键帧视角查询深度和表面，尚不支持任意三维位置的连续 SDF 查询。

用五栋 MP3D 建筑的 {training["examples"]["train"]} 组监督样本训练，另两栋选轮次，Oxford 全程不参与训练选型。下表深度是测试建筑等权的、双视图有效重叠区域 MAE。位姿诊断使用模拟真值产生可见像素对应，在真实相对位姿处做一步可微求解，数值为平移米数与转角弧度之和，仅作训练诊断。

| 独立模拟测试 | 建筑 | 原深度（m） | 等权读取（m） | 学习读取（m） | 位姿诊断原值 → 学习 |
|---|---:|---:|---:|---:|---:|
{indoor_rows}

Oxford 每四帧在地图刚提交时留出另一圈实际扫描，以相同投影像素比较原深度和多视图深度，逐帧等权。配准和回环也实际使用读出的表面。冻结和共享的原生图数值见上面的回环表。

| 读取方式 | 保留激光深度 MAE 原值 → 读取后（m） | 回环边 | 在线 ATE（m） | 终点误差（m） |
|---|---:|---:|---:|---:|
{cond_rows}

## 位姿初值有误差时

每隔 8 帧选取一个新查询，在共同的 FAST-LIO2 初值上人为加入交替方向的 15 cm 横移和 0.8° 转角。冻结相同的历史锚位姿，对同一图像和扫描独立求解。表中是相对于最近旧锚的 TLS 相对平移和旋转平均误差，包含拒绝并退回初值的样本。该结果衡量捕获有偏初值的能力，完整连续轨迹的实际漂移见上表。

| 地图 | 有 TLS 的查询 | 有偏初值 | 联合配准后 | 额外激光验收后 |
|---|---:|---:|---:|---:|
{ch}

## 什么情况下分区写入优于共享 8 维

在每个写入时刻 B，只用冻结图和参与拟合的激光，计算视场 4×3 区块内的深度对数误差中位数。用各区块中位数的绝对中位差衡量误差是否随位置变化。按全路线这些可观测数值的中位数（{split_mad:.4f}）分组。主结果考察相同 B 至 B+8 的相对平移误差。另在 B+1 对同一有偏初值做独立单帧配准。表内带符号差均为分区减共享，负值有利于分区。分组是探索性诊断，样本来自同一路线。相邻误差的空间变化也可能来自遮挡或测距噪声。

| B 帧误差空间变化 | 有参考窗口 | 分区后续 8 帧胜数 | 后续 8 帧平均差（mm） | 同初值单帧平均差（mm） |
|---|---:|---:|---:|---:|
{cond_table}

![真实路线逐帧漂移](drift.png)

[逐帧配准记录](registration.csv) · [轨迹、写入与前缀对照](scores.json) · [验证与回环指标](validation.json) · [实际回环因子](loop-factors.json)
"""
    (out / "RESULTS.md").write_text(page)
    with (out / "writes.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "frame",
                "arm",
                "step",
                "lidar_gradient_norm",
                "rgb_gradient_norm",
                "heldout_before",
                "heldout_after",
                "changed_historical_surface",
            ]
        )
        for row in rows:
            for arm, write in row["writes"].items():
                trace = write.get("trace", [])
                w.writerow(
                    [
                        row["frame"],
                        arm,
                        write["chosen"],
                        write.get("grad_lidar"),
                        write.get("grad_rgb"),
                        trace[0]["joint"] if trace else None,
                        trace[write["chosen"]]["joint"] if trace else None,
                        row["revisions"][arm]["depth_sha"]
                        != row["revisions"]["frozen"]["depth_sha"],
                    ]
                )
    project = Path(__file__).resolve().parents[1]
    artifacts = [
        out / f
        for f in (
            "scores.json",
            "validation.json",
            "body-trajectories.npz",
            "validated-trajectories.npz",
            "published-10hz.npz",
            "registration.csv",
            "writes.csv",
            "loop-factors.json",
            "reader.pt",
            "reader-training.json",
            "write-conditions.json",
            "return-writes.json",
            "return-pose-proposals.json",
        )
    ]
    inputs = [
        source / "frames.jsonl",
        source / "receipt.json",
        root / "graph/loops.json",
        root / "conditioned/geometry.json",
        root / "conditioned/loops.json",
        root / "return/trace.json",
        root / "return/events.json",
        root / "return-local8/events.json",
        root / "return-local8/trace.json",
        audit / "trace.json",
        root / "return-pair/write.json",
        root / "return-pair/next-query.json",
        root / "witness/verification.json",
        project / "runs/long-oxford/fast/poses.txt",
        project / "runs/long-oxford/raw/cam-lidar-imu.yaml",
        project / "runs/long-oxford/raw/gt-tum.txt",
    ]
    sources = sorted(Path(__file__).resolve().parent.glob("*.py"))
    manifest = dict(
        files={
            str(p.resolve().relative_to(project)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in inputs + sources + artifacts
        },
        lingbot_commit=subprocess.check_output(
            [
                "git",
                "-C",
                str(project / "third_party/lingbot-map"),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip(),
        checkpoint_record=(project / "reports/weight-sha256.txt")
        .read_text()
        .splitlines()[0],
        latent_archive_bytes=sum(
            p.stat().st_size for p in (source / "maps").glob("*.npz")
        ),
        common_prefix=prefix,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summarize(a.root, a.out)
