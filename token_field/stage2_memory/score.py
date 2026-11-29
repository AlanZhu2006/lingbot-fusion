"""Evaluator-only reference poses, frozen gauges and S2-0 report."""

import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from token_field.stage0_lingbot_v2.math_utils import so3_angle_deg

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/stage2-s20-20261128"
ARCHIVE = ROOT / "runs/stage0-lingbot-v2-h200/stage0_lingbot_v2_results.tar"
ARCHIVE_CHECK = dict(
    scale=36.9493,
    rmse_m=1.3527,
    rpe10_m=0.5016,
    rpe10_deg=2.062,
    pairs=52,
    closure_m=0.4084,
    closure_deg=0.503,
)
READING = "If U12 or F24 changes the 36->300 relative pose error or the [290,352) suffix RMSE by >=20% relative to D (either direction), historical patch memory is pose-relevant in frozen LingBot v2 and S2-1 (explicit merge vs closed-form residual-V TTT at equal bytes) proceeds on that submap. If both change <20%, record the null as evidence about passive historical reads; the next mainline test is a place-conditioned read (retrieved submap pages only), not abandonment of memory."


def oq_truth(ids):
    with tarfile.open(ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar", "r:*") as tar:
        meta = json.load(tar.extractfile("manifest.json"))
    if list(ids) != meta["cam0"]:
        raise ValueError("prediction IDs differ from packet order")
    return np.array([meta["frames"][i]["T_world_cam"] for i in ids], dtype=np.float64)


def hilti_truth(sessions, stamps_ns):
    from .probe import HILTI, calibration

    calib, rect = calibration()
    cam0_cam1 = np.array(calib["cam0"]["T_cam_imu"]) @ np.linalg.inv(calib["cam1"]["T_cam_imu"])
    rect_inv = np.eye(4)
    rect_inv[:3, :3] = rect.T
    truth = np.full((len(stamps_ns), 4, 4), np.nan)
    for name in np.unique(sessions):
        gt = np.loadtxt(HILTI / f"groundtruth_all/floor_6_{name}_run_1.txt")
        stamps = stamps_ns.astype(np.float64) / 1e9
        mask = (sessions == name) & (stamps >= gt[0, 0]) & (stamps <= gt[-1, 0])
        times = stamps[mask]
        poses = np.tile(np.eye(4), (len(times), 1, 1))
        poses[:, :3, :3] = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(times).as_matrix()
        poses[:, :3, 3] = np.stack([np.interp(times, gt[:, 0], gt[:, i]) for i in (1, 2, 3)], axis=1)
        truth[mask] = poses @ cam0_cam1 @ rect_inv
    return truth


def fit(poses, truth):
    x, y = poses[:, :3, 3].astype(np.float64), truth[:, :3, 3].astype(np.float64)
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = [1, 1, np.sign(np.linalg.det(u @ vt))]
    r = ((u * sign) @ vt).T
    scale = float(s @ sign / np.square(a).sum())
    return dict(scale=scale, rotation=r.tolist(), translation=(y.mean(0) - scale * r @ x.mean(0)).tolist())


def apply(poses, gauge):
    r = np.array(gauge["rotation"])
    out = poses.astype(np.float64, copy=True)
    out[:, :3, 3] = gauge["scale"] * out[:, :3, 3] @ r.T + gauge["translation"]
    out[:, :3, :3] = r @ out[:, :3, :3]
    return out


def relative(poses, gt, i, j):
    e = np.linalg.inv(np.linalg.inv(gt[i]) @ gt[j]) @ np.linalg.inv(poses[i]) @ poses[j]
    return np.linalg.norm(e[..., :3, 3], axis=-1), so3_angle_deg(e[..., :3, :3])


def rms(x):
    return float(np.sqrt(np.square(x).mean())) if len(x) else None


def segment(p, g):
    distances = np.r_[0, np.linalg.norm(np.diff(g[:, :3, 3], axis=0), axis=1).cumsum()]
    j = np.searchsorted(distances, distances + 10)
    i = np.flatnonzero(j < len(g))
    m, deg = relative(p, g, i, j[i])
    return dict(
        frames=len(g),
        rmse_m=rms(np.linalg.norm(p[:, :3, 3] - g[:, :3, 3], axis=-1)),
        pairs=len(i),
        rpe10_m=rms(m),
        rpe10_deg=rms(deg),
    )


def oq_score(p, truth, gauge=None):
    if gauge is None:
        gauge = fit(p[:72], truth[:72])
    aligned = apply(p, gauge)
    m, deg = relative(aligned, truth, 36, 300)
    return dict(
        **segment(aligned[290:352], truth[290:352]),
        scale=gauge["scale"],
        closure_m=float(m),
        closure_deg=float(deg),
    )


def hilti_score(p, truth, sessions):
    a, b = sessions == sessions[0], sessions != sessions[0]
    valid = np.isfinite(truth).all(axis=(1, 2))
    gauge = fit(p[a & valid], truth[a & valid])
    pred = apply(p, gauge)
    out = dict(gauge=gauge, valid_A=int((a & valid).sum()))
    for name, mask in (("B", b), ("B_after64", b & (b.cumsum() > 64))):
        out[name] = segment(pred[valid & mask], truth[valid & mask])
    return out


def archive_values():
    with tarfile.open(ARCHIVE) as tar:
        with np.load(io.BytesIO(tar.extractfile("artifacts/oq01_A8.npz").read())) as f:
            return oq_score(f["poses_c2w"], f["truth"])


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def decision(arms):
    pct, triggers = {}, []
    for arm in ("U12", "F24"):
        pct[arm] = {}
        for k in ("rmse_m", "closure_m", "closure_deg"):
            delta = 100 * (arms[arm][k] - arms["D"][k]) / arms["D"][k]
            pct[arm][k] = delta
            if abs(delta) >= 20:
                triggers.append([arm, k])
    return dict(branch="S2-1" if triggers else "place-conditioned read", percent_vs_D=pct, triggers=triggers)


def attention_report(dataset):
    output = {}
    groups = {"camera": slice(0, 1), "registers": slice(1, 5), "patch_grid": slice(5, None)}
    with np.load(OUT / f"{dataset}_D_shadow_attention.npz") as f:
        d = f["values"]
    for arm in ("D", "U12", "F24"):
        values = d
        if arm != "D":
            with np.load(OUT / f"{dataset}_{arm}_attention.npz") as f:
                values = f["values"]
            if arm == "U12":
                values = np.concatenate([d[:, :12], values], axis=1)
        if values.shape[1:] != (24, 16, 21, 3) or not np.isfinite(values).all():
            raise ValueError(f"incomplete {dataset} {arm} diagnostics")
        output[arm] = {
            key: values[:, :, :, rows, :].mean(axis=(0, 3), dtype=np.float64).tolist()
            for key, rows in groups.items()
        }
    return output


def evaluated(dataset):
    from .probe import DATES

    result = dict(arms={})
    poses = {}
    with np.load(OUT / f"{dataset}_input.npz") as meta:
        if dataset == "oq01":
            gt = oq_truth(meta["ids"])
        else:
            sessions = meta["sessions"]
            gt = hilti_truth(sessions, meta["stamps_ns"])
    for arm in ("D", "U12", "F24"):
        if not (OUT / f"{dataset}_{arm}.json").exists():
            continue
        with np.load(OUT / f"{dataset}_{arm}.npz") as f:
            p = poses[arm] = f["poses_c2w"]
        stats = json.loads((OUT / f"{dataset}_{arm}.json").read_text())
        if dataset == "oq01":
            if arm == "D":
                result["gauge"] = fit(p[:72], gt[:72])
            stats["score"] = oq_score(p, gt, result["gauge"])
            stats["pre_eviction_max_abs_vs_D"] = float(np.abs(p[:72] - poses["D"][:72]).max())
        else:
            stats["score"] = hilti_score(p, gt, sessions)
            mask = (sessions == DATES[1]) & np.isfinite(gt).all(axis=(1, 2))
            shuffled = gt.copy()
            shuffled[mask] = gt[mask][::-1]
            permuted = hilti_score(p, shuffled, sessions)
            stats["B_truth_reversal"] = dict(
                frozen_gauge_identical=permuted["gauge"] == stats["score"]["gauge"],
                rmse_m=permuted["B"]["rmse_m"],
                predictions_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
            )
        result["arms"][arm] = stats
    if dataset == "oq01":
        if (OUT / "oq01_D_check.json").exists():
            result["D_check"] = json.loads((OUT / "oq01_D_check.json").read_text())
        if (OUT / "short_reference.json").exists():
            result["never_evict_reference"] = json.loads((OUT / "short_reference.json").read_text())
        if len(result["arms"]) == 3:
            result["decision"] = decision({arm: a["score"] for arm, a in result["arms"].items()})
    shadow_check = OUT / f"{dataset}_shadow_check.json"
    if not shadow_check.exists():
        return result
    result["shadow_pose_check"] = json.loads(shadow_check.read_text())
    if result["shadow_pose_check"]["max_abs_pose_vs_D"] != 0 or len(result["arms"]) < 3:
        return result
    result["attention_by_layer_head"] = attention_report(dataset)
    if dataset == "oq01":
        replay = {}
        with np.load(OUT / "oq01_D_shadow.npz") as f:
            for key, pages in (("near", (30, 46)), ("far", (100, 116))):
                p = poses["D"].copy()
                p[300] = f[key][0]
                aligned = apply(p, result["gauge"])
                m, deg = relative(aligned, gt, 36, 300)
                replay[key] = dict(
                    pages=pages,
                    closure_m=float(m),
                    closure_deg=float(deg),
                    position_error_m=float(np.linalg.norm(aligned[300, :3, 3] - gt[300, :3, 3])),
                    nearest_source_gt_m=float(
                        np.linalg.norm(gt[slice(*pages), :3, 3] - gt[300, :3, 3], axis=1).min()
                    ),
                )
            a, b = f["near"][0], f["far"][0]
            replay["between_predictions"] = dict(
                m=float(result["gauge"]["scale"] * np.linalg.norm(a[:3, 3] - b[:3, 3])),
                deg=float(so3_angle_deg(a[:3, :3].T @ b[:3, :3])),
            )
        result["place_replay"] = replay
    return result


def build_report(status):
    from .probe import HF_TREE, JUNE_BYTES, DATES, bag, OQ_SHA, SHA
    from .stream import sample_rows

    size = bag(DATES[0]).stat().st_size
    report = dict(
        status=status,
        reading=READING,
        checkpoint_expected_sha256=SHA,
        oq_packet_sha256=OQ_SHA,
        archive_rescore=archive_values(),
        audit_rounded=ARCHIVE_CHECK,
        june_bag=dict(bytes_observed=size, bytes_hf=JUNE_BYTES, eligible=size == JUNE_BYTES, source=HF_TREE),
        diagnostics=dict(
            rows=sample_rows(18, 32),
            raw_axes=["frame", "layer", "head", "query", "statistic"],
            statistics=["all_retired_mass", "source_retired_mass", "output_l2"],
            summary_axes=["layer", "head", "statistic"],
            sources={"oq01": "30..45 inclusive", "hilti": "session A retired patches"},
            source_mass_denominator="all visible tokens in the full counterfactual",
            query_groups=["camera", "four registers", "4x4 cell-center patch queries"],
            protocol="D counterfactual from a separate full-storage D replay, U12 lower layers shared with it. "
            "Frame 300 reads 16 extra pages in layers 12..23 from identical pre-step D state.",
            resource_scope="Per-arm CUDA allocator peaks include weights and inline instrumentation. "
            "Wall time includes prepared RGB transfer, GPU work, pose download and inline diagnostics. "
            "D shadow and short reference are timed separately from the three arms.",
        ),
    )
    report["source_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "token_field/stage2_memory").rglob("*.py"))
    }
    for dataset in ("oq01", "hilti"):
        if (OUT / f"{dataset}_D.json").exists():
            report[dataset] = evaluated(dataset)
    for key in ("input_fixture", "preflight"):
        if (OUT / f"{key}.json").exists():
            report[key] = json.loads((OUT / f"{key}.json").read_text())
    report["branch"] = report.get("oq01", {}).get("decision", {}).get("branch", "undetermined")
    if (OUT / "checkpoint.log").exists():
        report["checkpoint_monitor"] = (OUT / "checkpoint.log").read_text().splitlines()
    if "place_replay" in report.get("oq01", {}) and (
        size != JUNE_BYTES or "attention_by_layer_head" in report.get("hilti", {})
    ):
        report["status"] = "complete"
    write_json(OUT / "s20_report.json", report)
    rows = [
        "# S2-0 historical patch memory diagnostic",
        "",
        report["status"],
        "",
        READING,
        "",
        "## OQ01",
        "",
        "The common Sim(3) uses frames [0,72). Both endpoints of each 10 m RPE pair lie inside [290,352).",
        "",
        "| Trajectory | Scale | Suffix RMSE (m) | RPE10 (m / °) | Pairs | 36→300 (m / °) | Alloc / reserved (GiB) | ms/frame |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def trajectory_row(name, s, resource):
        rows.append(
            f"| {name} | {s['scale']:.4f} | {s['rmse_m']:.4f} | {s['rpe10_m']:.4f} / {s['rpe10_deg']:.3f} | {s['pairs']} | "
            f"{s['closure_m']:.4f} / {s['closure_deg']:.3f} | {resource} |"
        )

    trajectory_row("Archived D, CPU re-score", report["archive_rescore"], "— | —")
    for arm in ("D", "U12", "F24"):
        if arm in report.get("oq01", {}).get("arms", {}):
            data = report["oq01"]["arms"][arm]
            trajectory_row(
                arm,
                data["score"],
                f"{data['peak_allocated_bytes'] / 2**30:.3f} / {data['peak_reserved_bytes'] / 2**30:.3f} | {data['ms_frame']:.2f}",
            )
        else:
            rows.append(f"| {arm} | — | — | — | — | — | — | — |")
    oq = report.get("oq01", {})
    if "D_check" in oq:
        rows += [
            "",
            "The local D deviations from the audit's rounded values are "
            + json.dumps(oq["D_check"]["deviations"])
            + ".",
        ]
    if "never_evict_reference" in oq:
        rows += [
            "",
            "The 80-frame BF16 never-evict reference gave a maximum absolute pose-matrix difference of "
            f"{oq['never_evict_reference']['bf16_pose_max_abs']:.6g}. ",
        ]
    if "F24" in oq.get("arms", {}):
        checks = np.array(oq["arms"]["F24"]["frame72_split_checks_by_layer"]).max(0)
        rows.append(
            f"At the first eviction the maximum sampled output differences were {checks[0]:.6g} (FP32 split/dense), "
            f"{checks[1]:.6g} (BF16 split/dense), and {checks[2]:.6g} (BF16/FP32 dense)."
        )
    if "decision" in oq:
        rows += [
            "",
            "| Arm | Δ suffix RMSE | Δ closure translation | Δ closure rotation |",
            "|---|---:|---:|---:|",
        ]
        for arm, pct in oq["decision"]["percent_vs_D"].items():
            rows.append(
                f"| {arm} | {pct['rmse_m']:+.2f}% | {pct['closure_m']:+.2f}% | {pct['closure_deg']:+.2f}% |"
            )
        rows += [
            "",
            "The margin applies separately to closure translation, closure rotation and suffix RMSE.",
        ]
    if "place_replay" in oq:
        rows += [
            "",
            "## Frame 300 disposable replay",
            "",
            "Both reads start from D immediately after frame 299 and add pages in layers 12–23.",
            "",
            "| Pages | Nearest source (m) | Frame 300 position error (m) | 36→300 (m / °) |",
            "|---|---:|---:|---:|",
        ]
        for name in ("near", "far"):
            item = oq["place_replay"][name]
            a, b = item["pages"]
            rows.append(
                f"| {a}–{b - 1} | {item['nearest_source_gt_m']:.3f} | {item['position_error_m']:.4f} | "
                f"{item['closure_m']:.4f} / {item['closure_deg']:.3f} |"
            )
        between = oq["place_replay"]["between_predictions"]
        rows.append(f"\nThe returned poses differ by {between['m']:.4f} m and {between['deg']:.3f}°.")
    else:
        rows += [
            "",
            "Frame 300 replay and per-layer attention measurements await a verified shadow trajectory.",
        ]
    rows += [
        "",
        "## Hilti floor 6",
        "",
        f"June bag size at reporting time was {size:,} bytes. The published file is {JUNE_BYTES:,} bytes. [Dataset file listing]({HF_TREE})",
    ]
    if "hilti" in report:
        rows += [
            "",
            "Each arm fits a Sim(3) on covered June poses, then scores July with the frozen transform.",
            "",
            "| Arm | Scope | Frames | Scale | RMSE (m) | RPE10 (m / °) | Pairs | Alloc / reserved (GiB) | ms/frame |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, data in report["hilti"]["arms"].items():
            for key in ("B", "B_after64"):
                s = data["score"][key]
                rows.append(
                    f"| {arm} | {key} | {s['frames']} | {data['score']['gauge']['scale']:.4f} | {s['rmse_m']:.4f} | "
                    f"{s['rpe10_m']} / {s['rpe10_deg']} | {s['pairs']} | "
                    f"{data['peak_allocated_bytes'] / 2**30:.3f} / {data['peak_reserved_bytes'] / 2**30:.3f} | {data['ms_frame']:.2f} |"
                )
    else:
        rows += ["", "Hilti neural trajectories have no measurements."]
    for dataset in ("oq01", "hilti"):
        if "attention_by_layer_head" not in report.get(dataset, {}):
            continue
        rows += [
            "",
            f"## {dataset} retired attention mass",
            "",
            "Each cell averages all heads and evaluation frames. Entries give total retired mass / mass from "
            + ("frames 30–45." if dataset == "oq01" else "session A.")
            + " Per-head output L2 and mass for all three query groups are in the JSON. The NPZs retain individual queries and exposures.",
            "",
            "| Layer | Arm | Camera | Registers | Patch grid |",
            "|---:|---|---:|---:|---:|",
        ]
        for layer in range(24):
            for arm, group in report[dataset]["attention_by_layer_head"].items():
                vals = [
                    np.mean(np.array(group[g])[layer], axis=0) for g in ("camera", "registers", "patch_grid")
                ]
                rows.append(
                    f"| {layer} | {arm} | " + " | ".join(f"{v[0]:.5f} / {v[1]:.5f}" for v in vals) + " |"
                )
        rows += [
            "",
            "| Arm | Frame 72 step (ms) | Through 72 (s) | Frame 300 step (ms) | Through 300 (s) |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm, stats in report[dataset]["arms"].items():
            a, b = (stats["checkpoints"][str(t)] for t in (72, 300))
            rows.append(
                f"| {arm} | {a['step_ms']:.2f} | {a['cumulative_s']:.2f} | {b['step_ms']:.2f} | {b['cumulative_s']:.2f} |"
            )
    rows += ["", "## Diagnostic decision", "", f"**Branch: {report['branch']}.**"]
    if report["branch"] == "undetermined":
        rows.append("The 20% rule requires measured U12 and F24 comparisons against a fresh D trajectory.")
    if "input_fixture" in report:
        fixture = report["input_fixture"]
        flip = fixture["archived_same_july_truth_reversal"]
        rows += [
            "",
            "## Input and scoring checks",
            "",
            f"The frozen packet supplied {fixture['oq01']['count']} OQ01 images. "
            "The Hilti stride supplied 221 June and 229 July images. "
            f"The archived same-July fixture changed B RMSE from {flip['original_B_rmse_m']:.4f} m "
            f"to {flip['reversed_B_rmse_m']:.4f} m when B truth was reversed. Predictions and the A gauge were identical.",
        ]
    if "preflight" in report:
        rows += ["", "## Runtime evidence", "", report["preflight"]["summary"]]
    (OUT / "s20_summary.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", default="Run status recorded in the per-dataset tables.")
    build_report(parser.parse_args().status)
