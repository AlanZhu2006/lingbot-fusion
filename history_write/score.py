"""Score sealed C predictions with separate, strictly later sensor returns."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from long_sequence.poses import interpolate, matrices  # noqa: E402
from prepare import front_samples, world  # noqa: E402

NAMES = ("frozen", "token", "history", "dpt", "head")
LABELS = ("Frozen", "A token → K/V", "A value only", "DPT inputs", "DPT weights")


def metrics(pred, gt):
    residual = pred.astype(np.float64) - gt
    return dict(
        mae=float(np.abs(residual).mean()),
        absrel=float(np.mean(np.abs(residual) / gt)),
        rmslog=float(np.mean(np.log(pred / gt) ** 2) ** 0.5),
    )


def evaluate(event, predictions, fast, poses, full, sparse, cam_lidar):
    obs = np.load(event / "observations.npz")
    meta = json.loads((event / "event.json").read_text())
    inputs = [
        predictions / variant / event.name for variant in ("events", "source", "head")
    ]
    base, token, head = [np.load(p / "c-depth-m.npz") for p in inputs]
    re, rt, rh = [json.loads((p / "receipt.json").read_text()) for p in inputs]
    assert re["c_sha256"] == rt["c_sha256"] == rh["c_sha256"]
    assert re["restoration_max_abs"] == rt["restore_max_m"] == rh["restore_max_m"] == 0
    assert np.array_equal(base["transient_dpt"], base["frozen"])
    # Identical predictions at the unedited branch, including across worker processes.
    bf = base["frozen"]
    differences = [float(np.max(np.abs(z["frozen"] - bf))) for z in [token, head]]
    assert all(d == 0 for d in differences), differences
    maps = {k: base[k] for k in ("frozen", "dpt", "history")}
    maps.update(token=token["token"], head=head["head"])
    time = meta["times"][5]
    idx = int(np.searchsorted(fast[:, 0], time, side="right"))
    source_scans = {int(sparse[meta["nodes"][j]].stem) for j in (0, 1, 3, 4)}
    while int(full[idx].stem) in source_scans:
        idx += 1
    assert time < fast[idx, 0] < time + 0.21
    xyz = np.fromfile(full[idx], dtype="<f4").reshape(-1, 4)[:, :3]
    rng = np.linalg.norm(xyz, axis=1)
    wc = obs["poses"]
    lidar_at_c = interpolate(fast[:, 0], poses, [time])[0]
    scan_to_c = cam_lidar @ np.linalg.inv(lidar_at_c) @ poses[idx]
    sub = world(xyz[(rng > 1) & (rng < 35)], scan_to_c)
    K = obs["K"]
    xy, z = front_samples(sub, K, bf.shape)
    sel = (z > 0.7) & (z < 25)
    xy, z = xy[sel], z[sel]
    # Rays outside a four-pixel neighbourhood of any reprojection of A/B support.
    support = np.concatenate(
        [world(obs[f"scan_{j}"], np.linalg.inv(wc[5]) @ wc[j]) for j in (0, 1, 3, 4)]
    )
    uv, _ = front_samples(support, K, bf.shape)
    far = cKDTree(uv).query(xy)[0] > 4
    assert far.any()
    row = dict(
        event=event.name,
        c_sha256=re["c_sha256"],
        scan_id=int(full[idx].stem),
        support_scan_ids=sorted(source_scans),
        delay_s=float(fast[idx, 0] - time),
        b_to_c_s=float(time - meta["times"][4]),
        a_to_b_s=float(meta["times"][4] - meta["times"][0]),
        rays=len(z),
        far_rays=int(far.sum()),
        frozen_discrepancy_m=differences,
        token_grad_lidar=rt["branch"]["grad_lidar"],
        token_grad_rgb=rt["branch"]["grad_rgb"],
        token_k_norm=rt["k_change_norm"],
        token_v_norm=rt["v_change_norm"],
        steps={
            k: v["chosen"]
            for k, v in (
                ("token", rt["branch"]),
                ("history", re["branches"]["history"]),
                ("dpt", re["branches"]["dpt"]),
                ("head", rh),
            )
        },
        b_hold={
            k: [v["trace"][i]["joint"] for i in (0, v["chosen"])]
            for k, v in (
                ("token", rt["branch"]),
                ("history", re["branches"]["history"]),
                ("dpt", re["branches"]["dpt"]),
                ("head", rh),
            )
        },
        c_change_m={k: float(np.mean(np.abs(maps[k] - bf))) for k in NAMES},
    )
    pred = {k: img[xy[:, 1], xy[:, 0]] for k, img in maps.items()}
    for subset, mask in (("all", np.ones(len(z), bool)), ("far", far)):
        row[subset] = {k: metrics(pred[k][mask], z[mask]) for k in NAMES}
    return row, dict(rgb=obs["rgb"][5], xy=xy, z=z, far=far, **maps)


def aggregate(rows):
    answer = {}
    for subset in ("all", "far"):
        base = np.array([r[subset]["frozen"]["mae"] for r in rows])
        answer[subset] = {}
        for name in NAMES:
            d = np.array([r[subset][name]["mae"] for r in rows]) - base
            answer[subset][name] = dict(
                **{
                    k: float(np.mean([r[subset][name][k] for r in rows]))
                    for k in ("mae", "absrel", "rmslog")
                },
                mean_delta=float(d.mean()),
                median_delta=float(np.median(d)),
                wins=int((d < -1e-9).sum()),
                ties=int((np.abs(d) <= 1e-9).sum()),
            )
    return answer


def plot(rows, example, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13.8, 10.4), constrained_layout=True)
    first = rows[0]
    axes[0, 0].imshow(example["rgb"])
    axes[0, 0].set_title("C RGB · " + first["event"])
    for ax, key, label in (
        (axes[0, 1], "frozen", "Frozen"),
        (axes[1, 0], "token", "A token → K/V"),
        (axes[1, 1], "head", "DPT weight update"),
        (axes[1, 2], "dpt", "DPT input edit"),
    ):
        im = ax.imshow(example[key], cmap="viridis", vmin=0, vmax=20)
        ax.set_title(f"{label} · C MAE {first['all'][key]['mae']:.3f} m")
    lidar_ax = axes[0, 2]
    lidar_ax.imshow(example["rgb"], alpha=0.5)
    xy = example["xy"]
    lidar_ax.scatter(
        xy[:, 0], xy[:, 1], c=example["z"], s=1.8, cmap="viridis", vmin=0, vmax=20
    )
    lidar_ax.set_title(f"Withheld scan · {len(xy):,} C rays")
    fig.colorbar(im, ax=axes[0, 2], shrink=0.8, label="Depth (m)", extend="max")
    for ax, key, label in (
        (axes[2, 0], "token", "A token"),
        (axes[2, 1], "head", "DPT weights"),
    ):
        change = ax.imshow(
            example[key] - example["frozen"], vmin=-0.5, vmax=0.5, cmap="RdBu_r"
        )
        ax.set_title(f"{label} minus frozen · same C")
    fig.colorbar(
        change, ax=axes[2, 1], shrink=0.8, label="Depth change (m)", extend="both"
    )
    for ax in axes.ravel()[:-1]:
        ax.set_axis_off()
    ax = axes[2, 2]
    colors = ["#b04433", "#167e83", "#4c62af", "#977325"]
    for j, (name, label) in enumerate(zip(NAMES[1:], LABELS[1:])):
        change = [
            100 * (r["all"][name]["mae"] - r["all"]["frozen"]["mae"]) for r in rows
        ]
        ax.scatter(
            np.arange(1, len(rows) + 1) + (j - 1.5) * 0.13,
            change,
            s=12,
            alpha=0.8,
            label=label,
            color=colors[j],
        )
    ax.axhline(0, color="#444", lw=0.7)
    ax.set(
        xlabel="Revisit event in time order",
        ylabel="C MAE change (cm)",
        title="Held-out C LiDAR · lower is better",
    )
    ax.legend(fontsize=7, ncol=2, loc="best")
    fig.savefig(out / "paired-c.png", dpi=150)
    plt.close(fig)


def main():
    root = ROOT / "runs/long-oxford"
    predictions = ROOT / "runs/history-write"
    out = ROOT / "reports/history-write"
    out.mkdir(exist_ok=True, parents=True)
    fast = np.loadtxt(root / "rate10/fast/poses.txt")
    wl = matrices(fast)
    full = sorted((root / "rate10/fast/deskew").glob("*.bin"))
    sparse = sorted((root / "fast/deskew").glob("*.bin"))
    assert np.array_equal([int(f.stem) for f in full], fast[:, -1].astype(int))
    cam_lidar = np.array(
        yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"][
            "T_cam_lidar"
        ]
    )
    events = sorted((root / "events").iterdir())
    rows = []
    for event in events:
        row, example = evaluate(event, predictions, fast, wl, full, sparse, cam_lidar)
        if not rows:
            first = example
        rows.append(row)
    window = predictions / "window" / events[0].name
    rec = json.loads((window / "receipt.json").read_text())
    assert rec["c_sha256"] == rows[0]["c_sha256"]
    shifts = np.load(window / "c-depth-m.npz")
    xy, z = first["xy"], first["z"]
    rec["all"] = {
        k: metrics(shifts[k][xy[:, 1], xy[:, 0]], z) for k in ("frozen", "token")
    }
    rec["rays"] = len(z)
    (out / "window.json").write_text(json.dumps(rec, indent=2))
    summary = aggregate(rows)
    (out / "scores.json").write_text(
        json.dumps(dict(summary=summary, events=rows), indent=2)
    )
    with (out / "paired.csv").open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            ["event", "scan_id", "rays", "far_rays", *[f"{k}_mae_m" for k in NAMES]]
        )
        for r in rows:
            wr.writerow(
                [
                    r["event"],
                    r["scan_id"],
                    r["rays"],
                    r["far_rays"],
                    *[r["all"][k]["mae"] for k in NAMES],
                ]
            )
    np.savez_compressed(out / "first-c.npz", **first)
    plot(rows, first, out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
