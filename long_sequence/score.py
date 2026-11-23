"""Score sealed trajectories and paired loop factors using Oxford TLS reference only here."""

import json
import sys
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from poses import matrices, interpolate

root = Path(sys.argv[1])
pin = np.load(root / "pin-fast/trajectory.npz")
raw = np.loadtxt(root / "raw/gt-tum.txt")
raw = raw[np.argsort(raw[:, 0], kind="stable")]
_, idx = np.unique(raw[:, 0], return_index=True)
raw = raw[idx]
BL = np.diag([-1.0, -1.0, 1.0, 1.0])
BL[2, 3] = 0.124
CL = np.array(
    yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"]["T_cam_lidar"]
)
gt_times = raw[:, 0]
gt_l = matrices(raw) @ BL


def eligible(t):
    ix = np.searchsorted(gt_times, t).clip(1, len(gt_times) - 1)
    return (
        (t >= gt_times[0])
        & (t <= gt_times[-1])
        & ((gt_times[ix] - gt_times[ix - 1]) < 0.25)
    )


mask = eligible(pin["time"])
times = pin["time"][mask]
truth = interpolate(gt_times, gt_l, times)
dist = np.r_[0, np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).cumsum()]


def metrics(all_poses, mask=mask, truth=truth, dist=dist):
    est = all_poses[mask]
    x = est[:, :3, 3]
    y = truth[:, :3, 3]
    u, _, v = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    d = np.eye(3)
    d[-1, -1] = np.linalg.det(v.T @ u.T)
    rot = v.T @ d @ u.T
    aligned = (x - x.mean(0)) @ rot.T + y.mean(0)
    first = truth[0] @ np.linalg.inv(est[0]) @ est
    errors = np.linalg.norm(first[:, :3, 3] - y, axis=1)

    def rms(a):
        return float(np.mean(np.square(a)) ** 0.5)

    result = dict(
        ate_m=rms(np.linalg.norm(aligned - y, axis=1)),
        first_ate_m=rms(errors),
        end_m=float(errors[-1]),
        end_pct=float(100 * errors[-1] / dist[-1]),
    )
    for lag in (10, 50):
        j = np.searchsorted(dist, dist + lag)
        i = np.flatnonzero(j < len(dist))
        j = j[i]
        if not len(i):
            continue
        rel = np.linalg.inv(np.linalg.inv(truth[i]) @ truth[j]) @ (
            np.linalg.inv(est[i]) @ est[j]
        )
        result[f"rpe{lag}_m"] = rms(np.linalg.norm(rel[:, :3, 3], axis=1))
        result[f"rpe{lag}_deg"] = rms(
            np.rad2deg(Rotation.from_matrix(rel[:, :3, :3]).magnitude())
        )
    return result


report = dict(
    nodes=len(pin["time"]),
    scored=len(times),
    time_s=float(times[-1] - times[0]),
    length_m=float(dist[-1]),
    pin_loops=len(pin["loops"]),
    sequence="2024-03-13-observatory-quarter-01",
    baselines={k: metrics(pin[k]) for k in ("lio", "odom", "pgo", "causal")},
    variants={},
)
if (root / "pin-uniform/trajectory.npz").exists():
    uniform = np.load(root / "pin-uniform/trajectory.npz")
    assert np.array_equal(uniform["time"], pin["time"])
    report["baselines"]["uniform_pin"] = metrics(uniform["pgo"])
    report["uniform_loops"] = len(uniform["loops"])
fast = np.loadtxt(root / "fast/poses.txt")
report["fast"] = dict(
    poses=len(fast),
    first=float(fast[0, 0]),
    last=float(fast[-1, 0]),
    median_matches=float(np.median(fast[:, 8])),
    median_scan_residual=float(np.median(fast[:, 9])),
)
fast_frames = matrices(fast)
deskew = sorted((root / "fast/deskew").glob("*.bin"))


def held_rays(src, event):
    # Only read the later C scan after factors have been sealed. Use nearest measured pixel.
    k = event["nodes"][5]
    if k in [event["nodes"][i] for i in (0, 1, 3, 4)]:
        return {"count": 0, "shared_with_support": True}
    ctime = event["times"][5]
    wc = interpolate(fast[:, 0], fast_frames, [ctime])[0] @ np.linalg.inv(CL)
    T = np.linalg.inv(wc) @ pin["lio"][k]
    cloud = np.fromfile(deskew[k], dtype="<f4").reshape(-1, 4)[:, :3]
    xyz = cloud @ T[:3, :3].T + T[:3, 3]
    xyz = xyz[(xyz[:, 2] > 0.7) & (xyz[:, 2] < 35)]
    xy = xyz[:, :2] / xyz[:, 2:] * 168 + np.array([167.5, 125.5])
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < 336) & (xy[:, 1] >= 0) & (xy[:, 1] < 252)
    xy = xy[valid]
    z = xyz[valid, 2]
    if len(z) < 3:
        return {}
    order = np.argsort(z)
    pixels = np.rint(xy[order]).astype(int)
    _, keep = np.unique(pixels, axis=0, return_index=True)
    order = order[keep]
    with np.load(src / "prepared" / event["name"] / "factor_rays.npz") as r:
        d, hit = cKDTree(xy[order]).query(r["uv"], k=3)
        depth = z[order][hit]
        mask = (d[:, 0] < 1.5) & (d[:, -1] < 4) & (np.ptp(depth, axis=1) < 0.35)
        out = {"count": int(mask.sum()), "scan_age_s": float(ctime - pin["time"][k])}
        if mask.any():
            for m in ["explicit", "shared", "cell8", "token"]:
                out[m + "_mae_m"] = float(np.mean(abs(r[m][mask] - depth[mask, 0])))
        return out


for key, src in (("full", root), ("sparse", root / "sparse")):
    ev = json.loads((src / "visual.json").read_text())
    g = np.load(src / "graphs.npz")
    events = []
    for e in ev:
        if not e["accepted"]:
            continue
        t = np.asarray(e["times"])[[0, 5]]
        if not eligible(t).all():
            continue
        cameras = interpolate(gt_times, gt_l, t) @ np.linalg.inv(CL)
        target = np.linalg.inv(cameras[0]) @ cameras[1]
        item = {
            k: e[k]
            for k in (
                "name",
                "inliers",
                "coverage",
                "addressed",
                "surface_blend",
                "median_parallax_deg",
                "median_match_depth_m",
                "mean_depth_change_m",
                "shared_support",
                "token_support",
                "heterogeneity",
                "select_token",
                "attempt_gate",
            )
        }
        item["dt_s"] = float(t[1] - t[0])
        for method, m in e["factors"].items():
            error = np.linalg.inv(target) @ m
            item[method + "_m"] = float(np.linalg.norm(error[:3, 3]))
            item[method + "_deg"] = float(
                np.rad2deg(Rotation.from_matrix(error[:3, :3]).magnitude())
            )
        item["held_lidar_at_matches"] = held_rays(src, e)
        events.append(item)
    val = dict(
        candidates=len(ev),
        accepted=sum(e["accepted"] for e in ev),
        scored_events=len(events),
        proposal_count=len(json.loads((root / "retrieval.json").read_text())),
        attempted=sum(e["attempt_gate"] for e in ev),
        selected=sum(e["select_token"] for e in ev),
        events=events,
        metrics={k: metrics(g[k]) for k in g.files},
    )
    val["warm_median_ms"] = {
        k: float(np.median([e[k] for e in ev[1:] if k in e])) if len(ev) > 1 else None
        for k in ("shared_ms", "cell8_ms", "token_ms")
    }
    for f in sorted(src.glob("graphs_sigma*.npz")):
        with np.load(f) as ss:
            val[f.stem] = {k: metrics(ss[k]) for k in ("shared", "token")}
    if (src / "single_switch.npz").exists():
        with np.load(src / "single_switch.npz") as switches:
            for event in events:
                one = metrics(switches[event["name"]])
                event["switch_ate_mm"] = 1000 * (
                    one["ate_m"] - val["metrics"]["shared"]["ate_m"]
                )
                event["switch_end_mm"] = 1000 * (
                    one["end_m"] - val["metrics"]["shared"]["end_m"]
                )
    for graph_file in src.glob("lio_*.npz"):
        with np.load(graph_file) as extra:
            val[graph_file.stem] = {
                k: metrics(extra[k])
                for k in [
                    "pin_graph",
                    "explicit",
                    "shared",
                    "cell8",
                    "token",
                    "selective",
                ]
            }
    for graph_file in src.glob("laser_*.npz"):
        with np.load(graph_file) as extra:
            val[graph_file.stem] = {k: metrics(extra[k]) for k in extra.files}
    if (root / "lidar_check.json").exists():
        laser = {
            item["name"]: item
            for item in json.loads((root / "lidar_check.json").read_text())
        }
        for event, meta in [
            (i, next(x for x in ev if x["name"] == i["name"])) for i in events
        ]:
            item = laser[event["name"]]
            event["laser_check"] = item[key]
            ts = np.asarray(meta["times"])[[0, 5]]
            cams = interpolate(gt_times, gt_l, ts) @ np.linalg.inv(CL)
            residual = np.linalg.inv(np.linalg.inv(cams[0]) @ cams[1]) @ item["GICP"]
            event["gicp_m"] = float(np.linalg.norm(residual[:3, 3]))
    report["variants"][key] = val
positions = matrices(fast)
dense_mask = eligible(fast[:, 0])
dense_gt = interpolate(gt_times, gt_l, fast[dense_mask, 0])
dense_dist = np.r_[
    0, np.linalg.norm(np.diff(dense_gt[:, :3, 3], axis=0), axis=1).cumsum()
]
dense_args = (dense_mask, dense_gt, dense_dist)
report["high_rate"] = {
    "front": metrics(positions, *dense_args),
    "nodes": int(dense_mask.sum()),
}
for method in ("pin-uniform", "pin-fast"):
    f = root / "rate10" / method / "trajectory.npz"
    if f.exists():
        with np.load(f) as z:
            assert np.allclose(z["time"], fast[:, 0], atol=1e-4, rtol=0)
            sub = np.searchsorted(z["time"], pin["time"])
            report["high_rate"][method] = {
                "all_final": metrics(z["pgo"], *dense_args),
                "all_online": metrics(z["causal"], *dense_args),
                "on_common_nodes": metrics(z["pgo"][sub]),
                "on_common_odom": metrics(z["odom"][sub]),
                "lidar_loops": len(z["loops"]),
            }
for key, src in (("full", root), ("sparse", root / "sparse")):
    f = src / "dense_pin_graphs.npz"
    if f.exists():
        with np.load(f) as z:
            report["variants"][key]["dense_pin_graph"] = {
                k: metrics(z[k], *dense_args) for k in z.files
            }
report["closed_loop"] = {}
for traj in sorted(root.glob("closed-*/trajectory.npz")):
    directory = traj.parent
    if not (directory / "deliveries.json").exists():
        continue
    with np.load(traj) as z:
        assert np.array_equal(z["time"], pin["time"])
        report["closed_loop"][directory.name] = dict(
            online=metrics(z["causal"]),
            final=metrics(z["pgo"]),
            lidar_loops=len(z["loops"]),
            visual_edges=len(json.loads((directory / "deliveries.json").read_text())),
        )
        # Causal map-to-odometry transform is held until the next backend estimate arrives.
        previous = np.searchsorted(pin["time"], fast[:, 0], side="right") - 1
        assert (previous >= 0).all()
        corrected = (
            z["causal"][previous] @ np.linalg.inv(z["lio"][previous]) @ positions
        )
        report["closed_loop"][directory.name]["online_10hz"] = metrics(
            corrected, *dense_args
        )
(root / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print("full route:", report["time_s"], report["length_m"], report["pin_loops"])
for k, v in report["variants"].items():
    print(
        k,
        v["accepted"],
        v["selected"],
        {
            m: round(v["metrics"][m]["ate_m"], 5)
            for m in ("pin_graph", "explicit", "shared", "token", "selective")
        },
    )
