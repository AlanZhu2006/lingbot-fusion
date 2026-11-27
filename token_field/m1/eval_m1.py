"""Frozen-checkpoint panels and raw OQ01 evaluation. Run --suite panel for model selection."""

import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .checkpoint import load_checkpoint
from .datasets import discover, observed, prepare
from .losses import MetricSLAMLoss, so3_geodesic_angle_atan2
from .model import DEFAULT_WEIGHTS, MetricABot
from .oq_metrics import calibrated, cast, pose_pairs, stats, trajectory
from .packet import ARMS, IMU, apply_arm_mask, make_packet
from .pack_oq01_m1 import OUT, arrays
from .raster_codec import decode


def cpu(x):
    return x.detach().float().cpu().numpy()


def shuffled(p, seed):
    rng = np.random.default_rng(seed)
    z = p.sparse_depth.clone()
    for frame in z.flatten(0, 1):
        mask = frame > 0
        values = frame[mask]
        frame[mask] = values[rng.permutation(len(values))]
    return replace(p, sparse_depth=z)


def infer(model, x, p):
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.stream_sequence(x.to(device), p.to(device))


def response(pred, ref, gt, scale):
    a, b = pred["adj_rel_poses"][:, 1:], ref["adj_rel_poses"][:, 1:]
    moving = gt["poses"][:, 1:, :3, 3].sub(gt["poses"][:, :-1, :3, 3]).norm(dim=-1) > 0.05
    moving = moving & (b[..., :3, 3].norm(dim=-1) > 1e-8)
    z = (pred["z_m"].log() - ref["z_m"].log()).mean().item()
    t = (
        a[..., :3, 3].norm(dim=-1).clamp_min(1e-8).log()
        - b[..., :3, 3].norm(dim=-1).clamp_min(1e-8).log()
    )[moving]
    return dict(
        scale=scale,
        depth_log_response=z,
        depth_slope=z / np.log(scale) if scale != 1 else None,
        translation_slope=t.mean().item() / np.log(scale) if t.numel() and scale != 1 else None,
        moving_intervals=t.numel(),
        rotation_delta_deg=so3_geodesic_angle_atan2(a[..., :3, :3], b[..., :3, :3])
        .rad2deg()
        .mean()
        .item(),
    )


def mask_rgb(x, net, mode):
    masked = x.clone()
    start = -1 if mode == "current_mask" else 0
    masked[:, start:] = net.image_mean.detach().cpu()
    return masked


def panel(model, teacher, args):
    seqs = discover(args.data_root, "val")
    groups = defaultdict(list)
    for s in seqs:
        if len(s.names) >= args.clip_len:
            groups[s.domain, s.scene].append(s)
    panel_rows = []
    loss = MetricSLAMLoss()
    for (dom, scene), streams in sorted(groups.items()):
        for j in range(args.panel_per_scene):
            seq = streams[j % len(streams)]
            stride = min(8, (len(seq.names) - 1) // (args.clip_len - 1))
            span = stride * (args.clip_len - 1)
            start = int((len(seq.names) - 1 - span) * (j + 0.5) / args.panel_per_scene)
            ids = start + np.arange(args.clip_len) * stride
            clip = prepare(seq, ids, (args.width, args.height))
            x = clip["imgs"][None]
            dev = next(model.parameters()).device
            gt = dict(
                depth=torch.from_numpy(clip["depth"])[None].to(dev),
                K=torch.from_numpy(clip["K"])[None].to(dev),
                poses=torch.from_numpy(clip["native"][clip["keys"]])[None].float().to(dev),
                arkit=torch.tensor([dom == "arkit"], device=dev),
            )
            seed = 1701 + j
            p = observed(clip, 8, True, True, None, seed)
            aligned = infer(model, x, p)
            row = dict(
                domain=dom, scene=scene, stream=str(seq.root), frames=[seq.names[i] for i in ids]
            )
            row["loss"] = {
                k: v.item()
                for k, v in loss(aligned, gt, apply_arm_mask(p, model.arm).to(dev))[1].items()
            }
            for label, pr in [
                ("aligned", aligned),
                ("shuffle", infer(model, x, shuffled(p, seed))),
                ("current_mask", infer(model, mask_rgb(x, model.network, "current_mask"), p)),
                ("prefix_mask", infer(model, mask_rgb(x, model.network, "prefix_mask"), p)),
            ]:
                err = (pr["z_m"][..., 0] - gt["depth"]).abs()
                hit = p.sparse_depth.to(dev) > 0
                valid = gt["depth"] > 0
                row[label] = {
                    key: err[m].mean().item() if m.any() else None
                    for key, m in [
                        ("observed_mae_m", valid & hit),
                        ("unobserved_mae_m", valid & ~hit),
                    ]
                }
                R = gt["poses"][..., :3, :3]
                row[label]["adj_rotation_deg"] = (
                    so3_geodesic_angle_atan2(
                        pr["adj_rel_poses"][:, 1:, :3, :3], R[:, :-1].transpose(-2, -1) @ R[:, 1:]
                    )
                    .rad2deg()
                    .mean()
                    .item()
                )
            for family in ("lidar_only", "all_sensors"):
                row[family] = []
                p0 = observed(clip, 8, family == "all_sensors", True, None, seed)
                ref = infer(model, x, p0)
                for scale in (0.5, 1.0, 2.0):
                    if family == "all_sensors":
                        test = observed(clip, 8, True, True, None, seed, gamma=scale)
                    else:
                        test = replace(
                            p0,
                            sparse_depth=p0.sparse_depth * scale,
                            u_ref=p0.u_ref + (p0.valid_frac > 0) * np.log(scale),
                        )
                    row[family].append(response(infer(model, x, test), ref, gt, scale))
            if dom == "tartan":
                rgb = observed(clip, 0, False, False, None, seed)
                row["rgb_retention"] = {}
                for name, net in [("m1", model), ("frozen", teacher)]:
                    pred = infer(net, x, rgb)
                    row["rgb_retention"][name] = retention_metrics(
                        cpu(pred["camera_poses"][0]),
                        cpu(gt["poses"][0]),
                        depth_moments(cpu(pred["z_m"][..., 0]), cpu(gt["depth"])),
                    )
            panel_rows.append(row)
    if not panel_rows:
        raise ValueError("empty validation panel")
    return dict(
        clips=panel_rows,
        scene_balanced_mean_loss=float(np.mean([sum(r["loss"].values()) for r in panel_rows])),
    )


def depth_moments(z, gt):
    valid = (gt > 1e-3) & np.isfinite(gt)
    err = np.log(z[valid].astype("f8")) - np.log(gt[valid].astype("f8"))
    return np.array([len(err), err.sum(), err @ err])


def retention_metrics(pred, gt, moments):
    x, y = pred[:, :3, 3], gt[:, :3, 3]
    x, y = x - x.mean(0), y - y.mean(0)
    u, s, v = np.linalg.svd(x.T @ y)
    d = np.array([1.0, 1.0, np.linalg.det(u @ v)])
    fitted = ((s @ d) / max((x * x).sum(), 1e-16)) * x @ (u * d) @ v
    n, m, ss = moments
    return dict(
        sim3_ate_m=float(np.sqrt(((fitted - y) ** 2).sum(-1).mean())),
        si_log_depth_rmse=float(np.sqrt(max(0, ss / n - (m / n) ** 2))) if n else None,
        valid_depth_pixels=int(n),
    )


def retention(model, teacher, args):
    rows = []
    for seq in discover(args.data_root, "val", ("tum",)):
        gt = seq.poses
        row = dict(scene=seq.scene, frames=len(gt))
        for label, net in [("frozen", teacher), ("m1", model)]:
            poses, moments = [], np.zeros(3)
            dev = next(net.parameters()).device

            def frames():
                for i in range(len(gt)):
                    clip = prepare(seq, [i], (args.width, args.height))
                    pair = observed(clip, 0, False, False, None, 0)
                    frames.target = clip["depth"]
                    yield clip["imgs"][None].to(dev), pair.to(dev)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                for pred in net.iter_stream(frames()):
                    poses.append(cpu(pred["camera_poses"][0, 0]))
                    target = frames.target
                    moments += depth_moments(
                        cpu(pred["z_m"][0, ..., 0]), np.where(target <= 5.0, target, 0.0)
                    )
            row[label] = retention_metrics(np.stack(poses), gt, moments)
        row["relative_change"] = {
            k: row["m1"][k] / row["frozen"][k] - 1
            for k in ("sim3_ate_m", "si_log_depth_rmse")
            if row["frozen"][k]
        }
        rows.append(row)
    if len(rows) != 8:
        raise ValueError(f"expected eight TUM sequences, found {len(rows)}")
    return rows


class Oxford:
    def __init__(self, path):
        # Decompress once for seekable frame access, keeping only the small archive on host.
        with gzip.open(path, "rb") as f:
            self.tar = tarfile.open(fileobj=io.BytesIO(f.read()), mode="r:")
        self.meta = json.load(self.tar.extractfile("manifest.json"))
        self.K = np.array(self.meta["K"], "f4")
        self.size = tuple(self.meta["size"])

    def frame(self, name, rings, motion, j, *, delayed=False, match_support=False, drop=False):
        image = np.frombuffer(self.tar.extractfile("rgb/" + name + ".jpg").read(), "u1")
        image = cv2.cvtColor(cv2.imdecode(image, 1), cv2.COLOR_BGR2RGB)
        z = np.zeros(self.size[::-1], "f4")
        if str(rings) != "0" and not drop:
            obs = arrays(self.tar, "obs/" + name + ".npz")
            if "idx" + str(rings) not in obs:
                obs = decode(obs, arrays(self.tar, "extra/" + name + ".npz"))
            z.ravel()[obs["idx" + str(rings)]] = obs["z" + str(rings)]
        suffix = "_delayed" if delayed else ""
        data = {k: motion[k + suffix][None, j : j + 1] for k in IMU}
        if match_support:
            data["imu_valid"] = data["imu_valid"] * motion["imu_valid_delayed"][None, j : j + 1]
        p = make_packet(self.K[None, None], [[1.0]], z[None, None], [[float(not drop)]], data)
        return torch.from_numpy(image).permute(2, 0, 1)[None, None].float() / 255, p

    def truth(self, names):
        return np.stack([self.meta["frames"][n]["T_world_cam"] for n in names])


def oq_windows(model, oq):
    rows = []
    pooled = defaultdict(list)
    baseline = json.load(oq.tar.extractfile("reference/windows.json"))
    for w in oq.meta["windows"]:
        if w["split"] != "evaluation":
            continue
        name, names = w["id"], w["frames"]
        motion = arrays(oq.tar, "imu/" + name + ".npz")
        targets = arrays(oq.tar, "score/" + name + ".npz")
        mask = targets["frustum"]
        origins, dirs, ref = (targets[k][mask] for k in ("origin", "direction", "reference"))
        for rings in (0, 4, 8, 16, "32_wh", "64_wh"):
            conditions = ["aligned"]
            if rings == 8:
                conditions += [
                    "shuffle",
                    "imu_matched",
                    "imu_delayed",
                    "current_mask",
                    "prefix_mask",
                ]
            for cond in conditions:
                items = [
                    oq.frame(
                        k,
                        rings,
                        motion,
                        j,
                        delayed=cond == "imu_delayed",
                        match_support=cond.startswith("imu_"),
                    )
                    for j, k in enumerate(names)
                ]
                x = torch.cat([it[0] for it in items], 1)
                p = type(items[0][1])(
                    **{
                        key: torch.cat([getattr(it[1], key) for it in items], 1)
                        for key in vars(items[0][1])
                    }
                )
                if cond == "shuffle":
                    p = shuffled(p, 1701)
                if cond.endswith("_mask"):
                    x = mask_rgb(x, model.network, cond)
                pred = infer(model, x, p)
                xyz = cpu(pred["local_points"][0, -1])
                row = dict(
                    block=name,
                    rings=rings,
                    condition=cond,
                    pose_m_deg=pose_pairs(cpu(pred["camera_poses"][0]), oq.truth(names), 1.0),
                )
                for label, mesh in [("native", xyz), ("K", calibrated(xyz, oq.K))]:
                    distance = cast(mesh, origins, dirs)
                    row[label] = stats(distance, ref, origins[:, 2], dirs[:, 2])
                    pooled[str(rings) + "/" + cond + "/" + label].append(
                        (distance, ref, origins[:, 2], dirs[:, 2])
                    )
                    target_xyz = origins + ref[:, None] * dirs
                    uv = np.rint((target_xyz @ oq.K.T)[:, :2] / target_xyz[:, 2:]).astype(int)
                    unobserved = cpu(p.sparse_depth[0, -1])[uv[:, 1], uv[:, 0]] == 0
                    if unobserved.any():
                        row[label]["unsupported_capped_cm"] = stats(
                            distance[unobserved],
                            ref[unobserved],
                            origins[unobserved, 2],
                            dirs[unobserved, 2],
                        )["capped_cm"]
                    if rings in (8, 16) and cond == "aligned":
                        controls = (
                            f"b7_{rings}",
                            f"angular{rings}",
                            f"abot/{rings}/prefix/{label}",
                            f"pi3x_sparse/{rings}/shipped/{label}",
                        )
                        row[label]["delta_capped_cm_vs_m0"] = {
                            k: row[label]["capped_cm"]
                            - baseline["blocks"][name][k]["frustum"]["capped_cm"]
                            for k in controls
                        }
                rows.append(row)
    metrics = {k: stats(*(np.concatenate(x) for x in zip(*v))) for k, v in pooled.items()}
    assert all(v["n"] == 1104 for v in metrics.values())
    return dict(blocks=rows, pooled_frustum=metrics)


def oq_route(model, oq):
    names = oq.meta["cam0"]
    truth = oq.truth(names)
    motion = arrays(oq.tar, "imu/continuous.npz")
    dev = next(model.parameters()).device
    rows = []
    for rings, cond in [
        (16, "aligned"),
        (8, "aligned"),
        (8, "burst"),
        (0, "aligned"),
        (8, "matched_burst"),
        (8, "delayed_burst"),
    ]:
        outage = np.zeros(len(names), bool)
        if "burst" in cond:
            start = len(names) // 2
            outage[start : start + 6] = True

        def frames():
            for j, k in enumerate(names):
                x, p = oq.frame(
                    k,
                    rings,
                    motion,
                    j,
                    drop=outage[j],
                    delayed=cond == "delayed_burst",
                    match_support=cond in ("matched_burst", "delayed_burst"),
                )
                yield x.to(dev), p.to(dev)

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            poses = np.stack([cpu(r["camera_poses"][0, 0]) for r in model.iter_stream(frames())])
        row = dict(rings=rings, condition=cond, **trajectory(poses, truth))
        rel = np.linalg.inv(truth[:-1]) @ truth[1:]
        est = np.linalg.inv(poses[:-1]) @ poses[1:]
        dt = np.diff([oq.meta["frames"][k]["timestamp"] for k in names])
        vel = np.diff(truth[:, :3, 3], axis=0) / dt[:, None]
        accel = np.r_[0.0, np.linalg.norm(np.diff(vel, axis=0), axis=1) * 2 / (dt[1:] + dt[:-1])]
        intervals = dict(
            turn=Rotation.from_matrix(rel[:, :3, :3]).magnitude() > np.deg2rad(5),
            acceleration=accel > 0.5,
            outage=outage[1:],
        )
        for label, mask in intervals.items():
            if mask.any():
                error = np.linalg.inv(rel[mask]) @ est[mask]
                row[label] = dict(
                    count=int(mask.sum()),
                    t_mae_m=float(np.linalg.norm(error[:, :3, 3], axis=1).mean()),
                    r_mae_deg=float(
                        np.rad2deg(Rotation.from_matrix(error[:, :3, :3]).magnitude()).mean()
                    ),
                )
        rows.append(row)
    return rows


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("panel", "tum", "oq01", "all"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--data_root", type=Path)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--packet", type=Path, default=OUT / "oq01_m1_data.tar")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    for k, v in dict(panel_per_scene=3, clip_len=12, width=504, height=280).items():
        p.add_argument("--" + k, type=int, default=v)
    args = p.parse_args()
    if args.suite != "oq01" and args.data_root is None:
        p.error("--data_root is required for validation and retention")
    model = MetricABot(args.weights, args.arm).eval()
    state = load_checkpoint(args.checkpoint, model)
    result = dict(
        step=state["step"],
        arm=args.arm,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    )
    del state
    model.to(args.device)
    suites = ("panel", "tum", "oq01") if args.suite == "all" else (args.suite,)
    teacher = (
        MetricABot(args.weights).eval().to(args.device)
        if "panel" in suites or "tum" in suites
        else None
    )
    for suite in suites:
        if suite == "oq01":
            oq = Oxford(args.packet)
            result[suite] = dict(windows=oq_windows(model, oq), trajectory=oq_route(model, oq))
            oq.tar.close()
        elif suite == "tum":
            result[suite] = retention(model, teacher, args)
        else:
            result[suite] = panel(model, teacher, args)
    path = args.output or OUT / args.arm / (args.suite + "-" + str(result["step"]) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, allow_nan=False, indent=2))
    if args.device == "cpu":
        assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
