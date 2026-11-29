"""Predetermined final-checkpoint evaluation and Round-5 scorecard."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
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
from .datasets import discover, observed, prepare, fixed_twin
from .losses import MetricSLAMLoss, so3_geodesic_angle_atan2
from .model import DEFAULT_WEIGHTS, MetricABot
from .legacy_losses import MetricSLAMLoss as LegacyLoss
from .scorecard import scorecard, print_scorecard, paired_blocks, turn_bootstrap
from .oq_metrics import calibrated, cast, pose_pairs, stats, trajectory
from .packet import IMU, blank_packet, make_packet
from .paths import OUT, PACKET, arrays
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


def prefetch(iterable):
    """Overlap one bounded CPU decode with the current GPU forward."""
    items = iter(iterable)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(next, items, None)
        while (item := pending.result()) is not None:
            pending = worker.submit(next, items, None)
            yield item


def infer(model, x, p):
    device = next(model.parameters()).device
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        return model(x.to(device), p.to(device))


def support_counts(pred, packet):
    return dict(
        z_saturated=int(
            (pred["l_theta"][..., 0] + pred["a_t"][..., None, None] >= 10).sum()
        ),
        s_saturated=int((pred["s_pose"][:, 1:].abs() >= 4).sum()),
        zero_support_frames=int((packet.valid_frac == 0).sum()),
        zero_support_clips=int((packet.valid_frac == 0).all(1).sum()),
    )


def response(pred, ref, gt, scale):
    a, b = pred["adj_rel_poses"][:, 1:], ref["adj_rel_poses"][:, 1:]
    moving = (
        gt["poses"][:, 1:, :3, 3].sub(gt["poses"][:, :-1, :3, 3]).norm(dim=-1) > 0.05
    )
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
        translation_slope=t.mean().item() / np.log(scale)
        if t.numel() and scale != 1
        else None,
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
    loss, legacy = MetricSLAMLoss(), LegacyLoss()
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
                poses=torch.from_numpy(clip["native"][clip["keys"]])[None]
                .float()
                .to(dev),
                arkit=torch.tensor([dom == "arkit"], device=dev),
            )
            seed = 1701 + j
            # Reproduce v2 panel exposures, sensor rig and single-frame inference.
            p = observed(clip, 8, True, True, None, seed, lever_arm=np.zeros(3))
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                aligned = model.stream_sequence(x.to(dev), p.to(dev))
            row = dict(
                domain=dom,
                scene=scene,
                stream=str(seq.root),
                frames=[seq.names[i] for i in ids],
            )
            row["loss"] = {
                k: v.item() for k, v in legacy(aligned, gt, p.to(dev))[1].items()
            }
            row["loss_v3"] = {
                k: v.item() for k, v in loss(aligned, gt, p.to(dev))[1].items()
            }
            row["support"] = support_counts(aligned, p)
            for label, pr in [
                ("aligned", aligned),
                ("shuffle", infer(model, x, shuffled(p, seed))),
                (
                    "current_mask",
                    infer(model, mask_rgb(x, model.network, "current_mask"), p),
                ),
                (
                    "prefix_mask",
                    infer(model, mask_rgb(x, model.network, "prefix_mask"), p),
                ),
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
                        pr["adj_rel_poses"][:, 1:, :3, :3],
                        R[:, :-1].transpose(-2, -1) @ R[:, 1:],
                    )
                    .rad2deg()
                    .mean()
                    .item()
                )
            for family in ("fixed", "regenerated"):
                row[family] = []
                p0 = observed(clip, 8, family == "regenerated", True, None, seed)
                ref = infer(model, x, p0)
                for scale in (0.5, 2.0):
                    test = (
                        observed(clip, 8, True, True, None, seed, gamma=scale)
                        if family == "regenerated"
                        else fixed_twin(p0, scale)
                    )
                    pr = infer(model, x, test)
                    row[family].append(
                        dict(**response(pr, ref, gt, scale), **support_counts(pr, test))
                    )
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
    counts = {}
    for family in ("aligned", "fixed", "regenerated"):
        probes = (
            [r["support"] for r in panel_rows]
            if family == "aligned"
            else [p for r in panel_rows for p in r[family]]
        )
        counts[family] = {
            k: sum(p[k] for p in probes) for k in panel_rows[0]["support"]
        }
    return dict(
        support_counts=counts,
        clips=panel_rows,
        scene_balanced_mean_loss_v3=float(
            np.mean([sum(r["loss_v3"].values()) for r in panel_rows])
        ),
        scene_balanced_mean_loss=float(
            np.mean([sum(r["loss"].values()) for r in panel_rows])
        ),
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
        states = {"frozen": None, "m1": None}
        poses = {k: [] for k in states}
        moments = {k: np.zeros(3) for k in states}
        traces = defaultdict(list)
        tracing = seq.scene.endswith(("walking_xyz", "sitting_rpy"))
        dev = next(model.parameters()).device

        def clips():
            for start in range(0, len(gt), args.eval_chunk):
                end = min(len(gt), start + args.eval_chunk)
                yield prepare(seq, np.arange(start, end), (args.width, args.height))

        for clip in prefetch(clips()):
            x = clip["imgs"][None].to(dev)
            zero = torch.zeros(x.shape[:2])
            packet = make_packet(
                clip["K"][None], zero, torch.zeros_like(clip["imgs"][None, :, 0]), zero
            ).to(dev)
            target = np.where(clip["depth"] <= 5.0, clip["depth"], 0.0)
            for label, net in (("frozen", teacher), ("m1", model)):
                with torch.autocast(
                    dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
                ):
                    pred, states[label] = net.forward_chunk(x, packet, states[label])
                poses[label].append(cpu(pred["camera_poses"][0]))
                moments[label] += depth_moments(cpu(pred["z_m"][0, ..., 0]), target)
                if tracing:
                    for name, key in (
                        ("b", "b"),
                        ("s", "s_pose"),
                        ("d", "dt_res"),
                        ("R_q", "R_q"),
                        ("c", "c"),
                        ("d_R", "d_R"),
                    ):
                        traces[f"{label}_{name}"].append(cpu(pred[key][0]))
        if tracing:
            path = args.artifacts / "traces" / (seq.scene + ".npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path,
                timestamps=seq.times,
                frames=seq.names,
                **{k: np.concatenate(v) for k, v in traces.items()},
            )
            row["trace"] = str(path.relative_to(args.artifacts))
        for label in states:
            row[label] = retention_metrics(
                np.concatenate(poses[label]), gt, moments[label]
            )
        row["ratios"] = {
            k: row["m1"][k] / row["frozen"][k]
            for k in ("sim3_ate_m", "si_log_depth_rmse")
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

    def frame(
        self, name, rings, motion, j, *, delayed=False, match_support=False, drop=False
    ):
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
            data["imu_valid"] = (motion["imu_valid"] * motion["imu_valid_delayed"])[
                None, j : j + 1
            ]
        p = make_packet(
            self.K[None, None],
            [[1.0]],
            z[None, None],
            [[float((str(rings) != "0") and (not drop))]],
            data,
        )
        return torch.from_numpy(image).permute(2, 0, 1)[None, None].float() / 255, p

    def truth(self, names):
        return np.stack([self.meta["frames"][n]["T_world_cam"] for n in names])


def zero_motion(p):
    # Retain matched timestamps, validity and LiDAR support. Zero only measured motion.
    return replace(p, **{k: torch.zeros_like(getattr(p, k)) for k in IMU[:3]})


def join_frames(items):
    image = torch.cat([x for x, _ in items], 1)
    packet = type(items[0][1])(
        **{
            k: torch.cat([getattr(p, k) for _, p in items], 1)
            for k in vars(items[0][1])
        }
    )
    return image, packet


def oq_windows(model, oq, artifacts):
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
        origins, dirs, ref = (
            targets[k][mask] for k in ("origin", "direction", "reference")
        )
        meshes = {}
        for rings in (0, 4, 8, 16, "32_wh", "64_wh"):
            conditions = ["aligned"]
            if rings == 8:
                conditions += [
                    "shuffle",
                    "imu_matched",
                    "imu_delayed",
                    "imu_zero",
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
                x, p = join_frames(items)
                if cond == "imu_zero":
                    p = zero_motion(p)
                if cond == "shuffle":
                    p = shuffled(p, 1701)
                if cond.endswith("_mask"):
                    x = mask_rgb(x, model.network, cond)
                pred = infer(model, x, p)
                xyz = cpu(pred["local_points"][0, -1])
                if cond == "aligned" and rings in (8, 16, "64_wh"):
                    meshes["native_" + str(rings)] = xyz
                row = dict(
                    block=name,
                    rings=rings,
                    condition=cond,
                    pose_m_deg=pose_pairs(
                        cpu(pred["camera_poses"][0]), oq.truth(names), 1.0
                    ),
                )
                for label, mesh in [("native", xyz), ("K", calibrated(xyz, oq.K))]:
                    distance = cast(mesh, origins, dirs)
                    row[label] = stats(distance, ref, origins[:, 2], dirs[:, 2])
                    pooled[str(rings) + "/" + cond + "/" + label].append(
                        (distance, ref, origins[:, 2], dirs[:, 2])
                    )
                    target_xyz = origins + ref[:, None] * dirs
                    uv = np.rint(
                        (target_xyz @ oq.K.T)[:, :2] / target_xyz[:, 2:]
                    ).astype(int)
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
        dest = artifacts / "meshes" / (name + ".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, frame=names[-1], K=oq.K, **meshes)
    metrics = {
        k: stats(*(np.concatenate(x) for x in zip(*v))) for k, v in pooled.items()
    }
    assert all(v["n"] == 1104 for v in metrics.values())
    aligned = {
        r["block"]: r for r in rows if r["rings"] == 8 and r["condition"] == "aligned"
    }
    shuffled_rows = {r["block"]: r for r in rows if r["condition"] == "shuffle"}
    assert len(aligned) == len(shuffled_rows) == 13
    diffs = {
        "b7": [r["native"]["delta_capped_cm_vs_m0"]["b7_8"] for r in aligned.values()],
        "shuffle": [
            r["native"]["capped_cm"] - shuffled_rows[k]["native"]["capped_cm"]
            for k, r in aligned.items()
        ],
    }
    return dict(
        blocks=rows,
        pooled_frustum=metrics,
        paired_8r={k: paired_blocks(v) for k, v in diffs.items()},
    )


def oq_route(model, oq, chunk):
    names = oq.meta["cam0"]
    truth = oq.truth(names)
    motion = arrays(oq.tar, "imu/continuous.npz")
    dev = next(model.parameters()).device
    rows = []
    for rings, cond in [
        (16, "aligned"),
        (8, "aligned"),
        (8, "burst"),
        (8, "burst_no_imu"),
        (0, "aligned"),
        (0, "no_imu"),
        (8, "matched"),
        (8, "delayed"),
        (8, "imu_zero"),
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
                    delayed=cond == "delayed",
                    match_support=cond in ("matched", "delayed", "imu_zero"),
                )
                if cond == "burst_no_imu":
                    p = replace(p, **{k: torch.zeros_like(getattr(p, k)) for k in IMU})
                elif cond == "no_imu":
                    p = blank_packet(p)
                elif cond == "imu_zero":
                    p = zero_motion(p)
                yield x, p

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):

            def chunks():
                frames_iter = iter(frames())
                while items := list(islice(frames_iter, chunk)):
                    yield join_frames(items)

            state, parts, deltas = None, [], []
            for x, p in prefetch(chunks()):
                out, state = model.forward_chunk(x.to(dev), p.to(dev), state)
                parts.append(cpu(out["camera_poses"][0]))
                deltas.append(cpu(out["adj_rel_poses"][0]))
            poses = np.concatenate(parts)
        row = dict(rings=rings, condition=cond, **trajectory(poses, truth))
        rel = np.linalg.inv(truth[:-1]) @ truth[1:]
        est = np.concatenate(deltas)[1:].astype("f8")
        dt = np.diff([oq.meta["frames"][k]["timestamp"] for k in names])
        vel = np.diff(truth[:, :3, 3], axis=0) / dt[:, None]
        accel = np.r_[
            0.0, np.linalg.norm(np.diff(vel, axis=0), axis=1) * 2 / (dt[1:] + dt[:-1])
        ]
        intervals = dict(
            turn=Rotation.from_matrix(rel[:, :3, :3]).magnitude() > np.deg2rad(5),
            acceleration=accel > 0.5,
            outage=outage[1:],
        )
        assert intervals["turn"].sum() == 152 and len(est) == 351
        row["turn_end_frames"] = (np.flatnonzero(intervals["turn"]) + 1).tolist()
        error = rel[:, :3, :3].transpose(0, 2, 1) @ est[:, :3, :3]
        row["adjacent_rotation_deg"] = np.rad2deg(
            Rotation.from_matrix(error).magnitude()
        ).tolist()
        for label, mask in intervals.items():
            if mask.any():
                error = np.linalg.inv(rel[mask]) @ est[mask]
                row[label] = dict(
                    count=int(mask.sum()),
                    t_mae_m=float(np.linalg.norm(error[:, :3, 3], axis=1).mean()),
                    r_mae_deg=float(
                        np.rad2deg(
                            Rotation.from_matrix(error[:, :3, :3]).magnitude()
                        ).mean()
                    ),
                )
        if outage.any():
            mask = outage[1:]
            assert mask.sum() == 6
            row["outage"]["step_length_ratio"] = float(
                np.linalg.norm(est[mask, :3, 3], axis=1).sum()
                / np.linalg.norm(rel[mask, :3, 3], axis=1).sum()
            )
        rows.append(row)
    timed = {
        r["condition"]: r
        for r in rows
        if r["condition"] in ("matched", "delayed", "imu_zero")
    }
    matched = timed["matched"]
    mask = np.zeros(351, bool)
    mask[np.array(matched["turn_end_frames"]) - 1] = True
    paired = {}
    for cond in ("delayed", "imu_zero"):
        diff = np.subtract(
            timed[cond]["adjacent_rotation_deg"], matched["adjacent_rotation_deg"]
        )
        paired[cond] = turn_bootstrap(diff, mask)
    return dict(routes=rows, paired_turns=paired)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("panel", "tum", "oq01", "all"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval_chunk", type=int, default=6)
    p.add_argument("--data_root", type=Path)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--packet", type=Path, default=PACKET)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    for k, v in dict(panel_per_scene=3, clip_len=12, width=504, height=280).items():
        p.add_argument("--" + k, type=int, default=v)
    args = p.parse_args()
    if args.suite != "oq01" and args.data_root is None:
        p.error("--data_root is required for validation and retention")
    path = args.output or OUT / "eval" / (args.suite + ".json")
    args.artifacts = path.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    model = MetricABot(args.weights).eval()
    state = load_checkpoint(args.checkpoint, model)
    result = dict(
        step=state["step"],
        arm=model.arm,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    )
    if state["step"] != 1200 or model.g.item() != 1.0:
        raise ValueError("Gate evaluation requires the predetermined step-1200 release")
    del state
    model.to(args.device)
    suites = ("panel", "tum", "oq01") if args.suite == "all" else (args.suite,)
    teacher = (
        MetricABot(args.weights).eval().to(args.device)
        if "panel" in suites or "tum" in suites
        else None
    )
    for suite in suites:
        cache = path.parent / (suite + ".json")
        if args.suite == "all" and cache.is_file():
            existing = json.loads(cache.read_text())
            if existing["checkpoint_sha256"] != result["checkpoint_sha256"]:
                raise ValueError("evaluation cache belongs to a different checkpoint")
            result[suite] = existing[suite]
            continue
        if suite == "oq01":
            oq = Oxford(args.packet)
            try:
                result[suite] = dict(
                    windows=oq_windows(model, oq, args.artifacts),
                    trajectory=oq_route(model, oq, args.eval_chunk),
                )
            finally:
                oq.tar.close()
        elif suite == "tum":
            result[suite] = retention(model, teacher, args)
        else:
            result[suite] = panel(model, teacher, args)
        save_json(
            cache, {k: result[k] for k in ("step", "arm", "checkpoint_sha256", suite)}
        )
    if args.suite == "all":
        card = scorecard(result)
        save_json(path.parent / "scorecard.json", card)
        print_scorecard(card)
        result["scorecard"] = card
    save_json(path, result)
    if args.device == "cpu":
        assert not torch.cuda.is_initialized()


def save_json(path, result):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2))
    tmp.replace(path)


if __name__ == "__main__":
    main()
