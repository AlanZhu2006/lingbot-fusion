"""Stage 0 Track A: Frozen LingBot-Map 2.0 Base Streaming evaluation across all 5 real benchmarks."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import cv2
import numpy as np
import torch

from lingbot_map2.models.gcr_stream import load_model
from token_field.m1v3.raster_codec import decode as decode_raster
from .math_utils import (
    cast_mesh,
    cover_resize_with_K,
    depth_silog_moments,
    pose_pairs_metrics,
    quat_xyzw_to_mat,
    ray_stats,
    silog_from_moments,
    trajectory_metrics,
    unproject_depth,
)
from .sdpa_stream import SDPACausalStream, forward_packed_differentiable
from .zero_train_gauge import (
    causal_lidar_gauge,
    evaluate_turn_errors,
    multi_interval_vio_scale,
    so3_complementary_fusion,
)

OQ01_SHA = "7c25af509bc3d3514893a7632d99d895e755f65b60bb2c53881e7ce4d2ca333a"
TUM_K = np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float32)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def arrays_from_tar(tar, name):
    with np.load(io.BytesIO(tar.extractfile(name).read()), allow_pickle=False) as f:
        return dict(f)


def open_tar_auto(path):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return tarfile.open(fileobj=io.BytesIO(raw), mode="r:"), sha


def rgb_from_tar(tar, member):
    buf = np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to decode {member}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_sdpa_sequence(native, rgbs_hwc, K_orig, *, scale_frames=8, window=64, size_wh=(512, 288), device="cuda"):
    """Run SDPACausalStream over a sequence of RGB frames with exact cover_resize K' = A @ K."""
    stream = SDPACausalStream(
        native, scale_frames=scale_frames, window=window, dtype=torch.bfloat16, export_layer11=True
    )
    poses_list, depths_list, confs_list, ks_list = [], [], [], []
    t0 = time.perf_counter()
    for rgb in rgbs_hwc:
        rgb_r, K_r, _ = cover_resize_with_K(rgb, K_orig, size_wh)
        ks_list.append(K_r)
        ten = torch.from_numpy(rgb_r).permute(2, 0, 1).float().div_(255.0)[None, None].to(device)
        res = stream.step(ten, depth=True)
        if res is not None:
            poses_list.append(res["poses_c2w"])
            depths_list.append(res["depth"][..., 0] if res["depth"].ndim == 4 else res["depth"])
            confs_list.append(res["depth_conf"])
    elapsed = time.perf_counter() - t0
    poses = np.concatenate(poses_list, axis=0)
    depths = np.concatenate(depths_list, axis=0)
    confs = np.concatenate(confs_list, axis=0)
    h11 = torch.cat(stream.layer11_compressed, dim=0).numpy() if stream.layer11_compressed else None
    return dict(
        poses_c2w=poses,
        depths=depths,
        depth_confs=confs,
        Ks=np.stack(ks_list, axis=0),
        layer11=h11,
        elapsed_s=float(elapsed),
        ms_per_frame=float(1000.0 * elapsed / max(len(rgbs_hwc), 1)),
    )


def verify_flashinfer_vs_sdpa(model, rgbs_hwc, K_orig, size_wh=(512, 288), n_frames=80):
    """Compare native FlashInfer PagedKVCache against pure-PyTorch SDPACausalStream across eviction."""
    sub = rgbs_hwc[:n_frames]
    dev = model.device
    # 1) Native FlashInfer stream
    nat_poses, nat_depths = [], []
    with model.create_stream(output_device="cpu") as stream:
        for rgb in sub:
            rgb_r, _, _ = cover_resize_with_K(rgb, K_orig, size_wh)
            ten = torch.from_numpy(rgb_r).permute(2, 0, 1).float().div_(255.0)[None, None]
            res = stream.online(ten)
            if res is not None:
                nat_poses.append(res["poses_c2w"])
                nat_depths.append(res["depth"][..., 0] if res["depth"].ndim == 4 else res["depth"])
    nat_poses = np.concatenate(nat_poses, axis=0)
    nat_depths = np.concatenate(nat_depths, axis=0)

    # 2) Pure-PyTorch SDPA stream
    sdpa = run_sdpa_sequence(model._native, sub, K_orig, scale_frames=8, window=64, size_wh=size_wh, device=dev)

    # 3) Checkpoints: init (0..7), first online (8), first eviction (72 -> 73rd frame)
    def diff_slice(idx):
        return dict(
            max_pose_abs=float(np.abs(nat_poses[idx] - sdpa["poses_c2w"][idx]).max()),
            max_trans_abs=float(np.abs(nat_poses[idx, :3, 3] - sdpa["poses_c2w"][idx, :3, 3]).max()),
            max_depth_abs=float(np.abs(nat_depths[idx] - sdpa["depths"][idx]).max()),
        )

    out = dict(
        n_frames=int(len(sub)),
        all_max_pose_abs=float(np.abs(nat_poses - sdpa["poses_c2w"]).max()),
        all_max_trans_abs=float(np.abs(nat_poses[:, :3, 3] - sdpa["poses_c2w"][:, :3, 3]).max()),
        all_max_depth_abs=float(np.abs(nat_depths - sdpa["depths"]).max()),
        frame_0=diff_slice(0),
        frame_8=diff_slice(8),
        frame_72_first_evict=diff_slice(72) if len(sub) > 72 else None,
        frame_last=diff_slice(len(sub) - 1),
    )

    # 4) Differentiable packed frame-masked SDPA parity on first 16 frames
    imgs_16 = torch.stack([
        torch.from_numpy(cover_resize_with_K(r, K_orig, size_wh)[0]).permute(2, 0, 1).float().div_(255.0)
        for r in sub[:16]
    ], dim=0)[None].to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pose_enc_packed, _ = forward_packed_differentiable(model._native, imgs_16, scale_frames=8, window=64)
    from lingbot_map2.utils.pose_enc import decode_predictions
    dec = decode_predictions({"pose_enc": pose_enc_packed}, (size_wh[1], size_wh[0]), output_device="cpu")
    out["packed_vs_sdpa_16f_max_pose_abs"] = float(
        np.abs(dec["poses_c2w"] - sdpa["poses_c2w"][:16]).max()
    )
    return out


def eval_oq01(model, packet_path, out_dir, size_wh=(512, 288)):
    tar, sha = open_tar_auto(packet_path)
    assert sha == OQ01_SHA, f"OQ01 SHA mismatch: {sha}"
    try:
        meta = json.load(tar.extractfile("manifest.json"))
        K_orig = np.asarray(meta["K"], dtype=np.float32)
        orig_w, orig_h = meta["size"]
        names = meta["cam0"]
        truth = np.stack([meta["frames"][n]["T_world_cam"] for n in names], axis=0)
        rgbs = [rgb_from_tar(tar, f"rgb/{n}.jpg") for n in names]
        motion = arrays_from_tar(tar, "imu/continuous.npz")

        # 1) FlashInfer vs SDPA parity on first 80 frames
        parity = verify_flashinfer_vs_sdpa(model, rgbs, K_orig, size_wh=size_wh, n_frames=80)

        # 2) Task B: 352-frame streaming under A=8 (native) and A=1 (strict frame-1 causal)
        route_results = {}
        artifacts_dir = out_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Preload sparse rasters resized to (512, 288) with nearest-exact / z-buffer preserving hits
        sparse_by_ring = {}
        for rings in (4, 8, 16):
            zs = []
            for n in names:
                z = np.zeros((orig_h, orig_w), dtype=np.float32)
                obs = arrays_from_tar(tar, f"obs/{n}.npz")
                if f"idx{rings}" not in obs:
                    obs = decode_raster(obs, arrays_from_tar(tar, f"extra/{n}.npz"))
                z.ravel()[obs[f"idx{rings}"]] = obs[f"z{rings}"]
                _, z_r, _, _ = cover_resize_with_K(rgbs[0], K_orig, size_wh, depth=z)
                zs.append(z_r)
            sparse_by_ring[rings] = zs

        # Compute exact OQ01 burst outage mask matching eval_m1v3.py (6 frames starting at 176)
        outage_mask = np.zeros(len(names), dtype=bool)
        outage_mask[176:182] = True

        for A in (8, 1):
            run = run_sdpa_sequence(
                model._native, rgbs, K_orig, scale_frames=A, window=64, size_wh=size_wh, device=model.device
            )
            np.savez_compressed(
                artifacts_dir / f"oq01_A{A}.npz",
                poses_c2w=run["poses_c2w"].astype(np.float32),
                depths=run["depths"].astype(np.float16),
                depth_confs=run["depth_confs"].astype(np.float16),
                Ks=run["Ks"].astype(np.float32),
                layer11=run["layer11"].astype(np.float16),
                truth=truth.astype(np.float32),
            )
            entry = dict(
                scale_frames=A,
                ms_per_frame=run["ms_per_frame"],
                raw_rgb=trajectory_metrics(run["poses_c2w"], truth),
                raw_turns=evaluate_turn_errors(run["poses_c2w"], truth),
                gauge_probes={},
            )
            # Zero-training LiDAR range gauges: 4r, 8r, 16r, and 8r 6-frame burst
            ones = np.ones(len(names), dtype=np.float32)
            for rings in (4, 8, 16):
                g = causal_lidar_gauge(run["poses_c2w"], run["depths"], sparse_by_ring[rings], ones)
                entry["gauge_probes"][f"{rings}r_live"] = dict(
                    final_sigma=g["final_sigma"], **trajectory_metrics(g["live_poses"], truth)
                )
                entry["gauge_probes"][f"{rings}r_map"] = dict(
                    final_sigma=g["final_sigma"], **trajectory_metrics(g["map_poses"], truth)
                )
            lv_burst = (~outage_mask).astype(np.float32)
            gb = causal_lidar_gauge(run["poses_c2w"], run["depths"], sparse_by_ring[8], lv_burst)
            entry["gauge_probes"]["8r_burst_live"] = dict(
                final_sigma=gb["final_sigma"], **trajectory_metrics(gb["live_poses"], truth)
            )
            # Zero-training 3-interval VIO scale on 0r + IMU
            vio3 = multi_interval_vio_scale(
                run["poses_c2w"],
                motion["imu_rotvec"],
                motion["imu_acc_v"],
                motion["imu_acc_p"],
                motion["imu_dt"],
                motion["imu_valid"],
                lag=3,
            )
            p_vio = run["poses_c2w"].copy()
            c0 = p_vio[0, :3, 3].copy()
            p_vio[:, :3, 3] = c0 + vio3["sigma_deming"] * (p_vio[:, :3, 3] - c0)
            entry["gauge_probes"]["0r_vio3_deming"] = dict(vio=vio3, **trajectory_metrics(p_vio, truth))

            # Zero-training SO(3) complementary rotation update (matched / delayed / imu_zero)
            so3_probes = {}
            for cond, suf in (("matched", ""), ("delayed", "_delayed")):
                p_rot = so3_complementary_fusion(
                    gb["live_poses"], motion["imu_rotvec" + suf], motion["imu_valid" + suf], alpha=0.80
                )
                so3_probes[cond] = evaluate_turn_errors(p_rot, truth)
            p_zero = so3_complementary_fusion(
                gb["live_poses"], np.zeros_like(motion["imu_rotvec"]), motion["imu_valid"], alpha=0.80
            )
            so3_probes["imu_zero"] = evaluate_turn_errors(p_zero, truth)
            entry["so3_probes"] = so3_probes
            route_results[f"A{A}"] = entry

        # 3) Task A: 13 3-frame evaluation windows (A=3 endpoint, exact 1,104 withheld rays)
        pooled = defaultdict(list)
        win_rows = []
        for w in meta["windows"]:
            if w["split"] != "evaluation":
                continue
            wid, wframes = w["id"], w["frames"]
            w_rgbs = [rgb_from_tar(tar, f"rgb/{n}.jpg") for n in wframes]
            w_truth = np.stack([meta["frames"][n]["T_world_cam"] for n in wframes], axis=0)
            targets = arrays_from_tar(tar, f"score/{wid}.npz")
            fmask = targets["frustum"]
            origins, dirs, ref = (targets[k][fmask] for k in ("origin", "direction", "reference"))

            run_w = run_sdpa_sequence(
                model._native, w_rgbs, K_orig, scale_frames=3, window=64, size_wh=size_wh, device=model.device
            )
            d_last = run_w["depths"][-1]
            K_r = run_w["Ks"][-1]
            # Unproject with exact transformed K' = A @ K (calibrated rays!)
            xyz_raw = unproject_depth(d_last, K_r)
            # Also evaluate zero-training 8r/16r median-scaled depth (causal anchor on frame 2!)
            obs8 = arrays_from_tar(tar, f"obs/{wframes[-1]}.npz")
            z8 = np.zeros((orig_h, orig_w), dtype=np.float32)
            z8.ravel()[obs8["idx8"]] = obs8["z8"]
            _, z8_r, _, _ = cover_resize_with_K(w_rgbs[-1], K_orig, size_wh, depth=z8)
            hit8 = (z8_r > 1e-3) & (d_last > 1e-4)
            scale8 = float(np.exp(np.median(np.log(z8_r[hit8]) - np.log(d_last[hit8])))) if hit8.any() else 1.0
            xyz_s8 = xyz_raw * scale8

            z16 = np.zeros((orig_h, orig_w), dtype=np.float32)
            z16.ravel()[obs8["idx16"]] = obs8["z16"]
            _, z16_r, _, _ = cover_resize_with_K(w_rgbs[-1], K_orig, size_wh, depth=z16)
            hit16 = (z16_r > 1e-3) & (d_last > 1e-4)
            scale16 = float(np.exp(np.median(np.log(z16_r[hit16]) - np.log(d_last[hit16])))) if hit16.any() else 1.0
            xyz_s16 = xyz_raw * scale16

            row = dict(
                block=wid,
                scale8=scale8,
                scale16=scale16,
                pose_02_raw=pose_pairs_metrics(run_w["poses_c2w"], w_truth, 1.0),
                pose_02_s8=pose_pairs_metrics(run_w["poses_c2w"], w_truth, scale8),
            )
            for tag, mesh in (("raw_K", xyz_raw), ("scaled_8r_K", xyz_s8), ("scaled_16r_K", xyz_s16)):
                dist = cast_mesh(mesh, origins, dirs)
                row[tag] = ray_stats(dist, ref, origins[:, 2], dirs[:, 2])
                pooled[tag].append((dist, ref, origins[:, 2], dirs[:, 2]))
            win_rows.append(row)

        pooled_summary = {}
        for tag, items in pooled.items():
            d_all, r_all, oz_all, dz_all = (np.concatenate(xs) for xs in zip(*items))
            pooled_summary[tag] = ray_stats(d_all, r_all, oz_all, dz_all)

        return dict(
            packet_sha256=sha,
            sdpa_parity=parity,
            routes=route_results,
            task_a_pooled=pooled_summary,
            task_a_windows=win_rows,
        )
    finally:
        tar.close()


def eval_extra_packet(model, tar_path, name, out_dir, size_wh=(512, 288)):
    tar, sha = open_tar_auto(tar_path)
    try:
        meta = json.load(tar.extractfile("manifest.json"))
        K_orig = np.asarray(meta["K"], dtype=np.float32)
        ids = meta["cam0"]
        truth = np.stack([meta["frames"][fid]["T_world_cam"] for fid in ids], axis=0)
        valid_mask = np.array([bool(meta["frames"][fid].get("score_valid", True)) for fid in ids], dtype=bool)
        rgbs = [rgb_from_tar(tar, f"rgb/{fid}.jpg") for fid in ids]
        has_imu = "imu/continuous.npz" in tar.getnames()
        motion = arrays_from_tar(tar, "imu/continuous.npz") if has_imu else None

        artifacts_dir = out_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        out = dict(name=name, sha256=sha, frames=len(ids), score_valid=int(valid_mask.sum()), runs={})

        for A in (8, 1):
            run = run_sdpa_sequence(
                model._native, rgbs, K_orig, scale_frames=A, window=64, size_wh=size_wh, device=model.device
            )
            if A == 8:
                np.savez_compressed(
                    artifacts_dir / f"{name}_A8.npz",
                    poses_c2w=run["poses_c2w"].astype(np.float32),
                    depths=run["depths"].astype(np.float16),
                    Ks=run["Ks"].astype(np.float32),
                    layer11=run["layer11"].astype(np.float16),
                    truth=truth.astype(np.float32),
                    valid_mask=valid_mask,
                )
            entry = dict(
                scale_frames=A,
                ms_per_frame=run["ms_per_frame"],
                raw_rgb=trajectory_metrics(run["poses_c2w"], truth, valid_mask=valid_mask),
                raw_turns=evaluate_turn_errors(run["poses_c2w"][valid_mask], truth[valid_mask]),
            )
            if has_imu and motion is not None:
                vio_probes = {}
                for lag in (1, 3, 5):
                    v = multi_interval_vio_scale(
                        run["poses_c2w"],
                        motion["imu_rotvec"],
                        motion["imu_acc_v"],
                        motion["imu_acc_p"],
                        motion["imu_dt"],
                        motion["imu_valid"],
                        lag=lag,
                    )
                    p_sc = run["poses_c2w"].copy()
                    c0 = p_sc[0, :3, 3].copy()
                    p_sc[:, :3, 3] = c0 + v["sigma_deming"] * (p_sc[:, :3, 3] - c0)
                    vio_probes[f"lag{lag}_deming"] = dict(
                        vio=v, **trajectory_metrics(p_sc, truth, valid_mask=valid_mask)
                    )
                    p_inv = run["poses_c2w"].copy()
                    p_inv[:, :3, 3] = c0 + v["sigma_inv"] * (p_inv[:, :3, 3] - c0)
                    vio_probes[f"lag{lag}_inv"] = dict(
                        sigma_inv=v["sigma_inv"], **trajectory_metrics(p_inv, truth, valid_mask=valid_mask)
                    )
                entry["vio_probes"] = vio_probes
                # SO(3) complementary rotation update (matched vs delayed vs zero)
                so3_p = {}
                for cond, suf in (("matched", ""), ("delayed", "_delayed")):
                    if "imu_rotvec" + suf in motion:
                        pr = so3_complementary_fusion(
                            run["poses_c2w"], motion["imu_rotvec" + suf], motion["imu_valid" + suf], alpha=0.80
                        )
                        so3_p[cond] = evaluate_turn_errors(pr[valid_mask], truth[valid_mask])
                pz = so3_complementary_fusion(
                    run["poses_c2w"], np.zeros_like(motion["imu_rotvec"]), motion["imu_valid"], alpha=0.80
                )
                so3_p["imu_zero"] = evaluate_turn_errors(pz[valid_mask], truth[valid_mask])
                entry["so3_probes"] = so3_p
            out["runs"][f"A{A}"] = entry
        return out
    finally:
        tar.close()


def _associate_times(src_t, dst_t, max_diff):
    out = {}
    idx = np.searchsorted(dst_t, src_t)
    for i, j in enumerate(idx):
        best_j, best_d = None, max_diff
        for cand in (j - 1, j):
            if 0 <= cand < len(dst_t):
                d = abs(float(src_t[i] - dst_t[cand]))
                if d < best_d:
                    best_d, best_j = d, int(cand)
        if best_j is not None:
            out[i] = best_j
    return out


def eval_tum8(model, tum_root, size_wh=(512, 288)):
    base = Path(tum_root)
    if (base / "tum").is_dir():
        base = base / "tum"
    seq_dirs = sorted(base.glob("rgbd_dataset_freiburg3_*"))
    rows = []
    for d in seq_dirs:
        rgb_txt = np.loadtxt(d / "rgb.txt", dtype=str, ndmin=2)
        dep_txt = np.loadtxt(d / "depth.txt", dtype=str, ndmin=2)
        gt = np.loadtxt(d / "groundtruth.txt")
        times = rgb_txt[:, 0].astype(np.float64)
        pose_map = _associate_times(times, gt[:, 0], 0.02)
        ids = sorted(pose_map)
        dep_map = _associate_times(times[ids], dep_txt[:, 0].astype(np.float64), 0.005)
        gt_rows = gt[[pose_map[i] for i in ids]]
        gt_poses = np.tile(np.eye(4, dtype=np.float64), (len(ids), 1, 1))
        gt_poses[:, :3, :3] = quat_xyzw_to_mat(gt_rows[:, 4:8])
        gt_poses[:, :3, 3] = gt_rows[:, 1:4]

        # Run native FlashInfer stream (model loaded with max_frames=4096 so all TUM seqs fit!)
        t0 = time.perf_counter()
        poses_list = []
        moments = np.zeros(3, dtype=np.float64)
        pending_depths = []
        with model.create_stream(output_device="cpu") as stream:
            for k, orig_i in enumerate(ids):
                bgr = cv2.imread(str(d / rgb_txt[orig_i, 1]))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if k in dep_map:
                    dep_raw = cv2.imread(str(d / dep_txt[dep_map[k], 1]), cv2.IMREAD_UNCHANGED)
                    dep = (dep_raw.astype(np.float32) / 5000.0) if dep_raw is not None else np.zeros(rgb.shape[:2], np.float32)
                else:
                    dep = np.zeros(rgb.shape[:2], np.float32)
                rgb_r, dep_r, _, _ = cover_resize_with_K(rgb, TUM_K, size_wh, depth=dep)
                dep_r = np.where((dep_r > 1e-3) & (dep_r <= 5.0), dep_r, 0.0)
                pending_depths.append(dep_r)
                ten = torch.from_numpy(rgb_r).permute(2, 0, 1).float().div_(255.0)[None, None]
                res = stream.online(ten)
                if res is not None:
                    poses_list.append(res["poses_c2w"])
                    d_pred = res["depth"][..., 0] if res["depth"].ndim == 4 else res["depth"]
                    for dp_i, dg_i in zip(d_pred, pending_depths):
                        moments += depth_silog_moments(dp_i, dg_i)
                    pending_depths.clear()
        elapsed = time.perf_counter() - t0
        est_poses = np.concatenate(poses_list, axis=0)
        tm = trajectory_metrics(est_poses, gt_poses)
        rows.append(dict(
            scene=d.name,
            frames=int(len(ids)),
            ms_per_frame=float(1000.0 * elapsed / max(len(ids), 1)),
            sim3_ate_m=tm["sim3_ate_m"],
            sim3_ate_mm=float(1000.0 * tm["sim3_ate_m"]),
            sim3_scale=tm["sim3_scale"],
            si_log_depth_rmse=silog_from_moments(moments),
            valid_depth_pixels=int(moments[0]),
        ))
    return dict(
        n_sequences=len(rows),
        mean_sim3_ate_mm=float(np.mean([r["sim3_ate_mm"] for r in rows])) if rows else None,
        mean_si_log=float(np.mean([r["si_log_depth_rmse"] for r in rows if r["si_log_depth_rmse"] is not None])) if rows else None,
        sequences=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--oq01_packet", type=Path, required=True)
    p.add_argument("--extra_dir", type=Path, required=True)
    p.add_argument("--tum_root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--max_frames", type=int, default=4096)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[stage0] Loading LingBot-Map 2.0 from {args.checkpoint} (max_frames={args.max_frames})...", flush=True)
    model = load_model(
        args.checkpoint,
        config=args.config,
        device="cuda:0",
        depth=True,
        compile=args.compile,
        max_frames=args.max_frames,
    )

    summary = dict(checkpoint=str(args.checkpoint), max_frames=args.max_frames, results={})

    # 1) OQ01 (cacheable per-benchmark for preemption safety)
    oq_cache = args.output_dir / "oq01.json"
    if oq_cache.is_file():
        print("[stage0] Reusing cached oq01.json", flush=True)
        summary["results"]["oq01"] = json.loads(oq_cache.read_text())
    else:
        print("[stage0] Running OQ01 (parity + A8 + A1 + Task A + zero-train gauge)...", flush=True)
        res = eval_oq01(model, args.oq01_packet, args.output_dir)
        save_json(oq_cache, res)
        summary["results"]["oq01"] = res

    # 2) Extra real packets (Hilti-2026, Blenheim-02, Bodleian-02)
    for name, fname in (
        ("hilti_f6_run1", "hilti_f6_run1.tar"),
        ("oxford_blenheim02", "oxford_blenheim02.tar"),
        ("oxford_bodleian02", "oxford_bodleian02.tar"),
    ):
        cache = args.output_dir / f"{name}.json"
        if cache.is_file():
            print(f"[stage0] Reusing cached {name}.json", flush=True)
            summary["results"][name] = json.loads(cache.read_text())
        else:
            print(f"[stage0] Running {name} (A8 + A1 + VIO/SO3 probes)...", flush=True)
            res = eval_extra_packet(model, args.extra_dir / fname, name, args.output_dir)
            save_json(cache, res)
            summary["results"][name] = res

    # 3) TUM-Dynamics 8 sequences
    tum_cache = args.output_dir / "tum8.json"
    if tum_cache.is_file():
        print("[stage0] Reusing cached tum8.json", flush=True)
        summary["results"]["tum8"] = json.loads(tum_cache.read_text())
    else:
        print("[stage0] Running TUM-Dynamics 8 sequences...", flush=True)
        res = eval_tum8(model, args.tum_root)
        save_json(tum_cache, res)
        summary["results"]["tum8"] = res

    save_json(args.output_dir / "summary.json", summary)
    print("[stage0] ALL 5 BENCHMARKS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
