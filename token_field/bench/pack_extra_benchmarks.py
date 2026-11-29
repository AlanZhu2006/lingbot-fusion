"""Build sealed, SHA-256-verified extra real-world evaluation packets on CPU.

Produces compact 504x280 pinhole-rectified evaluation archives matching the exact
oq01_m1_data.tar camera/IMU contract (K = [[252,0,251.5],[0,252,139.5],[0,0,1]]):
  1. hilti_f6_run1.tar      — Hilti-Trimble 2026 floor_6_2025-07-07_run_1
                              (0-ring LiDAR, 219 3Hz keyframes, 1000Hz raw Forster IMU,
                               exact 180-deg upright SO(3) rectification R_rect=diag(-1,-1,1)).
  2. oxford_blenheim02.tar  — Oxford Spires blenheim-palace-02 (365 cam0 frames, 360 tight GT).
  3. oxford_bodleian02.tar  — Oxford Spires bodleian-library-02 (307 cam0 frames, 307 tight GT).

Run on CPU only:
  CUDA_VISIBLE_DEVICES='' PYTHONPATH=/home/asus/Research/revisit-geometry \
    /home/asus/miniconda3/envs/pi3x/bin/python -B -m token_field.bench.pack_extra_benchmarks
"""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import struct
import tarfile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from token_field.m1v3.sensors import empty_motion, preintegrate_imu_segment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/token-field-sota-bench/extra_packets"
OXFORD_ROOT = Path("/home/asus/datasets/oxford_spires")
HILTI_ROOT = Path("/home/asus/datasets/hilti_trimble_2026")

K_OUT = np.array([[252.0, 0.0, 251.5], [0.0, 252.0, 139.5], [0.0, 0.0, 1.0]], dtype=np.float64)
SIZE = (504, 280)


def add_bytes(tar, name, data: bytes):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def add_npz(tar, name, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    add_bytes(tar, name, buf.getvalue())


def write_sealed_tar(dest: Path, builder):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tar.tmp")
    with (
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as tf,
    ):
        summary = builder(tf)
    tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    (dest.with_suffix(".tar.sha256")).write_text(f"{digest}  {dest.name}\n")
    summary["tar_path"] = str(dest)
    summary["tar_bytes"] = dest.stat().st_size
    summary["sha256"] = digest
    return summary


def load_hilti_imu(db_path: Path):
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    imu_tid = [r[0] for r in cur.execute("SELECT id, name FROM topics").fetchall() if "imu" in r[1]][0]
    ts, gs, accs = [], [], []
    for _, blob in cur.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (imu_tid,)
    ):
        sec, nsec, flen = struct.unpack_from("<iII", blob, 4)
        off = 16 + flen
        if (off - 4) % 8:
            off += 8 - ((off - 4) % 8)
        gx, gy, gz = struct.unpack_from("<3d", blob, off + 104)
        ax, ay, az = struct.unpack_from("<3d", blob, off + 200)
        ts.append(sec + nsec * 1e-9)
        gs.append((gx, gy, gz))
        accs.append((ax, ay, az))
    con.close()
    t = np.asarray(ts, dtype=np.float64)
    g = np.asarray(gs, dtype=np.float64)
    a = np.asarray(accs, dtype=np.float64)
    assert np.all(np.diff(t) > 0), "Hilti IMU timestamps must be strictly increasing"
    return t, a, g


def pack_hilti():
    seq_dir = HILTI_ROOT / "extracted/floor_6_2025-07-07_run_1"
    gt = np.loadtxt(HILTI_ROOT / "groundtruth/floor_6_2025-07-07_run_1.txt")
    gt_ts, gt_p, gt_q = gt[:, 0], gt[:, 1:4], gt[:, 4:8]

    # Use cam1 (forward-facing unobstructed view of construction site; cam0 looks past operator's red helmet).
    cam_names, cam_ts = [], []
    for line in (seq_dir / "cam1_timestamps.txt").read_text().splitlines():
        if line.strip():
            name, t = line.split()
            cam_names.append(name)
            cam_ts.append(float(t))
    cam_ts = np.asarray(cam_ts, dtype=np.float64)

    # Exact Kalibr pinhole-equidistant calibration for cam0 & cam1 (kalibr_imucam_chain.yaml)
    T_cam0_imu = np.array(
        [
            [0.017214474772216132, -0.0008034642120502422, -0.9998514971252359, 0.020670851120764513],
            [0.9998263174555488, -0.007128426214556394, 0.017219769539067287, 0.015539085669546057],
            [-0.007141203091335369, -0.9999742696614562, 0.0006806125511055194, -0.01575188948566258],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_cam1_imu = np.array(
        [
            [0.001140211562142969, 0.008293988154741392, 0.999964954224936475, -0.019723393561283168],
            [0.999968061816069342, -0.007919642587677703, -0.001074527381689296, 0.014881385860452550],
            [0.007910452920289310, 0.999934242348850422, -0.008302753327868798, -0.024122617432500697],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_cam0_cam1 = T_cam0_imu @ np.linalg.inv(T_cam1_imu)

    K_in = np.array(
        [
            [465.43630225493564, 0.0, 733.436396975063],
            [0.0, 465.4719940813323, 718.7408714249976],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D_in = np.array(
        [0.024723386256038673, -0.010754674082879279, -0.0016168993760219885, 0.00013675348254771203],
        dtype=np.float64,
    )
    timeshift = -0.0065666869131007294
    # Exact rigid SO(3) virtual horizon rectification for 200-deg fisheye cam1:
    # 180-deg upright roll + -45-deg pitch to level horizon (~-1.0g along +Y, 0% helmet occlusion).
    R_rect = Rotation.from_euler("x", -45.0, degrees=True).as_matrix() @ np.diag([-1.0, -1.0, 1.0])
    T_rect_inv = np.eye(4, dtype=np.float64)
    T_rect_inv[:3, :3] = R_rect.T
    R_ci = R_rect @ T_cam1_imu[:3, :3]

    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K_in, D_in, R_rect, K_OUT, SIZE, cv2.CV_32FC1)
    t_imu, acc_imu, gyr_imu = load_hilti_imu(
        HILTI_ROOT / "data/floor_6/2025-07-07/run_1/rosbag/rosbag.db3"
    )

    # Select ~3 Hz keyframes strictly inside GT and IMU coverage
    lo_t = max(gt_ts[0] + 0.05, t_imu[0] - timeshift + 0.05)
    hi_t = min(gt_ts[-1] - 0.05, t_imu[-1] - timeshift - 0.05)
    valid = np.flatnonzero((cam_ts >= lo_t) & (cam_ts <= hi_t))
    kf_ids = valid[::10]  # 30 Hz / 10 = 3 Hz (~219 frames)
    kf_ts = cam_ts[kf_ids]

    nearest = np.clip(np.searchsorted(gt_ts, kf_ts), 1, len(gt_ts) - 1)
    choose_prev = np.abs(kf_ts - gt_ts[nearest - 1]) < np.abs(kf_ts - gt_ts[nearest])
    gt_match = np.where(choose_prev, nearest - 1, nearest)
    max_gt_dt_ms = float(np.abs(kf_ts - gt_ts[gt_match]).max() * 1000.0)
    assert max_gt_dt_ms < 5.0, f"expected exact GT timestamp match, got {max_gt_dt_ms} ms"

    # Interpolate GT cam0 pose to exact cam1 exposure timestamp, then transform cam0 -> cam1 -> cam1_rect
    gt_rot = Slerp(gt_ts, Rotation.from_quat(gt_q))
    n = len(kf_ids)
    poses = np.zeros((n, 4, 4), dtype=np.float64)
    interp_R = gt_rot(kf_ts).as_matrix()
    interp_p = np.stack([np.interp(kf_ts, gt_ts, gt_p[:, c]) for c in range(3)], axis=1)
    for j in range(n):
        T_w_c0 = np.eye(4, dtype=np.float64)
        T_w_c0[:3, :3] = interp_R[j]
        T_w_c0[:3, 3] = interp_p[j]
        # p_rect = R_rect @ p_cam1 => T_world_rect = T_world_cam0 @ T_cam0_cam1 @ inv(T_rect)
        poses[j] = T_w_c0 @ T_cam0_cam1 @ T_rect_inv

    motion = empty_motion(n)
    delayed = empty_motion(n)
    gyro_errs_deg = []
    turn_errs_deg = []
    for j in range(1, n):
        t0, t1 = kf_ts[j - 1] + timeshift, kf_ts[j] + timeshift
        vals = preintegrate_imu_segment(t_imu, acc_imu, gyr_imu, t0, t1, R_ci)
        for k, v in zip(("imu_rotvec", "imu_acc_v", "imu_acc_p", "imu_dt"), vals):
            motion[k][j] = v
        motion["imu_valid"][j] = 1.0

        # Verify gyro accuracy directly against rectified GT relative rotation
        R_gt = poses[j - 1, :3, :3].T @ poses[j, :3, :3]
        R_im = Rotation.from_rotvec(motion["imu_rotvec"][j]).as_matrix()
        err = float(np.rad2deg(Rotation.from_matrix(R_gt.T @ R_im).magnitude()))
        mag = float(np.rad2deg(Rotation.from_matrix(R_gt).magnitude()))
        gyro_errs_deg.append(err)
        if mag > 5.0:
            turn_errs_deg.append(err)

        # Causal history-only delayed IMU (3-frame historical interval, strictly no future leak)
        if j >= 4:
            dt0, dt1 = kf_ts[j - 4] + timeshift, kf_ts[j - 3] + timeshift
            dvals = preintegrate_imu_segment(t_imu, acc_imu, gyr_imu, dt0, dt1, R_ci)
            for k, v in zip(("imu_rotvec", "imu_acc_v", "imu_acc_p", "imu_dt"), dvals):
                delayed[k][j] = v
            delayed["imu_valid"][j] = 1.0

    med_acc_v = np.median(motion["imu_acc_v"][1:], axis=0)
    assert med_acc_v[1] < -0.92, f"rectified upright camera must have specific force ~ -1g along +Y, got {med_acc_v}"
    assert np.median(gyro_errs_deg) < 0.25, f"gyro error too large: {np.median(gyro_errs_deg)}"
    assert np.mean(turn_errs_deg) < 0.25, f"turn gyro error too large: {np.mean(turn_errs_deg)}"

    imu_bundle = dict(motion)
    for k, v in delayed.items():
        imu_bundle[k + "_delayed"] = v

    sample_rect_path = OUT / "hilti_f6_run1_sample_upright.jpg"

    def build(tf):
        names = []
        frames = {}
        for j, idx in enumerate(kf_ids):
            fid = f"cam0_{j:04d}"
            names.append(fid)
            src_img = cv2.imread(str(seq_dir / "cam1" / cam_names[idx]))
            assert src_img is not None and src_img.shape[:2] == (1440, 1472)
            rect = cv2.remap(src_img, m1, m2, cv2.INTER_AREA)
            if j == 50:
                cv2.imwrite(str(sample_rect_path), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ok, jpg = cv2.imencode(".jpg", rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            add_bytes(tf, f"rgb/{fid}.jpg", jpg.tobytes())
            frames[fid] = dict(
                timestamp=float(kf_ts[j]),
                native="cam1/" + cam_names[idx],
                T_world_cam=poses[j].tolist(),
                score_valid=True,
            )
        add_npz(tf, "imu/continuous.npz", **imu_bundle)
        length_m = float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())
        meta = dict(
            schema="extra_route_v1",
            dataset="hilti_trimble_2026",
            sequence="floor_6_2025-07-07_run_1",
            camera="cam1_rectified",
            K=K_OUT.tolist(),
            size=list(SIZE),
            has_lidar=False,
            has_imu=True,
            imu_rate_hz=1000.0,
            rectification="cam1 fisheye pinhole-equidistant -> 504x280 90deg HFOV pinhole with exact SO(3) R_rect=Rx(-45deg)@diag(-1,-1,1)",
            cam0=names,
            frames=frames,
            diagnostics=dict(
                frames=n,
                length_m=length_m,
                max_gt_dt_ms=max_gt_dt_ms,
                gyro_median_deg=float(np.median(gyro_errs_deg)),
                gyro_mean_deg=float(np.mean(gyro_errs_deg)),
                turn_count=len(turn_errs_deg),
                turn_gyro_mean_deg=float(np.mean(turn_errs_deg)),
                median_imu_acc_v=med_acc_v.tolist(),
            ),
        )
        add_bytes(tf, "manifest.json", json.dumps(meta, allow_nan=False).encode())
        return meta["diagnostics"]

    return write_sealed_tar(OUT / "hilti_f6_run1.tar", build)


def pack_oxford_extra(seq_name: str, out_name: str):
    spec = yaml.safe_load((OXFORD_ROOT / "calib/cam0.yaml").read_text())
    K_in = np.array(spec["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D_in = np.array(spec["distortion_coefficients"]["data"], dtype=np.float64)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K_in, D_in, np.eye(3), K_OUT, SIZE, cv2.CV_32FC1)

    seq_dir = OXFORD_ROOT / seq_name
    imgs = sorted((seq_dir / "images/cam0").glob("*.jpg"))
    ts = np.array([float(p.stem) for p in imgs], dtype=np.float64)
    gt = np.loadtxt(seq_dir / "trajectory/hba-tum_cam0.txt")
    gt_ts, unique = np.unique(gt[:, 0], return_index=True)
    gt_p = gt[unique, 1:4]
    gt_rot = Slerp(gt_ts, Rotation.from_quat(gt[unique, 4:8]))

    keep = np.flatnonzero((ts >= gt_ts[0]) & (ts <= gt_ts[-1]))
    ts_k = ts[keep]
    imgs_k = [imgs[i] for i in keep]

    idx = np.clip(np.searchsorted(gt_ts, ts_k), 1, len(gt_ts) - 1)
    bracket_gap = gt_ts[idx] - gt_ts[idx - 1]
    score_valid = bracket_gap <= 1.5

    interp_R = gt_rot(ts_k).as_matrix()
    interp_p = np.stack([np.interp(ts_k, gt_ts, gt_p[:, c]) for c in range(3)], axis=1)
    poses = np.tile(np.eye(4, dtype=np.float64), (len(ts_k), 1, 1))
    poses[:, :3, :3] = interp_R
    poses[:, :3, 3] = interp_p

    # Kinematic speed sanity gate: detect and exclude corrupt HBA GT teleports (> 5.0 m/s),
    # e.g. Bodleian-02's final 3 frames (114.4 m, 33.0 m, 91.9 m jumps at 10.8-102.1 m/s).
    step_dp = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    step_dt = np.maximum(np.diff(ts_k), 1e-6)
    step_speed = step_dp / step_dt
    teleport_steps = np.flatnonzero(step_speed > 5.0)
    if len(teleport_steps):
        first_bad = int(teleport_steps[0]) + 1
        score_valid[first_bad:] = False
        pre_tail_end = first_bad
    else:
        pre_tail_end = len(ts_k)

    def build(tf):
        names = []
        frames = {}
        for j, (img_path, t_val, ok_gt) in enumerate(zip(imgs_k, ts_k, score_valid)):
            fid = f"cam0_{j:04d}"
            names.append(fid)
            native = cv2.imread(str(img_path))
            assert native is not None and native.shape[:2] == (1080, 1440)
            rect = cv2.remap(native, m1, m2, cv2.INTER_LINEAR)
            ok, jpg = cv2.imencode(".jpg", rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            add_bytes(tf, f"rgb/{fid}.jpg", jpg.tobytes())
            frames[fid] = dict(
                timestamp=float(t_val),
                native=img_path.name,
                T_world_cam=poses[j].tolist(),
                score_valid=bool(ok_gt),
                gt_bracket_gap_s=float(bracket_gap[j]),
            )
        raw_length_m = float(step_dp.sum())
        clean_length_m = float(step_dp[: max(0, pre_tail_end - 1)].sum())
        max_clean_speed = float(step_speed[: max(0, pre_tail_end - 1)].max()) if pre_tail_end > 1 else 0.0
        assert max_clean_speed <= 5.0, f"unexpected high speed in clean prefix: {max_clean_speed}"
        meta = dict(
            schema="extra_route_v1",
            dataset="oxford_spires",
            sequence=seq_name,
            K=K_OUT.tolist(),
            size=list(SIZE),
            has_lidar=False,
            has_imu=False,
            rectification="native fisheye 1440x1080 -> rectified 504x280 K identical to oq01_m1_data.tar",
            cam0=names,
            frames=frames,
            diagnostics=dict(
                frames=len(names),
                score_valid_frames=int(score_valid.sum()),
                pre_tail_frames=pre_tail_end,
                teleport_steps=[int(i) for i in teleport_steps],
                clean_length_m=clean_length_m,
                raw_length_m=raw_length_m,
                max_clean_speed_mps=max_clean_speed,
                max_valid_bracket_gap_s=float(bracket_gap[score_valid].max()),
                end2start_clean_m=float(np.linalg.norm(poses[pre_tail_end - 1, :3, 3] - poses[0, :3, 3])),
            ),
        )
        add_bytes(tf, "manifest.json", json.dumps(meta, allow_nan=False).encode())
        return meta["diagnostics"]

    return write_sealed_tar(OUT / out_name, build)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only packer requires CUDA_VISIBLE_DEVICES=''"
    cv2.setNumThreads(1)
    summary = dict(
        hilti_f6_run1=pack_hilti(),
        oxford_blenheim02=pack_oxford_extra("blenheim-palace-02", "oxford_blenheim02.tar"),
        oxford_bodleian02=pack_oxford_extra("bodleian-library-02", "oxford_bodleian02.tar"),
    )
    (OUT / "packets_manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
