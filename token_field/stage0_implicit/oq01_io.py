"""Fast binary reader for staged OQ01 10 Hz LiDAR spins, 400 Hz IMU, extrinsics, and GT (scoring only)."""

from pathlib import Path
import struct

import numpy as np
import yaml

from token_field.stage0_lingbot_v2.math_utils import quat_xyzw_to_mat, so3_exp, so3_log

RAW_ROOT = Path("/home/asus/Research/revisit-geometry/runs/long-oxford")


def load_oq01_calib(root=RAW_ROOT):
    cal = yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"]
    T_ci = np.eye(4, dtype=np.float64)
    T_ci[:3, :3] = quat_xyzw_to_mat(cal["C_q_CI"])
    T_ci[:3, 3] = cal["C_r_CI"]
    T_cl = np.asarray(cal["T_cam_lidar"], dtype=np.float64)
    T_il = np.linalg.inv(T_ci) @ T_cl  # LiDAR point -> IMU frame
    # Base-to-LiDAR frame (Oxford Spires GT is base; 180 deg yaw + 0.124 m z to LiDAR)
    T_bl = np.eye(4, dtype=np.float64)
    T_bl[0, 0] = -1.0
    T_bl[1, 1] = -1.0
    T_bl[2, 3] = 0.124
    return dict(T_il=T_il, T_li=np.linalg.inv(T_il), T_bl=T_bl, T_ci=T_ci, T_cl=T_cl)


def load_oq01_imu(root=RAW_ROOT):
    data = np.loadtxt(root / "input/imu.txt", dtype=np.float64)
    # columns: t, gx, gy, gz, ax, ay, az (verify exact column order from imu.csv header!)
    hdr = (root / "raw/imu.csv").open().readline().strip().split(",")
    # Check order of acc vs gyro in imu.csv
    cols = [c.strip().lower() for c in hdr[2:]]
    if cols[0].startswith("a") or "acc" in cols[0]:
        acc = data[:, 1:4]
        gyr = data[:, 4:7]
    else:
        gyr = data[:, 1:4]
        acc = data[:, 4:7]
    return dict(t=data[:, 0], acc=acc, gyr=gyr, header=hdr)


def load_oq01_gt_lidar(root=RAW_ROOT, T_bl=None):
    """Load GT base trajectory and convert to T_world_lidar (strictly for scoring!)."""
    if T_bl is None:
        T_bl = load_oq01_calib(root)["T_bl"]
    gt = np.loadtxt(root / "raw/gt-tum.txt", dtype=np.float64)
    t = gt[:, 0]
    T_wb = np.tile(np.eye(4, dtype=np.float64), (len(gt), 1, 1))
    T_wb[:, :3, :3] = quat_xyzw_to_mat(gt[:, 4:8])
    T_wb[:, :3, 3] = gt[:, 1:4]
    T_wl = T_wb @ T_bl[None]
    return t, T_wl


def interp_se3(t_ref, T_ref, t_query):
    """Exact SLERP + linear translation interpolation on SE(3) at query timestamps."""
    tq = np.asarray(t_query, dtype=np.float64)
    idx = np.clip(np.searchsorted(t_ref, tq) - 1, 0, len(t_ref) - 2)
    t0, t1 = t_ref[idx], t_ref[idx + 1]
    u = np.clip((tq - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)
    R0, R1 = T_ref[idx, :3, :3], T_ref[idx + 1, :3, :3]
    p0, p1 = T_ref[idx, :3, 3], T_ref[idx + 1, :3, 3]
    rel_w = so3_log(R0.transpose(0, 2, 1) @ R1)
    R = R0 @ so3_exp(rel_w * u[:, None])
    p = p0 + (p1 - p0) * u[:, None]
    out = np.tile(np.eye(4, dtype=np.float64), (len(tq), 1, 1))
    out[:, :3, :3] = R
    out[:, :3, 3] = p
    return out


class OQ01SpinReader:
    """Random-access reader over staged runs/long-oxford/input/spins.bin."""

    def __init__(self, root=RAW_ROOT):
        self.bin_path = Path(root) / "input/spins.bin"
        self.index = np.loadtxt(Path(root) / "input/scan_index.txt", dtype=np.float64)
        counts = self.index[:, 2].astype(np.int64)
        self.offsets = np.zeros(len(counts), dtype=np.int64)
        off = 0
        for i, c in enumerate(counts):
            self.offsets[i] = off
            off += 12 + int(c) * 24  # <dI (12 B) + c * 6 * float32 (24 B)
        self.fh = self.bin_path.open("rb")

    def __len__(self):
        return len(self.offsets)

    def read_spin(self, idx, *, rings=64, r_min=0.7, r_max=30.0):
        self.fh.seek(int(self.offsets[idx]))
        start, count = struct.unpack("<dI", self.fh.read(12))
        arr = np.frombuffer(self.fh.read(count * 24), dtype="<f4").reshape(count, 6)
        pts = arr[:, :3].astype(np.float64)
        dt = arr[:, 4].astype(np.float64)
        ring = np.rint(arr[:, 5]).astype(np.int32)
        rng = np.linalg.norm(pts, axis=1)
        keep = (rng >= r_min) & (rng <= r_max)
        if rings < 64:
            stride = 64 // int(rings)
            keep &= (ring % stride) == 0
        return dict(
            start=float(start),
            end=float(start + dt[-1]) if len(dt) else float(start),
            pts=pts[keep],
            t=start + dt[keep],
            ring=ring[keep],
            range=rng[keep],
        )

    def close(self):
        self.fh.close()
