"""CPU OQ01 tracking and separate trajectory evaluation. Run with python -B -m."""
import argparse
import resource
import time

import numpy as np

from .forster_tracker import BiasAwareForsterTracker
from .oq01_io import (RAW_ROOT, OQ01SpinReader, interp_se3, load_oq01_calib,
                      load_oq01_imu, quat_xyzw_to_mat)
from .scalar_field import SharedScalarField

OUT = RAW_ROOT.parent / "stage0-implicit-cpu"
RINGS = (64, 32, 16, 8, 4)


def base_matrices(raw):
    poses = np.tile(np.eye(4), (len(raw), 1, 1))
    poses[:, :3, 3] = raw[:, 1:4]
    poses[:, :3, :3] = quat_xyzw_to_mat(raw[:, 4:8])
    return poses


def frame0(t0, calib):
    # Only the pair defining the single permitted interpolated anchor is read.
    prev = None
    with (RAW_ROOT / "raw/gt-tum.txt").open() as f:
        for line in f:
            row = np.fromstring(line, sep=" ")
            if row[0] >= t0:
                pair = np.stack([prev, row])
                return interp_se3(pair[:, 0], base_matrices(pair), [t0])[0] @ calib["T_bl"]
            prev = row
    raise ValueError("missing frame-0 anchor")


def track(reader, ring, start, count, anchor, calib, imu, tracker_class=BiasAwareForsterTracker):
    field = SharedScalarField()
    tracker = tracker_class(field, calib["T_il"], imu)
    tracker.init_from_pose(anchor, reader.index[start, 0])
    poses, times, biases, velocities = [], [], [], []
    then = time.perf_counter()
    for i in range(start, start + count):
        sp = reader.read_spin(i, rings=ring)
        poses.append(tracker.step_spin(sp))
        times.append(sp["end"])
        biases.append(np.r_[tracker.ba, tracker.bg])
        velocities.append(tracker.v.copy())
        if (i-start+1) % 500 == 0:
            print(ring, i-start+1, round(time.perf_counter()-then, 1), flush=True)
    elapsed = time.perf_counter() - then
    return dict(t=np.array(times), T_world_lidar=np.stack(poses), T0_world_lidar=anchor,
                t0=reader.index[start, 0], ring=ring, start=start, bias_acc_gyro=np.stack(biases),
                v_world=np.stack(velocities), num_vertices=field.num_vertices,
                elapsed_s=elapsed, ms_per_spin=elapsed*1000/count,
                peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ring", type=int, choices=RINGS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--identity", action="store_true")
    args = p.parse_args()
    r = OQ01SpinReader()
    try:
        count = args.count or len(r)
        c, imu = load_oq01_calib(), load_oq01_imu()
        t0 = r.index[args.start, 0]
        if args.identity:
            # Origin and heading are free. Align the available pre-start
            # specific force to +Z using the minimum-angle rotation.
            from scipy.spatial.transform import Rotation
            acc = imu["acc"][(imu["t"] <= t0) & (imu["t"] >= r.index[0, 0] - .1)]
            force = c["T_li"][:3, :3] @ acc.mean(0)
            anchor = np.eye(4)
            anchor[:3, :3] = Rotation.align_vectors([[0., 0., 1.]], [force/np.linalg.norm(force)])[0].as_matrix()
        else:
            anchor = frame0(t0, c)
        data = track(r, args.ring, args.start, count, anchor, c, imu)
        if args.start == 0 and count == len(r) and not args.identity:
            path = OUT / "trajs_full" / f"{args.ring}r.npz"
        else:
            path = OUT / "diagnostics" / f"s{args.start}_{count}_{args.ring}r_broad{'_identity' if args.identity else ''}.npz"
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez_compressed(partial, **data)
        partial.replace(path)
    finally:
        r.close()


if __name__ == "__main__":
    main()
