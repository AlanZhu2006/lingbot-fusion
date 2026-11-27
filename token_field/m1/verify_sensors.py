"""Analytic tests for timing, gravity, spatial masking, and physical scale response."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .packet import make_packet
from .sensors import (
    GRAVITY,
    QT64,
    preintegrate_imu_segment,
    simulate_forster_imu_from_poses,
    simulate_sparse_lidar,
)


def verify_timestamp_bracketing():
    rng = np.random.default_rng(37)
    offsets = [0.1, 0.3] + [
        base + 0.1 * k for base in (42898.3, 1710338100.1) for k in range(49)
    ]
    for i, start in enumerate(offsets):
        # Decimal camera timestamps and a last exposure exactly on or near an IMU tick.
        n = 34 if i == 1 else 8
        t = np.round(start + np.arange(n) / 10, 3)
        if i >= 2 and i % 3 == 0:
            t[1:-1] += rng.integers(-12, 13, n - 2) / 1000
        poses = np.tile(np.eye(4), (n, 1, 1))
        result = simulate_forster_imu_from_poses(
            poses, t, GRAVITY["arkit"], rng, add_noise=False, keyframes=[0, n - 1]
        )
        assert result["imu_valid"][-1] == 1
        np.testing.assert_allclose(result["imu_dt"][-1, 0], np.log1p(t[-1] - t[0]), rtol=1e-7)
    return len(offsets)


def verify_physics():
    t = np.arange(2401) / 400
    w = np.zeros((len(t), 3))
    a = np.broadcast_to([0, 0, 9.81], w.shape).copy()
    t0, t1 = 0.00033, 5.50033
    ci = Rotation.from_euler("x", 35, degrees=True).as_matrix()
    rv, v, p, h = preintegrate_imu_segment(t, a, w, t0, t1, ci)
    np.testing.assert_allclose(rv, 0.0, atol=1e-8)
    np.testing.assert_allclose([v, p], [ci[:, 2], ci[:, 2]], atol=1e-6)
    a[t > t1] = 1e8
    w[t > t1] = 1e6
    for measured, expected in zip(preintegrate_imu_segment(t, a, w, t0, t1, ci), (rv, v, p, h)):
        np.testing.assert_array_equal(measured, expected)
    t = np.arange(61) / 10
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, 0, 3] = t * t
    poses[:, :3, :3] = Rotation.from_rotvec(t[:, None] * np.array([0, 0, 0.2])).as_matrix()
    ids = np.arange(0, len(t), 8)

    def sim(poses, t, ids, gamma=1.0, noise=False):
        return simulate_forster_imu_from_poses(
            poses,
            t,
            GRAVITY["arkit"],
            np.random.default_rng(33),
            keyframes=ids,
            scale_gamma=gamma,
            add_noise=noise,
        )

    one, two = sim(poses, t, ids), sim(poses, t, ids, 2.0)
    for key in ("imu_dt", "imu_rotvec", "imu_valid"):
        np.testing.assert_array_equal(one[key], two[key])
    assert one["imu_valid"][1:].all()
    np.testing.assert_allclose(2 * one["imu_acc_v"][:, :2], two["imu_acc_v"][:, :2], atol=1e-6)
    np.testing.assert_allclose(one["imu_acc_v"][1:, 2], 1.0, atol=1e-5)
    pivot = ids[3]
    truncated = sim(poses[: pivot + 1], t[: pivot + 1], ids[:4], noise=True)
    full = sim(poses, t, ids, noise=True)
    for k, v in truncated.items():
        np.testing.assert_array_equal(v, full[k][:4])
    jumped = poses.copy()
    jumped[25:, 0, 3] += 20.0
    bad = sim(jumped, t, ids)
    assert bad["imu_valid"][4] == 0 and np.all(bad["imu_acc_v"][4] == 0)
    z = np.full((280, 504), 6.0, "f4")
    K = np.array([[252.0, 0, 251.5], [0, 252.0, 139.5], [0, 0, 1.0]])
    counts = []
    for count in (0, 4, 8, 16, 32, 64):
        image = simulate_sparse_lidar(
            z, K, count, np.random.default_rng(31), noise_std=0, scan_lag_px=0
        )
        counts.append(int(np.count_nonzero(image)))
        assert np.isfinite(image).all()
    assert counts[0] == 0 and np.all(np.diff(counts) > 0)
    blank = torch.zeros(1, 2, 14, 14)
    blank[..., 0, 0] = float("nan")
    blank[..., 0, 1] = float("inf")
    blank[..., 0, 2] = -1
    packet = make_packet(
        torch.eye(3).expand(1, 2, 3, 3), torch.zeros(1, 2), blank, torch.ones(1, 2)
    )
    assert (
        packet.lidar_valid.min() == 1
        and packet.sparse_depth.count_nonzero() == packet.u_ref.count_nonzero() == 0
    )
    return dict(
        timestamp_bracketing_cases=verify_timestamp_bracketing(),
        stationary_5_5s_norm=float(np.linalg.norm(p)),
        imu_prefix_exact=True,
        scale2_rot_dt_exact=True,
        teleport_valid=int(bad["imu_valid"][4]),
        ring_endpoints_deg=QT64[[0, -1]].tolist(),
        plane_hit_counts=counts,
    )
