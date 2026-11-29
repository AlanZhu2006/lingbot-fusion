"""Camera axes are right/down/forward. IMU-origin increments use previous-camera axes."""

import numpy as np
from scipy.spatial.transform import Rotation

G0 = 9.81
TARTANGROUND_GRAVITY = (0.0, 0.0, G0)
ARKITSCENES_GRAVITY = (0.0, 0.0, -G0)
VKITTI2_GRAVITY = (0.0, G0, 0.0)
OQ01_GRAVITY = (0.0, 0.0, -G0)
GRAVITY = dict(
    tartan=TARTANGROUND_GRAVITY, arkit=ARKITSCENES_GRAVITY, vkitti=VKITTI2_GRAVITY
)
# Ring-ID ordered medians from the first ten OQ01 scans, 0.7 < slant range < 30 m.
QT64 = np.array(
    [
        -52.513,
        -50.215,
        -48.056,
        -45.947,
        -43.917,
        -41.955,
        -40.052,
        -38.221,
        -36.424,
        -34.684,
        -32.967,
        -31.290,
        -29.639,
        -28.009,
        -26.401,
        -24.817,
        -23.333,
        -21.771,
        -20.218,
        -18.689,
        -17.177,
        -15.667,
        -14.170,
        -12.689,
        -11.198,
        -9.712,
        -8.243,
        -6.768,
        -5.303,
        -3.832,
        -2.368,
        -0.909,
        0.584,
        2.046,
        3.510,
        4.966,
        6.447,
        7.914,
        9.372,
        10.847,
        12.337,
        13.836,
        15.315,
        16.827,
        18.346,
        19.869,
        21.408,
        22.951,
        24.507,
        26.096,
        27.697,
        29.323,
        30.977,
        32.659,
        34.363,
        36.110,
        37.898,
        39.718,
        41.604,
        43.548,
        45.550,
        47.646,
        49.829,
        52.099,
    ]
)


def simulate_sparse_lidar(
    depth_m,
    K,
    rings,
    rng,
    *,
    range_max=30.0,
    scan_lag_px=1.5,
    noise_std=0.02,
    rig_angles=(0.0, 0.0),
):
    if rings not in (0, 4, 8, 16, 32, 64):
        raise ValueError("unsupported ring count")
    out = np.zeros(depth_m.shape, np.float32)
    if rings == 0:
        return out
    v, u = np.nonzero(np.isfinite(depth_m) & (depth_m > 0.5))
    z = depth_m[v, u]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ray = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(z)), axis=-1)
    rig = Rotation.from_euler("xz", rig_angles, degrees=True)
    xyz = rig.apply(ray * z[:, None])
    dist = np.linalg.norm(xyz, axis=1)
    az = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 2]))
    el = np.degrees(np.arcsin(-xyz[:, 1] / dist))
    ring = np.searchsorted((QT64[1:] + QT64[:-1]) / 2, el)
    # A sparse ring does not collect the surfaces midway to the next active ring.
    keep = (
        (ring % (64 // rings) == 0)
        & (abs(el - QT64[ring]) <= np.degrees(0.5 / fy))
        & (dist > 0.7)
        & (dist < range_max)
    )
    ids = np.flatnonzero(keep)
    bins = ring[ids] * 900 + np.rint(az[ids] / 0.4).astype(int) % 900
    order = np.argsort(dist[ids], kind="stable")
    _, first = np.unique(bins[order], return_index=True)
    ids = ids[order[first]]
    measured = dist[ids] + rng.normal(0.0, noise_std, len(ids))
    # Reproject along actual beam directions after first-return range noise.
    a = np.deg2rad(np.rint(az[ids] / 0.4) * 0.4)
    e = np.deg2rad(QT64[ring[ids]])
    directions = np.stack(
        (np.sin(a) * np.cos(e), -np.sin(e), np.cos(a) * np.cos(e)), -1
    )
    p = rig.inv().apply(directions * measured[:, None])
    u = np.rint(
        fx * p[:, 0] / p[:, 2] + cx + rng.uniform(-scan_lag_px, scan_lag_px)
    ).astype(int)
    v = np.rint(fy * p[:, 1] / p[:, 2] + cy).astype(int)
    h, w = out.shape
    good = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (p[:, 2] > 0.5)
    out.fill(np.inf)
    np.minimum.at(out, (v[good], u[good]), p[good, 2])
    out[~np.isfinite(out)] = 0
    return out


def preintegrate_imu_segment(t_imu, acc, gyr, t0, t1, R_CI):
    """Linearly interpolate boundary samples, integrate midpoint angular rate and force."""
    if not t_imu[0] <= t0 < t1 <= t_imu[-1]:
        raise ValueError("IMU does not bracket exposure interval")
    lo = np.searchsorted(t_imu, t0)
    # Interpolate the left boundary from available history. Hold the last observed
    # rate/force over the fractional right edge when the exposure falls between samples.
    sl = slice(max(0, lo - 1), np.searchsorted(t_imu, t1, side="right"))
    times = t_imu[sl]
    inner = times[(times > t0) & (times < t1)]
    t = np.r_[t0, inner, t1]
    h = np.diff(t)

    def sample(x):
        return np.stack([np.interp(t, times, c) for c in x[sl].T], -1)

    a, w = sample(acc), sample(gyr)
    half = Rotation.from_rotvec((w[:-1] + w[1:]) * h[:, None] / 4).as_matrix()
    inc = half @ half
    mid_a = (half @ ((a[:-1] + a[1:]) / 2)[..., None])[..., 0]
    R, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
    for step, dR, force in zip(h, inc, mid_a):
        da = R @ force
        dp += (dv + 0.5 * da * step) * step
        dv += da * step
        R = R @ dR
    dt = t1 - t0
    return tuple(
        np.asarray(x, np.float32)
        for x in (
            Rotation.from_matrix(R_CI @ R @ R_CI.T).as_rotvec(),
            R_CI @ dv / (dt * G0),
            R_CI @ dp * (2 / (dt * dt * G0)),
            [np.log1p(dt)],
        )
    )


def empty_motion(n):
    return {
        k: np.zeros(s, np.float32)
        for k, s in (
            ("imu_rotvec", (n, 3)),
            ("imu_acc_v", (n, 3)),
            ("imu_acc_p", (n, 3)),
            ("imu_dt", (n, 1)),
            ("imu_valid", (n,)),
        )
    }


def simulate_forster_imu_from_poses(
    poses_c2w,
    timestamps,
    gravity_world,
    rng,
    *,
    add_noise=True,
    lever_arm=None,
    scale_gamma=1.0,
    keyframes=None,
):
    """One-sided local polynomial fits use only native poses through each interval end.
    Physical lever_arm is IMU origin in camera axes. Clocks and rotations stay fixed.
    """
    t = np.asarray(timestamps, np.float64)
    poses = np.asarray(poses_c2w, np.float64)
    if not np.all(np.diff(t) > 0):
        raise ValueError("strictly increasing native timestamps required")
    ids = np.arange(len(t)) if keyframes is None else np.asarray(keyframes)
    if np.any(np.diff(ids) <= 0):
        raise ValueError("chronological keyframes required")
    if len(ids) < 2:
        return empty_motion(len(ids))
    rot = Rotation.from_matrix(poses[:, :3, :3])
    p = scale_gamma * poses[:, :3, 3]
    if lever_arm is not None:
        p = p + rot.apply(np.broadcast_to(lever_arm, p.shape))
    h = np.diff(t)
    omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / h[:, None]
    acceleration = np.zeros_like(p)
    raw_a = np.zeros_like(p)
    raw_a[2:] = (
        np.diff(np.diff(p, axis=0) / h[:, None], axis=0) * 2 / (h[1:] + h[:-1])[:, None]
    )
    for i in range(2, len(p)):
        s = slice(max(0, i - 6), i + 1)
        x = t[s] - t[i]
        # Endpoint (one-sided Savitzky-Golay) second derivative on an irregular clock.
        c = np.polynomial.polynomial.polyfit(x, p[s], min(len(x) - 1, 3))
        acceleration[i] = 2 * c[2]
    # A multi-pose first keyframe interval already observes startup curvature.
    if len(ids) > 1 and ids[1] >= 2:
        acceleration[:2] = acceleration[2]
    bad = (
        np.maximum(np.linalg.norm(raw_a, axis=1), np.linalg.norm(acceleration, axis=1))
        > 25.0
    )
    result = empty_motion(len(ids))
    # Maintain one physical clock and one bias trajectory across native frames, keyframes
    # and outages. Pad two ticks so float64 roundoff cannot shorten the last interval.
    ticks = np.arange(int(np.ceil((t[-1] - t[0]) * 400)) + 3)
    times = t[0] + ticks / 400
    assert times[0] <= t[0] and times[-1] >= t[-1]
    segment = np.searchsorted(t, times, side="left").clip(1, len(t) - 1) - 1
    elapsed = np.minimum(times - t[segment], h[segment])
    fraction = (elapsed / h[segment])[:, None]
    orientation = rot[segment] * Rotation.from_rotvec(omega[segment] * elapsed[:, None])
    mean_a = (1 - fraction) * acceleration[segment] + fraction * acceleration[
        segment + 1
    ]
    acc = orientation.inv().apply(mean_a - gravity_world)
    gyr = omega[segment].copy()
    if add_noise:
        draws = rng.normal(size=(len(ticks), 12))
        walk = draws[:, :6] * np.array([0.002] * 3 + [0.0001] * 3) / np.sqrt(400.0)
        walk[0] = 0.0
        error = walk.cumsum(axis=0) + draws[:, 6:] * np.array([0.04] * 3 + [0.002] * 3)
        acc += error[:, :3]
        gyr += error[:, 3:]
    for j, (first, last) in enumerate(zip(ids, ids[1:]), 1):
        if last >= 2 and not bad[first + 1 : last + 1].any():
            values = preintegrate_imu_segment(
                times, acc, gyr, t[first], t[last], np.eye(3)
            )
            for key, value in zip(result, values):
                result[key][j] = value
            result["imu_valid"][j] = 1
    return result


def draw_lever_arm(rng):
    """Uniform in a physical 8 cm ball, in camera axes (unscaled for twins)."""
    direction = rng.normal(size=3)
    return direction * (0.08 * rng.random() ** (1 / 3) / np.linalg.norm(direction))
