"""Pure-NumPy geometry, SO(3) Lie ops, calibrated resize, and OQ01/TUM metrics (zero SciPy dependency)."""

import cv2
import numpy as np


def so3_exp(w):
    """Rodrigues exponential map from rotvec (..., 3) -> rotation matrix (..., 3, 3)."""
    w = np.asarray(w, dtype=np.float64)
    shape = w.shape[:-1]
    w_flat = w.reshape(-1, 3)
    theta = np.linalg.norm(w_flat, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_t = np.where(small, 1.0, theta)
    k = w_flat / safe_t
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=-2)
    t = theta[:, 0]
    s = np.where(small[:, 0], 1.0 - t * t / 6.0, np.sin(t) / safe_t[:, 0])
    c = np.where(small[:, 0], 0.5 - t * t / 24.0, (1.0 - np.cos(t)) / (safe_t[:, 0] ** 2))
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (len(w_flat), 3, 3))
    # For small angles use raw skew(w) to preserve exact first/second order
    wx, wy, wz = w_flat[:, 0], w_flat[:, 1], w_flat[:, 2]
    W = np.stack([
        np.stack([z, -wz, wy], axis=-1),
        np.stack([wz, z, -wx], axis=-1),
        np.stack([-wy, wx, z], axis=-1),
    ], axis=-2)
    R = eye + s[:, None, None] * W + c[:, None, None] * (W @ W)
    return R.reshape(*shape, 3, 3)


def so3_log(R):
    """Exact atan2 logarithm map from rotation matrix (..., 3, 3) -> rotvec (..., 3)."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    skew = np.stack([
        Rf[:, 2, 1] - Rf[:, 1, 2],
        Rf[:, 0, 2] - Rf[:, 2, 0],
        Rf[:, 1, 0] - Rf[:, 0, 1],
    ], axis=-1)
    sin_norm = np.linalg.norm(skew, axis=-1)  # = 2 sin(theta)
    tr = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    theta = np.arctan2(sin_norm, tr - 1.0)
    small = theta < 1e-7
    scale = np.where(small, 0.5 + theta * theta / 12.0, theta / np.where(small, 1.0, sin_norm))
    w = skew * scale[:, None]
    # Handle near-pi safely
    near_pi = (np.pi - theta) < 1e-4
    if np.any(near_pi):
        for idx in np.flatnonzero(near_pi):
            diag = np.clip((np.diag(Rf[idx]) + 1.0) * 0.5, 0.0, 1.0)
            axis = np.sqrt(diag)
            k = int(np.argmax(axis))
            for j in range(3):
                if j != k and Rf[idx, j, k] + Rf[idx, k, j] < 0:
                    axis[j] = -axis[j]
            axis /= max(np.linalg.norm(axis), 1e-12)
            w[idx] = axis * theta[idx]
    return w.reshape(*shape, 3)


def so3_angle_deg(R):
    """Geodesic rotation angle in degrees via stable atan2 (zero small-angle dead zone)."""
    R = np.asarray(R, dtype=np.float64)
    skew = np.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], axis=-1)
    sin_norm = np.linalg.norm(skew, axis=-1)
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    return np.rad2deg(np.arctan2(sin_norm, tr - 1.0))


def quat_xyzw_to_mat(q):
    """Convert xyzw quaternion(s) (..., 4) to rotation matrices (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack([
        np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
        np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], axis=-1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], axis=-1),
    ], axis=-2)


def cover_resize_with_K(rgb, K, size_wh, depth=None):
    """Centered cover-resize with exact affine-transformed intrinsics K' = A @ K."""
    w, h = int(size_wh[0]), int(size_wh[1])
    ih, iw = rgb.shape[:2]
    ratio = max(w / iw, h / ih)
    rw, rh = max(w, round(iw * ratio)), max(h, round(ih * ratio))
    dx, dy = (rw - w) // 2, (rh - h) // 2
    A = np.array([
        [rw / iw, 0.0, (rw / iw - 1.0) / 2.0 - dx],
        [0.0, rh / ih, (rh / ih - 1.0) / 2.0 - dy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    roi = np.s_[dy : dy + h, dx : dx + w]
    interp = cv2.INTER_AREA if (rw < iw or rh < ih) else cv2.INTER_LINEAR
    rgb_out = cv2.resize(rgb, (rw, rh), interpolation=interp)[roi]
    K_out = (A @ np.asarray(K, dtype=np.float64)).astype(np.float32)
    if depth is None:
        return rgb_out, K_out, A
    depth_out = cv2.resize(depth, (rw, rh), interpolation=cv2.INTER_NEAREST)[roi]
    return rgb_out, depth_out, K_out, A


def unproject_depth(depth, K):
    """Unproject axial depth (H, W) with exact 3x3 OpenCV K into local camera XYZ (H, W, 3)."""
    h, w = depth.shape
    v, u = np.indices((h, w), dtype=np.float32)
    z = depth.astype(np.float32)
    x = (u - float(K[0, 2])) / float(K[0, 0]) * z
    y = (v - float(K[1, 2])) / float(K[1, 1]) * z
    return np.stack((x, y, z), axis=-1)


def trajectory_metrics(est, truth, valid_mask=None):
    """Exact Rigid SE(3) and Sim(3) ATE, endpoint drift, and 10m/50m RPE matching oq_metrics.py."""
    est = np.asarray(est, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        est = est[mask]
        truth = truth[mask]
    x, y = est[:, :3, 3], truth[:, :3, 3]
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.array([1.0, 1.0, np.linalg.det(u @ vt)])
    rot = (u * sign) @ vt
    denom = max(float((a * a).sum()), 1e-16)
    sim = float((s @ sign) / denom)
    rms = lambda v: float(np.sqrt(np.mean(v * v))) if len(v) else float("nan")
    norm = lambda v: np.linalg.norm(v, axis=-1)
    distance = np.r_[0.0, norm(np.diff(y, axis=0)).cumsum()]
    first = truth[0] @ np.linalg.inv(est[0]) @ est
    drift = norm(first[:, :3, 3] - y)
    out = dict(
        n_frames=int(len(truth)),
        length_m=float(distance[-1]),
        sim3_ate_m=rms(norm(sim * a @ rot - b)),
        sim3_scale=sim,
        rigid_ate_m=rms(norm(a @ rot - b)),
        end_m=float(drift[-1]),
        max_m=float(drift.max()),
        pred_end2start_m=float(norm(x[-1] - x[0])),
        gt_end2start_m=float(norm(y[-1] - y[0])),
    )
    for length in (10, 50):
        j = np.searchsorted(distance, distance + length)
        i = np.flatnonzero(j < len(j))
        if len(i) > 0:
            target = np.linalg.inv(truth[i]) @ truth[j[i]]
            pred = np.linalg.inv(est[i]) @ est[j[i]]
            e = np.linalg.inv(target) @ pred
            out[f"rpe{length}"] = dict(
                n=int(len(i)),
                m=rms(norm(e[:, :3, 3])),
                deg=rms(so3_angle_deg(e[:, :3, :3])),
            )
    return out


def pose_pairs_metrics(poses, truth, scale=1.0):
    p = np.asarray(poses, dtype=np.float64).copy()
    truth = np.asarray(truth, dtype=np.float64)
    p[:, :3, 3] *= float(scale)
    values = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        e = np.linalg.inv(np.linalg.inv(truth[i]) @ truth[j]) @ np.linalg.inv(p[i]) @ p[j]
        values.append([float(np.linalg.norm(e[:3, 3])), float(so3_angle_deg(e[:3, :3]))])
    return values


def _triangle(o, d, a, b, c):
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    det = dot(e1, p)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-14)
    tvec = o - a
    u = dot(tvec, p) * inv
    q = np.cross(tvec, e1)
    v = dot(d, q) * inv
    t = dot(e2, q) * inv
    return np.where(
        (inv != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0.7) & (t <= 30.0),
        t,
        np.inf,
    )


def cast_mesh(vertices, origins, directions):
    """Exact two-sided mesh ray-casting matching token_field/m1v3/oq_metrics.py."""
    xyz = np.asarray(vertices, dtype=np.float64)
    assert np.isfinite(xyz).all()
    corners = [xyz[:-1, :-1], xyz[1:, :-1], xyz[:-1, 1:], xyz[1:, 1:]]
    lo, hi = np.minimum.reduce(corners), np.maximum.reduce(corners)
    levels = [(lo, hi)]
    while max(lo.shape[:2]) > 1:
        h, w = lo.shape[:2]
        pad = ((0, h % 2), (0, w % 2), (0, 0))
        shape = ((h + 1) // 2, 2, (w + 1) // 2, 2, 3)
        lo = np.pad(lo, pad, mode="edge").reshape(shape).min((1, 3))
        hi = np.pad(hi, pad, mode="edge").reshape(shape).max((1, 3))
        levels.append((lo, hi))
    ray = np.arange(len(origins))
    y = np.zeros_like(ray)
    x = np.zeros_like(ray)
    o, d = np.asarray(origins, dtype=np.float64), np.asarray(directions, dtype=np.float64)
    for low, high in reversed(levels[:-1]):
        y = (2 * y[:, None] + [0, 0, 1, 1]).ravel()
        x = (2 * x[:, None] + [0, 1, 0, 1]).ravel()
        ray = np.repeat(ray, 4)
        ok = (y < low.shape[0]) & (x < low.shape[1])
        ray, y, x = ray[ok], y[ok], x[ok]
        a, b = low[y, x] - o[ray], high[y, x] - o[ray]
        dv = d[ray]
        parallel = dv == 0
        denom = np.where(parallel, 1.0, dv)
        left, right = a / denom, b / denom
        enter = np.maximum(0.7, np.where(parallel, -np.inf, np.minimum(left, right)).max(1))
        leave = np.minimum(30.0, np.where(parallel, np.inf, np.maximum(left, right)).min(1))
        ok = (leave + 1e-10 >= enter) & (~parallel | ((a <= 0) & (b >= 0))).all(1)
        ray, y, x = ray[ok], y[ok], x[ok]
    first = np.full(len(origins), np.inf)
    a, b, c, e = xyz[y, x], xyz[y + 1, x], xyz[y, x + 1], xyz[y + 1, x + 1]
    for t in (_triangle(o[ray], d[ray], a, b, e), _triangle(o[ray], d[ray], a, c, e)):
        np.minimum.at(first, ray, t)
    first[~np.isfinite(first)] = np.nan
    return first


def ray_stats(pred, ref, oz, dz):
    ok = np.isfinite(pred)
    err = np.abs(pred[ok] - ref[ok])
    zhat, z = oz + pred * dz, oz + ref * dz
    good = ok & (zhat > 0) & (z > 0)
    return dict(
        n=int(len(ref)),
        hits=int(ok.sum()),
        coverage_pct=float(100.0 * ok.mean()),
        capped_cm=float(100.0 * np.where(ok, np.minimum(np.abs(pred - ref), 1.0), 1.0).mean()),
        median_cm=float(100.0 * np.median(err)) if len(err) else None,
        p90_cm=float(100.0 * np.quantile(err, 0.9)) if len(err) else None,
        success_pct=[float(100.0 * (err < t).sum() / len(ref)) for t in (0.05, 0.1, 0.15)],
        log_z_bias=float(np.log(zhat[good] / z[good]).mean()) if good.any() else None,
        bias_count=int(good.sum()),
    )


def depth_silog_moments(z_pred, z_gt):
    valid = (z_gt > 1e-3) & np.isfinite(z_gt) & (z_pred > 1e-6) & np.isfinite(z_pred)
    err = np.log(z_pred[valid].astype(np.float64)) - np.log(z_gt[valid].astype(np.float64))
    return np.array([float(len(err)), float(err.sum()), float(err @ err)], dtype=np.float64)


def silog_from_moments(moments):
    n, s, ss = moments
    if n <= 0:
        return None
    return float(np.sqrt(max(0.0, ss / n - (s / n) ** 2)))
