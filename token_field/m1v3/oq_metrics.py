"""First intersections with a triangulated point map and paired OQ01 metrics."""

import numpy as np
from scipy.spatial.transform import Rotation


def calibrated(xyz, K):
    v, u = np.indices(xyz.shape[:2], dtype="f4")
    return xyz[..., 2:] * np.stack(
        ((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1
    )


def triangle(o, d, a, b, c):
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    det = dot(e1, p)
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-14)
    tvec = o - a
    u = dot(tvec, p) * inv
    q = np.cross(tvec, e1)
    v = dot(d, q) * inv
    t = dot(e2, q) * inv
    return np.where(
        (inv != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0.7) & (t <= 30), t, np.inf
    )


def cast(vertices, origins, directions):
    """Two-sided triangles sharing the TL–BR diagonal. Four-child spatial bounds prune exact tests."""
    xyz = vertices.astype("f8")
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
    o, d = origins.astype("f8"), directions.astype("f8")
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
    for t in (triangle(o[ray], d[ray], a, b, e), triangle(o[ray], d[ray], a, c, e)):
        np.minimum.at(first, ray, t)
    first[~np.isfinite(first)] = np.nan
    return first


def oracle(o, d, ref, K, size):
    """Intersection of firing ray and positive-z camera pyramid, restricted to scored ranges."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = size
    planes = np.array(
        [[0, 0, 1], [fx, 0, cx], [-fx, 0, w - 1 - cx], [0, fy, cy], [0, -fy, h - 1 - cy]]
    )
    a, b = o @ planes.T, d @ planes.T
    root = -a / np.where(b == 0, 1, b)
    lower = np.maximum(0.7, np.where(b > 0, root, -np.inf).max(1))
    upper = np.minimum(30.0, np.where(b < 0, root, np.inf).min(1))
    valid = (lower <= upper) & ~((b == 0) & (a < 0)).any(1)
    return np.where(valid, np.minimum(1, np.maximum(0, np.maximum(lower - ref, ref - upper))), 1)


def stats(pred, ref, oz, dz):
    ok = np.isfinite(pred)
    err = abs(pred[ok] - ref[ok])
    zhat, z = oz + pred * dz, oz + ref * dz
    good = ok & (zhat > 0) & (z > 0)
    return dict(
        n=len(ref),
        hits=int(ok.sum()),
        coverage_pct=100 * ok.mean(),
        capped_cm=100 * np.where(ok, np.minimum(abs(pred - ref), 1), 1).mean(),
        median_cm=float(100 * np.median(err)) if len(err) else None,
        p90_cm=float(100 * np.quantile(err, 0.9)) if len(err) else None,
        success_pct=[100 * (err < t).sum() / len(ref) for t in (0.05, 0.1, 0.15)],
        log_z_bias=float(np.log(zhat[good] / z[good]).mean()) if good.any() else None,
        bias_count=int(good.sum()),
    )


def trajectory(est, truth):
    x, y = est[:, :3, 3], truth[:, :3, 3]
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.array([1, 1, np.linalg.det(u @ vt)])
    rot = (u * sign) @ vt
    sim = (s @ sign) / (a * a).sum()
    rms = lambda v: float(np.sqrt(np.mean(v * v)))
    norm = lambda v: np.linalg.norm(v, axis=-1)
    distance = np.r_[0, norm(np.diff(y, axis=0)).cumsum()]
    first = truth[0] @ np.linalg.inv(est[0]) @ est
    drift = norm(first[:, :3, 3] - y)
    out = dict(
        length_m=distance[-1],
        sim3_ate_m=rms(norm(sim * a @ rot - b)),
        sim3_scale=sim,
        rigid_ate_m=rms(norm(a @ rot - b)),
        end_m=drift[-1],
        max_m=drift.max(),
    )
    for length in (10, 50):
        j = np.searchsorted(distance, distance + length)
        i = np.flatnonzero(j < len(j))
        target = np.linalg.inv(truth[i]) @ truth[j[i]]
        pred = np.linalg.inv(est[i]) @ est[j[i]]
        e = np.linalg.inv(target) @ pred
        out[f"rpe{length}"] = dict(
            n=len(i),
            m=rms(norm(e[:, :3, 3])),
            deg=rms(np.rad2deg(Rotation.from_matrix(e[:, :3, :3]).magnitude())),
        )
    return out


def pose_pairs(poses, truth, scale):
    p = poses.copy()
    p[:, :3, 3] *= scale
    values = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        e = np.linalg.inv(np.linalg.inv(truth[i]) @ truth[j]) @ np.linalg.inv(p[i]) @ p[j]
        values.append(
            [
                float(np.linalg.norm(e[:3, 3])),
                float(np.rad2deg(Rotation.from_matrix(e[:3, :3]).magnitude())),
            ]
        )
    return values
