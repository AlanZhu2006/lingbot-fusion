"""Register current image and scan to previously committed token-decoded surfaces."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from prepare import front_samples, unproject, world


def move(x):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def split(uv):
    a = np.rint(uv).astype(np.int64)
    return (a[:, 0] * 73856093 ^ a[:, 1] * 19349663) % 5 == 0


@dataclass
class Surface:
    frame: int
    xyz: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    visual: np.ndarray

    @classmethod
    def decode(cls, frame, z, scan, K):
        h, w = z.shape
        y, x = np.indices(z.shape)
        xyz = unproject(np.stack((x, y), -1).reshape(-1, 2), z.ravel(), K).reshape(
            h, w, 3
        )
        # Centered surface tangents skip depth jumps and grazing surfaces.
        dx = np.roll(xyz, -2, axis=1) - np.roll(xyz, 2, axis=1)
        dy = np.roll(xyz, -2, axis=0) - np.roll(xyz, 2, axis=0)
        n = np.cross(dx, dy)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
        valid = (z > 0.8) & (z < 28) & np.isfinite(z)
        visual = valid.copy()
        valid &= (abs(dx[:, :, 2]) < 0.03 * z + 0.12) & (
            abs(dy[:, :, 2]) < 0.03 * z + 0.12
        )
        valid &= abs((n * xyz).sum(2)) > 0.2 * np.linalg.norm(xyz, axis=2)
        valid[:2] = valid[-2:] = False
        valid[:, :2] = valid[:, -2:] = False
        uv, measured = front_samples(scan, K, z.shape)
        good = (measured > 0.8) & (measured < 28)
        if not np.any(good):
            valid[:] = False
        else:
            yv, xv = np.where(visual)
            dist, ix = cKDTree(uv[good]).query(np.c_[xv, yv])
            dz = abs(measured[good][ix] - z[yv, xv])
            # A visual bearing needs depth but no local plane normal. Preserve texture in LiDAR gaps.
            visual[yv, xv] &= (dist > 3) | (dz < 0.35 + 0.10 * z[yv, xv])
            # LiDAR supplies a support mask. All retained positions and normals still come from tokens.
            valid[yv, xv] &= (dist < 10) & (
                abs(measured[good][ix] - z[yv, xv]) < 0.15 + 0.05 * z[yv, xv]
            )
        return cls(frame, xyz.astype("f4"), n.astype("f4"), valid, visual)


@dataclass
class Pairs:
    visual: list
    planes: list

    def count(self):
        return [sum(len(a[0]) for a in side) for side in (self.visual, self.planes)]

    def residuals(self, x, K):
        D = move(x)
        image, lidar = [], []
        for xyz, uv in self.visual:
            p = world(xyz, np.linalg.inv(D)) @ K.T
            image.append(((p[:, :2] / np.maximum(p[:, 2:], 0.1) - uv) / 1.5).ravel())
        for scan, surface, normals in self.planes:
            lidar.append(((world(scan, D) - surface) * normals).sum(1) / 0.12)
        return [np.concatenate(v) if v else np.empty(0) for v in (image, lidar)]


def correspondences(route, i, K, refs, poses, prior, scan, modalities):
    fit, hold = Pairs([], []), Pairs([], [])
    for ref in refs:
        assert ref.frame < i
        T = np.linalg.inv(prior) @ poses[ref.frame]
        if "rgb" in modalities:
            uv, old = route.match(0, i, 0, ref.frame)
            x, y = np.rint(old).astype(int).T
            keep = ref.visual[y, x]
            p = world(ref.xyz[y[keep], x[keep]], T)
            u = uv[keep]
            q = p @ K.T
            ok = (p[:, 2] > 0.5) & (
                np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 0.1) - u, axis=1) < 12
            )
            p, u = p[ok], u[ok]
            held = split(u)
            for pairs, m in ((fit, ~held), (hold, held)):
                if m.any():
                    pairs.visual.append((p[m], u[m]))
        if "lidar" in modalities:
            s = world(scan, np.linalg.inv(T))
            p = s @ K.T
            xy = np.rint(p[:, :2] / np.maximum(p[:, 2:], 0.1)).astype(int)
            x, y = xy.T
            h, w = ref.valid.shape
            ok = (s[:, 2] > 0.8) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
            ix = np.flatnonzero(ok)
            ix = ix[ref.valid[y[ix], x[ix]]]
            pixels = (y[ix], x[ix])
            xyz = ref.xyz[pixels]
            ok = abs(xyz[:, 2] - s[ix, 2]) < 0.15 + 0.04 * s[ix, 2]
            ix = ix[ok]
            surface = world(xyz[ok], T)
            normals = ref.normal[y[ix], x[ix]] @ T[:3, :3].T
            src = scan[ix]
            # Hold out by current camera ray, independent of which past keyframe was queried.
            qp = src @ K.T
            held = split(qp[:, :2] / qp[:, 2:])
            for pairs, m in ((fit, ~held), (hold, held)):
                if m.any():
                    pairs.planes.append((src[m], surface[m], normals[m]))
    return fit, hold


def stats(rr):
    return [
        float(np.mean(2 * (np.sqrt(1 + r * r) - 1))) if len(r) else None for r in rr
    ]


def register(route, i, K, refs, poses, prior, scan, modalities):
    # Current front-visible scan only. Deterministic raster sampling gives all arms the same rays.
    uv, z = front_samples(scan, K, (252, 336))
    good = (z > 0.8) & (z < 28)
    uv, z = uv[good], z[good]
    stride = max(1, int(np.ceil(len(z) / 1400)))
    points = unproject(uv[::stride], z[::stride], K)
    train, valid = correspondences(route, i, K, refs, poses, prior, points, modalities)
    n, nh = train.count(), valid.count()
    record = dict(
        frame=i, references=[s.frame for s in refs], train=n, hold=nh, accepted=False
    )
    required = (("rgb", 14, 4), ("lidar", 40, 12))
    if any(
        name in modalities and (n[j] < a or nh[j] < b)
        for j, (name, a, b) in enumerate(required)
    ):
        record["reason"] = "coverage"
        return prior, record

    # Equal total information by modality; robustify individual normalized residuals first.
    def system(x):
        vectors = []
        for r in train.residuals(x, K):
            if len(r):
                vectors.append(
                    r * np.sqrt(2 / (np.sqrt(1 + r * r) + 1)) / np.sqrt(len(r))
                )
        return np.concatenate(vectors)

    zero = np.zeros(6)
    sol = least_squares(system, zero, max_nfev=18, ftol=1e-6, xtol=1e-7)
    x = sol.x
    before = stats(valid.residuals(zero, K))
    after = stats(valid.residuals(x, K))
    # Check observability in a common scaled coordinate system (1 rad ≈ 5 m of point motion).
    singular = np.linalg.svd(sol.jac @ np.diag([0.2] * 3 + [1.0] * 3), compute_uv=False)
    cond = float(singular[-1] / max(singular[0], 1e-12))
    scores = [(b, a) for b, a in zip(before, after) if b is not None]
    gain = sum(b - a for b, a in scores)
    take = bool(
        sol.success
        and cond > 0.012
        and np.linalg.norm(x[:3]) < np.deg2rad(4)
        and np.linalg.norm(x[3:]) < 0.35
        and gain > 0
        and all(a <= b * 1.04 + 0.005 for b, a in scores)
    )
    record.update(
        accepted=take,
        reason="accepted" if take else "validation",
        before=before,
        after=after,
        observability=cond,
        correction_m=float(np.linalg.norm(x[3:])),
        correction_deg=float(np.rad2deg(np.linalg.norm(x[:3]))),
    )
    return (prior @ move(x) if take else prior), record
