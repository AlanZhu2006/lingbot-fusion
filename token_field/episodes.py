"""Analytic Manhattan corridors. Geometry and material RNGs depend only on scene ID.

The renderer is CPU/float64. Only measured sensor packets or separately named
scoring targets cross into the FP32 learner. Camera x points along the corridor,
y down and z towards its decorated wall. Ranges are Euclidean metres.
"""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TRAIN = tuple(range(24))
VAL = tuple(range(100, 106))
TEST = tuple(range(200, 212))
K = np.array([[100., 0, 64], [0, 100., 48], [0, 0, 1.]])
CAM = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
# Fixed surrogate encoder shared by every building and visit.
_encoder = np.random.default_rng(407)
_PATCH = _encoder.normal(size=(15, 32)) / np.sqrt(15)
_LIFT = np.linalg.qr(_encoder.normal(size=(2048, 32)))[0].T * 8


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def pose(x, y, z, yaw=0.):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('z', yaw).as_matrix() @ CAM
    T[:3, 3] = (x, y, z)
    return T


def pixels(p, T):
    q = (p - T[:3, 3]) @ T[:3, :3]
    return q[:, :2] / q[:, 2:] * 100 + K[:2, 2]


def directions(uv, T):
    cam = np.column_stack(((uv - K[:2, 2]) / 100, np.ones(len(uv))))
    return normalize(cam @ T[:3, :3].T)


class Corridor:
    """Finite rectangles, including a four-sided recess and protruding fixtures."""
    def __init__(self, scene_id):
        rng = np.random.default_rng(scene_id)
        self.width = w = rng.uniform(1.3, 1.65)
        height = rng.uniform(2.4, 3.0)
        door = rng.uniform(-.38, -.17)
        right = door + rng.uniform(.61, .82)
        top = rng.uniform(1.78, 2.14)
        depth = rng.uniform(.13, .29)
        faces = []

        def face(axis, level, a, b, sign):
            others = [i for i in range(3) if i != axis]
            low, high = np.zeros(3), np.zeros(3)
            low[axis] = high[axis] = level
            low[others], high[others] = (a[0], b[0]), (a[1], b[1])
            normal = np.eye(3)[axis] * sign
            faces.append((low, high, normal))

        length = (-8, rng.uniform(3.2, 4.1))
        face(2, 0, length, (-w, w), 1)
        face(2, height, length, (-w, w), -1)
        face(1, -w, length, (0, height), 1)
        for x, sign in zip(length, (1, -1)):
            face(0, x, (-w, w), (0, height), sign)
        face(1, w, (length[0], door), (0, height), -1)
        face(1, w, (right, length[1]), (0, height), -1)
        face(1, w, (door, right), (top, height), -1)
        face(1, w + depth, (door, right), (0, top), -1)
        for x, sign in ((door, 1), (right, -1)):
            face(0, x, (w, w + depth), (0, top), sign)
        face(2, top, (door, right), (w, w + depth), -1)
        face(2, 0, (door, right), (w, w + depth), 1)
        for x, span, relief, z0, z1 in [
                (door - .39, .27, rng.uniform(.03, .09), .80, 1.62),
                (right + .18, .19, rng.uniform(.11, .23), 0, height)]:
            face(1, w - relief, (x, x + span), (z0, z1), -1)
            face(0, x, (w - relief, w), (z0, z1), -1)
            face(0, x + span, (w - relief, w), (z0, z1), 1)
            for z, s in ((z0, -1), (z1, 1)):
                face(2, z, (x, x + span), (w - relief, w), s)
        self.low, self.high, self.normal = map(np.stack, zip(*faces))
        self.color = rng.uniform(.24, .76, (len(faces), 3))
        self.freq = rng.uniform(-12, 12, (len(faces), 3, 3))
        self.phase = rng.uniform(-np.pi, np.pi, (len(faces), 3))

    def cast(self, origin, dirs):
        den = dirs @ self.normal.T
        num = ((self.low - origin) * self.normal).sum(1)
        t = num / np.where(abs(den) > 1e-12, den, 1.)
        p = origin + t[:, :, None] * dirs[:, None]
        valid = ((abs(den) > 1e-12) & (t > 1.e-5) &
                 ((p >= self.low - 1e-10) & (p <= self.high + 1e-10)).all(-1))
        t = np.where(valid, t, np.inf)
        idx = t.argmin(1)
        r = t[np.arange(len(idx)), idx]
        if not np.isfinite(r).all():
            raise ValueError('ray escaped closed corridor')
        return origin + r[:, None] * dirs, r, self.normal[idx], idx

    def image(self, uv, T, light):
        colors = []
        for du, dv in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
            p, _, _, idx = self.cast(T[:3, 3], directions(uv + [du, dv], T))
            wave = np.einsum('ni,nij->nj', p, self.freq[idx]) + self.phase[idx]
            colors.append(np.clip(light * (self.color[idx] + .18 * np.sin(wave)), 0, 1))
        return encode_patch(colors)


def encode_patch(colors):
    # RGB plus finite differences carry texture, albedo and relief silhouettes.
    base = colors[0]
    patch = np.concatenate([2 * base - 1] + [5 * (v - base) for v in colors[1:]], 1)
    desc = normalize(np.tanh(patch @ _PATCH))
    return base, desc, desc @ _LIFT


def grid(nx, ny, rng):
    u, v = np.meshgrid(np.linspace(22, 105, nx), np.linspace(28, 69, ny))
    return np.stack((u.ravel(), v.ravel()), 1) + rng.uniform(-.42, .42, (nx * ny, 2))


@dataclass
class Scan:
    points: object
    normals: object
    rgb: object
    desc: object
    features: object
    dirs: object
    uv: object
    stereo_uv: object
    stereo_ok: object
    pose: object
    stereo_pose: object


def scan(room, T, uv, rng, bias, noise, light):
    o = T[:3, 3]
    d = directions(uv, T)
    p, r, _, _ = room.cast(o, d)
    points = o + (r + bias + rng.normal(0, noise, len(r)))[:, None] * d
    # Simulate adjacent beams for measured local-plane normals.
    tangents = []
    for shift in ((2, 0), (0, 2)):
        ends = []
        for sign in (-1, 1):
            ray = directions(uv + sign * np.array(shift), T)
            _, dist, _, _ = room.cast(o, ray)
            ends.append(o + (dist + rng.normal(0, noise, len(r)))[:, None] * ray)
        tangents.append(ends[1] - ends[0])
    n = normalize(np.cross(*tangents))
    n *= np.where((n * d).sum(1) > 0, -1, 1)[:, None]
    rgb, desc, feat = room.image(uv, T, light)
    stereo = T.copy()
    stereo[:3, 3] += .09 * T[:3, 0]
    uv2 = pixels(p, stereo)
    p2 = room.cast(stereo[:3, 3], directions(uv2, stereo))[0]
    return Scan(points, n, rgb, desc, feat, d, uv, uv2,
                np.linalg.norm(p2 - p, axis=1) < 1e-6, T, stereo)


@dataclass
class Lio:
    prior: object
    cloud: object
    H: object


def ring_dirs(weak):
    rays = []
    for axis, sign in [(2, 1), (2, -1), (1, -1)] + ([] if weak else [(0, 1)]):
        others = [i for i in range(3) if i != axis]
        a, b = np.meshgrid(np.linspace(-.54, .54, 6), np.linspace(-.50, .50, 4))
        dirs = np.zeros((24, 3))
        dirs[:, axis] = sign
        dirs[:, others] = np.column_stack((a.ravel(), b.ravel())) * (.35 if axis == 0 else 1)
        rays.extend(normalize(dirs))
    return np.array(rays)


def ring_scan(room, T, rng, bias, stride):
    d = ring_dirs(False)[::stride]
    o = T[:3, 3]
    def points(rays):
        r = room.cast(o, rays)[1]
        return o + (r + bias + rng.normal(0, .004, len(r)))[:, None] * rays
    p = points(d)
    u = normalize(np.cross(d, [.7, .2, .4]))
    v = np.cross(d, u)
    n = normalize(np.cross(points(normalize(d + .04*u)) - p,
                           points(normalize(d + .04*v)) - p))
    return p, n * np.where((n*d).sum(1) > 0, -1, 1)[:, None]


def lidar_frontend(room, T, rng, weak, raw):
    """Point-to-plane odometry to a noisy preceding sweep, independent of tokens.

    Weak rings hit floor, ceiling and the undecorated side. The healthy sweep
    also samples the end wall. Fit observed Manhattan plane normals from
    adjacent beams. No truth normals or C geometry labels enter registration.
    """
    dirs = ring_dirs(weak)
    ref_o = T[:3, 3] + [-.08, .015, 0]
    def sweep(o, rays):
        _, r, _, _ = room.cast(o, rays)
        return o + (r + rng.normal(0, .003, len(r)))[:, None] * rays
    ref = sweep(ref_o, dirs)
    t1 = normalize(np.cross(dirs, [.7, .2, .4]))
    t2 = np.cross(dirs, t1)
    normals = normalize(np.cross(sweep(ref_o, normalize(dirs + .04*t1)) - ref,
                                 sweep(ref_o, normalize(dirs + .04*t2)) - ref))
    # Manhattan plane extraction; reject edges/oblique fits.
    keep = abs(normals).max(1) > .97
    n = np.eye(3)[abs(normals[keep]).argmax(1)]
    ref = ref[keep]
    tree = cKDTree(ref)
    cloud = (sweep(T[:3, 3], dirs) - T[:3, 3]) @ T[:3, :3]
    prior = raw.copy()
    for _ in range(4):
        x = cloud @ prior[:3, :3].T + prior[:3, 3]
        dist, ids = tree.query(x)
        use = dist < .42
        q, m, target = x[use], n[ids[use]], ref[ids[use]]
        J = np.concatenate((m, np.cross(q, m)), 1)
        H = J.T @ J
        delta = np.linalg.solve(H + .002 * np.eye(6), -J.T @ ((q-target)*m).sum(1))
        R = Rotation.from_rotvec(delta[3:]).as_matrix()
        prior[:3, :3] = R @ prior[:3, :3]
        prior[:3, 3] = R @ prior[:3, 3] + delta[:3]
    return Lio(prior, cloud, H / .02**2)


@dataclass
class Episode:
    scene_id: int
    a: Scan
    b: Scan
    old: Scan
    c_pose: object
    c_uv: object
    c_rgb: object
    c_desc: object
    weak: Lio
    healthy: Lio
    ray_dirs: object
    ranges: object
    gt_normals: object
    K: object
    permutation: object
    rings_a: object
    rings_b: object


def episode(scene_id, device='cpu', visit=0):
    from dataclasses import fields, is_dataclass
    room = Corridor(scene_id)
    rng = np.random.default_rng([scene_id, visit, 183])
    A, B, C = (pose(x, y, z, ang) for x, y, z, ang in
               [(-.12, .11, 1.25, -.043), (.11, .18, 1.27, .041),
                (.01, .13, 1.24, -.014)])
    a = scan(room, A, grid(10, 6, rng)[rng.random(60) > .15], rng, .028, .006, .97)
    b = scan(room, B, grid(14, 8, rng), rng, .001, .003, 1.025)
    old = scan(room, pose(-4.8, .18, 1.3), grid(4, 3, rng), rng, .01, .004, .99)
    uv = grid(8, 5, rng)
    rgb, desc, _ = room.image(uv, C, 1.009)
    dirs = directions(grid(7, 4, rng), C)
    _, ranges, normals, _ = room.cast(C[:3, 3], dirs)
    raw = C.copy()
    raw[0, 3] += rng.choice([-1, 1]) * rng.uniform(.15, .25)
    raw[:3, :3] = Rotation.from_rotvec(normalize(rng.normal(size=3)) *
                                        np.deg2rad(rng.uniform(1, 2))).as_matrix() @ C[:3, :3]
    data = Episode(scene_id, a, b, old, C, uv, rgb, desc,
                   lidar_frontend(room, C, rng, True, raw),
                   lidar_frontend(room, C, rng, False, raw), dirs, ranges, normals,
                   K, rng.permutation(len(b.points)), ring_scan(room, A, rng, .02, 2),
                   ring_scan(room, B, rng, .001, 1))
    def convert(x):
        if is_dataclass(x):
            return type(x)(*(convert(getattr(x, f.name)) for f in fields(x)))
        if isinstance(x, tuple):
            return tuple(map(convert, x))
        if isinstance(x, np.ndarray):
            dtype = { 'f': torch.float32, 'i': torch.long, 'b': torch.bool }[x.dtype.kind]
            return torch.as_tensor(x, device=device, dtype=dtype)
        return x
    return convert(data)
