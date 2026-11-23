"""Prepare writable observations without reading C/D range scans. Targets live separately."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

SUPPORT = (0, 1, 3, 4)
CELL = 0.8
RADIUS = 0.6


def world(xyz, T):
    return xyz @ T[:3, :3].T + T[:3, 3]


def unproject(uv, z, K):
    return (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T) * z[:, None]


def project(xyz, K, size):
    h, w = size
    good = xyz[:, 2] > 0.2
    xy = (xyz @ K.T)[:, :2] / np.maximum(xyz[:, 2:], 0.01)
    use = (
        good
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w - 1)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h - 1)
    )
    return xy[use], xyz[use, 2]


def front_samples(points, K, size):
    uv, z = project(points, K, size)
    # Resolve collisions at identical pixels by keeping the nearest visible return.
    uv = np.rint(uv).astype(int)
    sort = np.argsort(z)
    _, sel = np.unique(uv[sort, 1] * size[1] + uv[sort, 0], return_index=True)
    take = sort[sel]
    return uv[take], z[take]


def nearest_explicit(map_world, T, K, uv, size):
    pts = (map_world - T[:3, 3]) @ T[:3, :3]
    xy, z = front_samples(pts, K, size)
    if not len(xy):
        return (np.zeros(len(uv)),) * 4
    dist, idx = cKDTree(xy).query(uv)
    weight = np.exp(-0.5 * (dist / 1.5) ** 2) * (dist <= 4)
    zp = z[idx]
    if len(xy) < 8 or not len(uv):
        return zp, weight, zp, weight
    # A measured surfel provides a stronger explicit baseline between LiDAR rings.
    cloud = unproject(xy, z, K)
    used, inv = np.unique(idx, return_inverse=True)
    radius, knn = cKDTree(cloud).query(cloud[used], k=8)
    samples = cloud[knn]
    mu = samples.mean(axis=1)
    centered = samples - mu[:, None, :]
    val, vec = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normal = vec[:, :, 0][inv]
    rays = unproject(uv, np.ones(len(uv)), K)
    dot = (rays * normal).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        plane = (normal * mu[inv]).sum(1) / dot
    good = (
        (radius[inv, -1] < 0.55)
        & (val[inv, 0] < 0.12 * val[inv, 1])
        & (val[inv, 1] > 0.0001)
    )
    good &= (abs(dot) > 0.25) & (dist < 11) & (np.abs(plane - zp) < 0.4) & (plane > 0.2)
    wplane = np.exp(-0.5 * (dist / 4.5) ** 2)
    return (
        zp,
        weight,
        np.where(good, plane, zp),
        np.where(good, np.maximum(weight, wplane), weight),
    )


def keypoints_for_pose(a, b):
    im1, im2 = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (a, b)]
    detector = cv2.SIFT_create(nfeatures=1200)
    k1, d1 = detector.detectAndCompute(im1, None)
    k2, d2 = detector.detectAndCompute(im2, None)
    if d1 is None or d2 is None or min(len(d1), len(d2)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    good = [
        m
        for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2)
        if m.distance < 0.72 * n.distance
    ]
    good = sorted(good, key=lambda m: m.distance)
    seen = set()
    pairs = []
    for m in good:
        if m.trainIdx not in seen:
            pairs.append((k1[m.queryIdx].pt, k2[m.trainIdx].pt))
            seen.add(m.trainIdx)
    if not pairs:
        return np.empty((0, 2)), np.empty((0, 2))
    return tuple(np.array(pairs).transpose(1, 0, 2))


def build(event, prior, anchors, flow, teacher, out, stride=6, loop_uv=None):
    obs = np.load(event / "observations.npz")
    rgbs = obs["rgb"]
    K = obs["K"]
    T = obs["poses"]
    pri = np.load(prior)
    raw = pri["depth"].astype("f4")
    features = pri["features"].astype("f4")
    h, w = raw.shape[1:]
    scans = {i: obs["scan_" + str(i)] for i in SUPPORT}
    use = {
        i: np.arange(len(v)) % 5 != 0 if i in (3, 4) else np.ones(len(v), bool)
        for i, v in scans.items()
    }
    A = np.concatenate([world(scans[i], T[i]) for i in (0, 1)])
    AB = np.concatenate([world(scans[i][use[i]], T[i]) for i in SUPPORT])
    visual_maps = {}
    for name, path in [("flow", flow), ("teacher", teacher)]:
        if path is None:
            continue
        with np.load(path) as candidates:
            extra = [
                world(
                    unproject(candidates[str(i)][:, :2], candidates[str(i)][:, 2], K),
                    T[i],
                )
                for i in (3, 4)
            ]
        visual_maps[name] = np.concatenate([AB] + extra)
    rat = []
    for i in (0, 1):
        uv, z = front_samples(scans[i], K, (h, w))
        rat.extend(z / raw[i, uv[:, 1], uv[:, 0]])
    scale = float(np.median(rat))
    depth = raw * scale
    pins = np.load(anchors)["AB"]
    tree = cKDTree(pins)
    # All cell coordinates are in the A0 keyframe (stable under a world gauge change).
    ids_world = np.floor(((pins - T[0, :3, 3]) @ T[0, :3, :3]) / CELL).astype(int)
    unique, ids = np.unique(ids_world, axis=0, return_inverse=True)
    n = len(unique)
    data = {"K": K, "pose_B": T[4], "n": n, "scale": scale}
    for i in (3, 4, 5, 6):
        vpatch, upatch = np.mgrid[7:h:14, 7:w:14]
        patch_uv = np.c_[upatch.ravel(), vpatch.ravel()]
        patch_depth = depth[i, vpatch, upatch].ravel()
        dist, near = tree.query(world(unproject(patch_uv, patch_depth, K), T[i]))
        data["patch_cell" + str(i)] = np.where(dist <= RADIUS, ids[near], n).astype(
            "i4"
        )

    def pack(role, i, uv, z=None, mapping=AB):
        uv = np.array(uv, dtype=float).reshape(-1, 2)
        xy = np.rint(uv).astype(int)
        base = depth[i, xy[:, 1], xy[:, 0]].astype(float)
        xyz = unproject(uv, base, K)
        dist, near = tree.query(world(xyz, T[i]))
        cell = np.where(dist <= RADIUS, ids[near], n)
        dot, dotw, ex, blend = nearest_explicit(mapping, T[i], K, uv, (h, w))
        dotw *= (dot > 0) & (np.abs(np.log(np.maximum(dot, 0.01) / base)) < 0.5)
        # Occlusions can project background measurements onto the current foreground.
        stable = (ex > 0) & (np.abs(np.log(np.maximum(ex, 0.01) / base)) < 0.5)
        blend *= stable
        feat = features[i, xy[:, 1] // 14, xy[:, 0] // 14]
        inputs = np.c_[
            feat, np.log(base), xyz[:, 0] / base, xyz[:, 1] / base, np.minimum(dist, 1)
        ]
        for name, value in dict(
            x=inputs.astype("f4"),
            cell=cell.astype("i4"),
            base=base.astype("f4"),
            dot=np.where(dot > 0, dot, base).astype("f4"),
            dotw=dotw.astype("f4"),
            explicit=np.where(ex > 0, ex, base).astype("f4"),
            blend=blend.astype("f4"),
            uv=uv.astype("f4"),
        ).items():
            data[role + "_" + name] = value
        if role in ("C", "D", "pose"):
            for method, cloud in visual_maps.items():
                _, _, surface, weight = nearest_explicit(cloud, T[i], K, uv, (h, w))
                weight *= (surface > 0) & (
                    np.abs(np.log(np.maximum(surface, 0.01) / base)) < 0.5
                )
                data[role + "_explicit_" + method] = np.where(
                    surface > 0, surface, base
                ).astype("f4")
                data[role + "_blend_" + method] = weight.astype("f4")
        if z is not None:
            data[role + "_z"] = np.asarray(z, dtype="f4")

    for i in (3, 4):
        for label, mask in [("write", use[i]), ("check", ~use[i])]:
            uv, z = front_samples(scans[i][mask], K, (h, w))
            pack(label + str(i), i, uv, z, A)
        for name, path in [("flow", flow), ("teacher", teacher)]:
            if path is not None:
                points = np.load(path)[str(i)]
                pack(name + str(i), i, points[:, :2], points[:, 2], A)
    start = stride // 2
    v, u = np.mgrid[start:h:stride, start:w:stride]
    for role, i in [("C", 5), ("D", 6)]:
        pack(role, i, np.c_[u.ravel(), v.ravel()])
    src, dst = keypoints_for_pose(rgbs[4], rgbs[5])
    pack("pose", 4, src)
    data["pose_query_uv"] = dst.astype("f4")
    if loop_uv is not None:
        pack("loop", 5, loop_uv)
        np.savez_compressed(out / "input.npz", **data)
        (out / "event.json").write_text((event / "event.json").read_text())
        return
    # Deployment inputs end here. Ground truth is serialized into a different file.
    np.savez_compressed(out / "input.npz", **data)
    with np.load(event / "reference.npz") as target:
        ref = target["depth"].astype("f4")
        truth = target["poses"] if "poses" in target else T
        np.savez_compressed(
            out / "score.npz",
            C=ref[5, v, u].ravel(),
            D=ref[6, v, u].ravel(),
            pose_B=truth[4],
            pose_C=truth[5],
        )
    (out / "event.json").write_text((event / "event.json").read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--stride", type=int, default=6)
    args = p.parse_args()
    if args.stride < 1:
        p.error("--stride must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for event in sorted((args.root / "events").iterdir()):
        name = event.name + ".npz"
        out = args.output / event.name
        if (out / "event.json").exists():
            continue
        out.mkdir(exist_ok=True)
        build(
            event,
            args.root / "features" / name,
            args.root / "pin" / name,
            args.root / "flow" / name,
            args.root / "teacher" / name if args.teacher else None,
            out,
            args.stride,
        )
        print(event.name, flush=True)


if __name__ == "__main__":
    main()
