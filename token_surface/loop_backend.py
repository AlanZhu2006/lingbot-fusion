"""Online submap retrieval and local/global pose updates using one token surface registration function."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from replay import ROOT, K, Route, load_model, restore
from registration import register, split
from conditional import ArchiveReader, front_samples
from validate_motion import LaserWitness, committed_frames

sys.path.insert(0, str(ROOT / "runs/long-oxford/pydeps"))
import gtsam  # noqa: E402


class PoseGraph:
    def __init__(self, first):
        if int(np.__version__.split(".")[0]) != 1:
            raise RuntimeError(
                "The installed GTSAM extension needs the pinned NumPy 1.x graph runtime"
            )
        self.solver = gtsam.ISAM2()
        self.poses = []
        self.loop_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345),
            gtsam.noiseModel.Diagonal.Sigmas(
                np.r_[np.full(3, np.deg2rad(3.0)), np.full(3, 0.30)]
            ),
        )
        self.extend(first, 1.0, None)

    def extend(self, pose, dt, loop):
        j = len(self.poses)
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        values.insert(j, gtsam.Pose3(pose))
        if j:
            sig = np.r_[np.full(3, np.deg2rad(0.2)), np.full(3, 0.04)] * np.sqrt(dt)
            graph.add(
                gtsam.BetweenFactorPose3(
                    j - 1,
                    j,
                    gtsam.Pose3(np.linalg.inv(self.poses[-1]) @ pose),
                    gtsam.noiseModel.Diagonal.Sigmas(sig),
                )
            )
        else:
            graph.add(
                gtsam.PriorFactorPose3(
                    0,
                    gtsam.Pose3(pose),
                    gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-6)),
                )
            )
        if loop is not None:
            a, T = loop
            graph.add(gtsam.BetweenFactorPose3(a, j, gtsam.Pose3(T), self.loop_noise))
        self.solver.update(graph, values)
        self.poses.append(self.solver.calculateEstimatePose3(j).matrix())
        if loop is not None:
            self.solver.update()
            state = self.solver.calculateEstimate()
            self.poses = [state.atPose3(k).matrix() for k in range(j + 1)]
        return self.poses[-1]


def descriptor(file):
    with np.load(file) as f:
        x = f["tokens"][0, -18 * 24 :].astype("f4").reshape(18, 24, -1)
    key = x.reshape(2, 9, 2, 12, -1).mean((1, 3)).ravel()
    return key / max(np.linalg.norm(key), 1e-7)


def retrieve(keys, descriptor, i, times, fast_xyz):
    eligible = (
        j
        for j in keys
        if times[i] - times[j] >= 35
        and np.max(np.linalg.norm(fast_xyz[j:i] - fast_xyz[j], axis=1)) >= 12
    )
    return sorted(eligible, key=lambda j: float(keys[j] @ descriptor), reverse=True)[:6]


def span(p):
    return (
        cv2.contourArea(cv2.convexHull(p.astype("f4"))) / (336 * 252)
        if len(p) >= 3
        else 0.0
    )


def loop_candidate(route, i, rank, read_surface, poses, local, witness):
    tried = []
    for j in rank:
        uv, old = route.match(0, i, 0, j)
        if len(uv) < 18 or min(span(uv), span(old)) < 0.05:
            continue
        surf = read_surface(j)
        xx, yy = np.rint(old).astype(int).T
        use = surf.visual[yy, xx]
        xyz = surf.xyz[yy[use], xx[use]]
        uv = uv[use]
        held = split(uv)
        if held.sum() < 5 or (~held).sum() < 12:
            continue
        cv2.setRNGSeed(117)
        ok, r, t, ids = cv2.solvePnPRansac(
            xyz[~held],
            uv[~held],
            K,
            None,
            iterationsCount=350,
            reprojectionError=2.5,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or ids is None or len(ids) < 12:
            continue
        rel = np.eye(4)
        rel[:3, :3] = cv2.Rodrigues(r)[0]
        rel[:3, 3] = t.ravel()
        T = poses[j] @ np.linalg.inv(rel)
        diff = np.linalg.inv(local) @ T
        if np.linalg.norm(diff[:3, 3]) > 4 or Rotation.from_matrix(
            diff[:3, :3]
        ).magnitude() > np.deg2rad(25):
            continue
        # The same joint reader as ordinary tracking, this time with a wide-baseline PnP seed.
        refined, report = register(
            route, i, K, [surf], poses, T, route.scan(0, i), ("rgb", "lidar")
        )
        if report["reason"] == "coverage":
            continue
        rel = np.linalg.inv(refined) @ poses[j]
        q = (xyz[held] @ rel[:3, :3].T + rel[:3, 3]) @ K.T
        err = np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 0.1) - uv[held], axis=1)
        if np.median(err) > 2.5 or np.mean(err < 4) < 0.65:
            continue
        # Validate even a good two-view seed against a disjoint physical scan, relative to the local trajectory.
        take, proof = witness.validate(i, [j], poses, local, refined)
        record = dict(
            anchor=j,
            query=i,
            accepted=take,
            inliers=len(ids),
            held=len(err),
            held_median_px=float(np.median(err)),
            joint_refinement=report["accepted"],
            witness=proof,
        )
        tried.append(record)
        if take:
            z = np.linalg.inv(poses[j]) @ refined
            record["factor"] = z.tolist()
            return (j, z), tried
    return None, tried


def run(source, out, follow, weights=None):
    route = Route()
    laser = LaserWitness(route)
    torch.set_num_threads(8)
    model = load_model()
    fast = route.cw[0]
    times = route.times[0]

    @lru_cache(maxsize=20)
    def decode(name):
        surf, _ = restore(model, source / "maps" / name)
        return surf

    strategies = {k: (k, "native") for k in ("frozen", "shared8", "local8")}
    reader = None
    geometry = []
    if weights is not None:
        reader = ArchiveReader(source / "maps", decode, K, weights)
        strategies = {
            "frozen_trained": ("frozen", "trained"),
            "shared_uniform": ("shared8", "uniform"),
            "shared_trained": ("shared8", "trained"),
        }
    graphs = {k: PoseGraph(fast[0]) for k in strategies}
    online = {}
    versions = {}
    last = {}
    logs = []
    keys = {}
    for k, g in graphs.items():
        g.extend(fast[1], times[1] - times[0], None)
        online[k] = list(g.poses)
        versions[k] = {}
        last[k] = -1e6
    for row in committed_frames(source, follow):
        i = row["frame"]
        dt = times[i] - times[i - 1]
        inc = np.linalg.inv(fast[i - 1]) @ fast[i]
        current = route.scan(0, i)
        desc = (
            descriptor(source / "maps" / row["maps"]["frozen"]["file"])
            if row["maps"]
            else None
        )
        eligible = []
        if desc is not None and i % 4 == 0:
            # The global descriptor shortlist uses no proximity to the estimated camera pose.
            eligible = retrieve(keys, desc, i, times, route.p)
        for k, g in graphs.items():
            archive = versions[k]
            idx = sorted(archive)[-3:]

            def read_surface(j):
                return (
                    reader.read(j, archive, g.poses, strategies[k][1])
                    if reader is not None
                    else decode(archive[j])
                )

            refs = [read_surface(j) for j in idx]
            prior = g.poses[-1] @ inc
            candidate, info = register(
                route, i, K, refs, g.poses, prior, current, ("rgb", "lidar")
            )
            accept = (
                info["accepted"]
                and laser.validate(i, idx, g.poses, prior, candidate)[0]
            )
            local = candidate if accept else prior
            factor = None
            tested = []
            if eligible and times[i] - last[k] >= 8:
                factor, tested = loop_candidate(
                    route, i, eligible, read_surface, g.poses, local, laser
                )
            if factor is not None:
                last[k] = times[i]
            online[k].append(g.extend(local, dt, factor))
            logs.append(
                dict(
                    frame=i,
                    arm=k,
                    local_accepted=bool(accept),
                    shortlist=eligible,
                    tested=tested,
                    loop=bool(factor is not None),
                )
            )
        if desc is not None:
            keys[i] = desc
        for stage in ("revisions", "maps"):
            for k, (bank, mode) in strategies.items():
                e = row.get(stage, {}).get(bank)
                if e is None:
                    continue
                versions[k][e.get("frame", i)] = e["file"]
                if stage == "maps" and reader is not None and i % 4 == 0:
                    base = decode(e["file"]).xyz[:, :, 2]
                    conditioned = reader.read(
                        i, versions[k], graphs[k].poses, mode
                    ).xyz[:, :, 2]
                    uv, d = front_samples(laser.scan(i), K, base.shape)
                    fair = (
                        (d > 0.8)
                        & (d < 25)
                        & np.isfinite(base[uv[:, 1], uv[:, 0]])
                        & np.isfinite(conditioned[uv[:, 1], uv[:, 0]])
                    )
                    if fair.any():
                        x, y = uv[fair].T
                        geometry.append(
                            dict(
                                frame=i,
                                arm=k,
                                rays=len(x),
                                base_mae=float(np.abs(base[y, x] - d[fair]).mean()),
                                refined_mae=float(
                                    np.abs(conditioned[y, x] - d[fair]).mean()
                                ),
                            )
                        )
        if i % 32 == 0:
            print("graph", i, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "tracks.npz",
        time=times[: len(next(iter(online.values())))],
        **online,
        **{k + "_final": g.poses for k, g in graphs.items()},
    )
    if reader is not None:
        (out / "geometry.json").write_text(json.dumps(geometry, allow_nan=False))
    (out / "loops.json").write_text(json.dumps(logs, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--reader", type=Path)
    a = p.parse_args()
    run(a.source, a.out, a.follow, a.reader)
