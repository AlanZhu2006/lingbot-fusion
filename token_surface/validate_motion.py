"""Independent LiDAR veto for a token-map pose proposal and paired known-offset diagnostic."""

import argparse
from collections import deque
from functools import lru_cache
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch
from replay import Route, K, load_model, restore
from registration import move, register
from prepare import world


class LaserWitness:
    def __init__(self, route):
        self.route = route
        # Every slow query and map used the last completed scan. Reserve a different, older one.
        self.used = np.searchsorted(route.fast[:, 0], route.times[0], side="right") - 1
        self.ids = self.used - 1
        assert min(self.ids) >= 0 and not set(self.used).intersection(self.ids)

    @lru_cache(maxsize=10)
    def scan(self, i):
        r = self.route
        idx = self.ids[i]
        assert r.fast[idx, 0] < r.times[0, i]
        xyz = np.fromfile(r.scanfiles[idx], "<f4").reshape(-1, 4)[:, :3]
        dist = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(dist > 1) & (dist < 28)]
        _, sel = np.unique(np.floor(xyz / 0.18).astype(int), axis=0, return_index=True)
        T = np.linalg.inv(r.cw[0, i]) @ r.wl[idx]
        return world(xyz[sel], T)

    @lru_cache(maxsize=8)
    def surface(self, i):
        xyz = self.scan(i)
        tree = cKDTree(xyz)
        radius, idx = tree.query(xyz, k=10)
        pts = xyz[idx]
        mu = pts.mean(1)
        d = pts - mu[:, None]
        val, vec = np.linalg.eigh(d.transpose(0, 2, 1) @ d)
        ok = (radius[:, -1] < 1.0) & (val[:, 0] < 0.12 * val[:, 1]) & (val[:, 1] > 1e-3)
        return tree, mu, vec[:, :, 0], ok

    def validate(self, i, refs, poses, prior, candidate):
        points = self.scan(i)[::3]
        delta = []
        directions = []
        for j in refs:
            assert self.ids[j] != self.ids[i] and j < i
            tree, centers, normals, good = self.surface(j)
            base = np.linalg.inv(poses[j])
            p0 = world(points, base @ prior)
            p1 = world(points, base @ candidate)
            d, idx = tree.query(p0)
            ok = (d < 0.5) & good[idx]
            if not ok.any():
                continue
            idx = idx[ok]
            n = normals[idx]
            q = centers[idx]
            # Both proposals use the same correspondences and same robust metric.
            r0 = np.abs(((p0[ok] - q) * n).sum(1))
            r1 = np.abs(((p1[ok] - q) * n).sum(1))
            delta.extend((np.minimum(r0, 0.22) - np.minimum(r1, 0.22)).tolist())
            az = np.arctan2(points[ok, 0], points[ok, 2])
            directions.extend(
                np.floor((az + np.pi) / (np.pi / 4)).astype(int).clip(0, 7)
            )
        dd = np.asarray(delta)
        dirs = np.asarray(directions)
        bins = [float(np.mean(dd[dirs == a])) for a in range(8) if sum(dirs == a) >= 12]
        if len(bins) < 4:
            return False, dict(beams=len(dd), sectors=len(bins))
        # One-sided, sector-balanced check. A doubtful correction falls back to the initial pose.
        gain = float(np.mean(bins))
        se = float(np.std(bins, ddof=1) / np.sqrt(len(bins)))
        return bool(gain > se and np.median(bins) > 0), dict(
            beams=len(dd), sectors=len(bins), gain_m=gain, sector_se_m=se
        )


def committed_frames(source, follow):
    offset = 0
    while True:
        if (source / "receipt.json").exists():
            rows = [
                json.loads(s)
                for s in (source / "frames.jsonl").read_text().splitlines()
            ]
            yield from rows[offset:]
            return
        if not follow:
            raise FileNotFoundError("The map replay has not finished")
        if (source / "window.npz").exists():
            with np.load(source / "window.npz") as ck:
                rows = json.loads(str(ck["rows"]))
            yield from rows[offset:]
            offset = len(rows)
        time.sleep(4)


def validate(out, source, follow):
    route = Route()
    witness = LaserWitness(route)
    torch.set_num_threads(8)
    model = load_model()
    poses = {arm: list(route.cw[0, :2]) for arm in ("frozen", "shared8", "local8")}
    maps = {k: deque(maxlen=3) for k in poses}
    records = []
    challenges = []
    for row in committed_frames(source, follow):
        i = row["frame"]
        inc = np.linalg.inv(route.cw[0, i - 1]) @ route.cw[0, i]
        current = route.scan(0, i)
        for arm, path in poses.items():
            prior = path[-1] @ inc
            refs = maps[arm]
            candidate, log = register(
                route, i, K, refs, path, prior, current, ("rgb", "lidar")
            )
            ok = False
            info = {}
            if log["accepted"]:
                ok, info = witness.validate(
                    i, log["references"], path, prior, candidate
                )
            path.append(candidate if ok else prior)
            records.append(
                dict(frame=i, arm=arm, proposed=log["accepted"], committed=ok, **info)
            )
            # Independent perturbation, identical map anchor poses/initial pose in each arm.
            # This query never modifies the live trajectory or the archive.
            if i >= 5 and i % 8 == 5:
                sign = 1 if (i // 8) % 2 == 0 else -1
                off = move(np.array([0, sign * np.deg2rad(0.8), 0, sign * 0.15, 0, 0]))
                init = route.cw[0, i] @ off
                target, rc = register(
                    route, i, K, refs, route.cw[0], init, current, ("rgb", "lidar")
                )
                take, w = (
                    witness.validate(i, rc["references"], route.cw[0], init, target)
                    if rc["accepted"]
                    else (False, {})
                )
                challenges.append(
                    dict(
                        frame=i,
                        anchor=rc["references"][-1],
                        arm=arm,
                        proposed=rc["accepted"],
                        committed=take,
                        init=init.tolist(),
                        raw=target.tolist(),
                        guarded=(target if take else init).tolist(),
                        **w,
                    )
                )
        decoded = {}
        for stage in ("revisions", "maps"):
            for arm, entry in row.get(stage, {}).items():
                name = entry["file"]
                if name not in decoded:
                    s, h = restore(model, source / "maps" / name)
                    assert h == entry["depth_sha"]
                    decoded[name] = s
                s = decoded[name]
                history = {q.frame: q for q in maps[arm]}
                history[s.frame] = s
                maps[arm] = deque([history[j] for j in sorted(history)], maxlen=3)
        if i % 32 == 0:
            print("validated", i, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "tracks.npz", time=route.times[0, : len(poses["frozen"])], **poses
    )
    (out / "verification.json").write_text(
        json.dumps(
            dict(
                candidates=records,
                challenge=challenges,
                fit_scan_ids=witness.used.tolist(),
                validation_scan_ids=witness.ids.tolist(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    validate(a.out, a.source, a.follow)
