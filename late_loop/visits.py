"""Find three physical visits in timestamp order from FAST-LIO and calibrated RGB only."""

import json
import sys
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "long_sequence")]
from poses import interpolate, matrices  # noqa: E402
from prepare import world  # noqa: E402

DATA = Path("/home/asus/datasets/oxford_spires")
ROUTE = ROOT / "runs/long-oxford"
OUT = ROOT / "runs/late-loop"
K = np.array([[168.0, 0, 167.5], [0, 168.0, 125.5], [0, 0, 1.0]])
CAMS = ("cam0", "cam1", "cam2")
cv2.setNumThreads(1)


class Route:
    def __init__(self):
        folder = DATA / "observatory_quarter_01/images"
        self.fast = np.loadtxt(ROUTE / "fast/poses.txt")
        self.wl = matrices(self.fast)
        self.files = []
        self.maps = []
        self.cw = []
        self.times = []
        calib = yaml.safe_load((ROUTE / "raw/cam-lidar-imu.yaml").read_text())
        for cam in CAMS:
            files = sorted(
                p
                for p in (folder / cam).glob("*.jpg")
                if self.fast[0, 0] <= float(p.stem) <= self.fast[-1, 0]
            )
            self.files.append(files)
            t = np.array([float(p.stem) for p in files])
            self.times.append(t)
            self.cw.append(
                interpolate(self.fast[:, 0], self.wl, t)
                @ np.linalg.inv(calib[cam]["T_cam_lidar"])
            )
            spec = yaml.safe_load((DATA / "calib" / (cam + ".yaml")).read_text())
            self.maps.append(
                cv2.fisheye.initUndistortRectifyMap(
                    np.array(spec["camera_matrix"]["data"]).reshape(3, 3),
                    np.array(spec["distortion_coefficients"]["data"]),
                    np.eye(3),
                    K,
                    (336, 252),
                    cv2.CV_32FC1,
                )
            )
        # Some shutters skip an exposure; retain only a common timestamp triplet.
        ref = self.times[0]
        ids = [np.abs(t[:, None] - ref).argmin(0) for t in self.times]
        good = np.logical_and.reduce(
            [np.abs(t[idx] - ref) < 0.026 for t, idx in zip(self.times, ids)]
        )
        self.files = [[fl[j] for j in ix[good]] for fl, ix in zip(self.files, ids)]
        self.cw = [arr[ix[good]] for arr, ix in zip(self.cw, ids)]
        self.times = np.stack([arr[ix[good]] for arr, ix in zip(self.times, ids)])
        assert np.max(np.ptp(self.times, axis=0)) < 0.05
        self.cw = np.stack(self.cw)
        self.p = self.cw[0, :, :3, 3]
        self.scanfiles = sorted((ROUTE / "rate10/fast/deskew").glob("*.bin"))
        assert np.array_equal([int(p.stem) for p in self.scanfiles], self.fast[:, -1])
        self.det = cv2.SIFT_create(nfeatures=1100)

    @lru_cache(maxsize=100)
    def image(self, cam, i):
        return cv2.cvtColor(
            cv2.remap(
                cv2.imread(str(self.files[cam][i])), *self.maps[cam], cv2.INTER_LINEAR
            ),
            cv2.COLOR_BGR2RGB,
        )

    @lru_cache(maxsize=1100)
    def features(self, c, i):
        k, d = self.det.detectAndCompute(
            cv2.cvtColor(self.image(c, i), cv2.COLOR_RGB2GRAY), None
        )
        return np.array([p.pt for p in k], np.float32), d

    @lru_cache(maxsize=3500)
    def match(self, c, i, ca, a):
        p, d = self.features(c, i)
        q, e = self.features(ca, a)
        if d is None or e is None or min(len(d), len(e)) < 8:
            return np.empty((0, 2)), np.empty((0, 2))
        links = {}
        for x, y in cv2.BFMatcher().knnMatch(d, e, k=2):
            if x.distance < 0.74 * y.distance and (
                x.trainIdx not in links or x.distance < links[x.trainIdx].distance
            ):
                links[x.trainIdx] = x
        pts = np.array(
            [(p[x.queryIdx], q[x.trainIdx]) for x in links.values()], np.float32
        )
        if len(pts) < 8:
            return np.empty((0, 2)), np.empty((0, 2))
        cv2.setRNGSeed(1124)
        _, m = cv2.findFundamentalMat(pts[:, 0], pts[:, 1], cv2.FM_RANSAC, 1.4, 0.999)
        if m is None:
            return np.empty((0, 2)), np.empty((0, 2))
        pts = pts[m.ravel().astype(bool)]
        return pts[:, 0], pts[:, 1]

    def scan(self, cam, i):
        row = np.searchsorted(self.fast[:, 0], self.times[cam, i], side="right") - 1
        xyz = np.fromfile(self.scanfiles[row], "<f4").reshape(-1, 4)[:, :3]
        r = np.linalg.norm(xyz, axis=1)
        return world(
            xyz[(r > 0.7) & (r < 45)], np.linalg.inv(self.cw[cam, i]) @ self.wl[row]
        ).astype("f4")


def wide(uv):
    return (
        len(uv) >= 16
        and cv2.contourArea(cv2.convexHull(uv.astype("f4"))) > 0.035 * 336 * 252
    )


def pack(route, candidate, destination):
    _, ca, a, cb, b, cc, c, away, away2, nab = candidate
    # Each event is sealed independently. The detector selected the memory using past data.
    indices = [a, a + 1, away, b - 1, b, away2, c]
    cams = [ca, ca, ca, cb, cb, cc, cc]
    times = route.times[cams, indices]
    assert np.all(np.diff(times) > 0)
    uv, xy = route.match(cc, c, ca, a)
    name = f"c{c:03d}_b{b:03d}_a{a:03d}"
    out = destination / "events" / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "input.npz",
        rgb=np.stack([route.image(k, i) for k, i in zip(cams, indices)]),
        poses=route.cw[cams, indices],
        K=K,
        uv=uv,
        xy=xy,
        **{f"scan_{r}": route.scan(cams[r], indices[r]) for r in (0, 1, 4)},
    )
    rec = dict(
        name=name,
        indices=indices,
        cameras=cams,
        times=times.tolist(),
        ab_matches=nab,
        ac_matches=len(uv),
        departure_m=[
            float(np.linalg.norm(route.p[i] - route.p[a])) for i in (away, away2)
        ],
        ab_s=float(times[4] - times[0]),
        bc_s=float(times[6] - times[4]),
    )
    return rec


def main():
    route = Route()
    t = route.times[0]
    p = route.p
    OUT.mkdir(parents=True, exist_ok=True)
    visits = {}
    eligible = []
    last = -100.0
    events = []
    # One archived memory per historical camera/keyframe; first qualifying B writes once.
    for c in range(3, len(t)):
        candidates = []
        for a in range(0, c - 2, 3):
            distance = np.linalg.norm(p[a : c + 1] - p[a], axis=1)
            if distance[-1] > 8 or t[c] - t[a] < 20:
                continue
            for ca in range(3):
                for cc in range(3):
                    if route.cw[ca, a, :3, 2] @ route.cw[cc, c, :3, 2] < 0.55:
                        continue
                    ab = visits.get((ca, a))
                    start = a + 1 if ab is None else ab[1]
                    if t[c] - t[start] < 20:
                        continue
                    far = np.flatnonzero(distance[start - a :] >= 15)
                    if not len(far) or not np.any(
                        (distance[start - a : -1] >= 15)
                        & (distance[start - a + 1 :] >= 15)
                    ):
                        continue
                    streak = np.split(far, np.flatnonzero(np.diff(far) > 1) + 1)
                    if not any(t[start + x[-1]] - t[start + x[0]] >= 5 for x in streak):
                        continue
                    uv, xy = route.match(cc, c, ca, a)
                    if not wide(uv) or not wide(xy):
                        continue
                    if ab is None:
                        visits[(ca, a)] = (cc, c, int(a + np.argmax(distance)), len(uv))
                    else:
                        cb, b, away, nab = ab
                        candidates.append(
                            (
                                len(uv),
                                ca,
                                a,
                                cb,
                                b,
                                cc,
                                c,
                                away,
                                int(b + np.argmax(distance[b - a :])),
                                nab,
                            )
                        )
        if not candidates:
            continue
        eligible.append(dict(c=c, count=len(candidates), candidates=candidates))
        if t[c] - last < 5:
            continue
        rec = pack(route, max(candidates), OUT)
        events.append(rec)
        last = t[c]
        print(rec, flush=True)
    (OUT / "visits.json").write_text(
        json.dumps(
            dict(
                cameras=CAMS,
                frames=len(t),
                ab_memories=len(visits),
                archive=[[ca, a, *v] for (ca, a), v in visits.items()],
                candidate_arrivals=eligible,
                events=events,
            ),
            indent=2,
        )
    )
    print(
        "visits",
        len(visits),
        "candidate arrivals",
        len(eligible),
        "selected",
        len(events),
    )


if __name__ == "__main__":
    main()
