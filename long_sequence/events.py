"""Retrieve overlapping places from estimated positions and verify appearance without reference poses."""

import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml
from poses import matrices, interpolate

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
from prepare import world  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument(
    "--images",
    type=Path,
    default=Path(
        "/home/asus/datasets/oxford_spires/observatory_quarter_01/images/cam0"
    ),
)
a = p.parse_args()
root = a.root
cv2.setNumThreads(1)
cv2.setRNGSeed(123)
fast = np.loadtxt(root / "fast/poses.txt")
wl = matrices(fast)
deskew = sorted((root / "fast/deskew").glob("*.bin"))
scans = {int(row[-1]): i for i, row in enumerate(fast)}
ids = np.array([scans[int(x.stem)] for x in deskew])
paths = sorted(
    f for f in a.images.glob("*.jpg") if fast[ids[0], 0] <= float(f.stem) <= fast[-1, 0]
)
t = np.array([float(x.stem) for x in paths])
CL = np.array(
    yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"]["T_cam_lidar"]
)
wc = interpolate(fast[:, 0], wl, t) @ np.linalg.inv(CL)
prev = np.searchsorted(fast[ids, 0], t, side="right") - 1
K = np.array([[168.0, 0, 167.5], [0, 168.0, 125.5], [0, 0, 1.0]])
# Independent physical calibration from the Oxford Spires sensor.yaml
fish = np.array(
    [
        [698.1692094914263, 0, 712.7646767255006],
        [0, 698.5147584873237, 560.5751284820508],
        [0, 0, 1.0],
    ]
)
d = np.array(
    [
        -0.04114225009462773,
        -0.002421765984053725,
        0.003400355152679783,
        -0.0018518822347983275,
    ]
)
mx, my = cv2.fisheye.initUndistortRectifyMap(
    fish, d, np.eye(3), K, (336, 252), cv2.CV_32FC1
)


def rgb(i):
    return cv2.cvtColor(
        cv2.remap(cv2.imread(str(paths[i])), mx, my, cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )


det = cv2.SIFT_create(nfeatures=1000)
features = [
    det.detectAndCompute(cv2.cvtColor(rgb(i), cv2.COLOR_RGB2GRAY), None)
    for i in range(len(t))
]


def match(i, j):
    ki, di = features[i]
    kj, dj = features[j]
    if di is None or dj is None or min(len(di), len(dj)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    pairs = cv2.BFMatcher().knnMatch(di, dj, k=2)
    best = {}
    for x, y in pairs:
        if x.distance < 0.75 * y.distance and (
            x.trainIdx not in best or x.distance < best[x.trainIdx].distance
        ):
            best[x.trainIdx] = x
    uv = np.array([ki[x.queryIdx].pt for x in best.values()]).reshape(-1, 2)
    xy = np.array([kj[x.trainIdx].pt for x in best.values()]).reshape(-1, 2)
    if len(uv) < 8:
        return uv[:0], xy[:0]
    _, mask = cv2.findFundamentalMat(uv, xy, cv2.FM_RANSAC, 1.4, 0.999)
    m = np.zeros(len(uv), bool) if mask is None else mask.ravel().astype(bool)
    return uv[m], xy[m]


(root / "events").mkdir(exist_ok=True)
last = -100
log = []
for b in range(3, len(t) - 4):
    if b - last < 3:
        continue
    dist = np.linalg.norm(wc[: b - 1, :3, 3] - wc[b, :3, 3], axis=1)
    cosine = wc[: b - 1, :3, 2] @ wc[b, :3, 2]
    cand = np.flatnonzero((t[b] - t[: b - 1] > 30) & (dist < 12) & (cosine > 0.52))
    if not len(cand):
        continue
    good = []
    for i in cand[np.argsort(dist[cand])[:8]]:
        mid = i + np.argmax(np.linalg.norm(wc[i:b, :3, 3] - wc[i, :3, 3], axis=1))
        if not i + 1 < mid < b or np.linalg.norm(wc[i, :3, 3] - wc[mid, :3, 3]) < 5:
            continue
        u, _ = match(b, i)
        if len(u) >= 14:
            good.append((len(u), int(i), int(mid)))
    if not good:
        continue
    matches, i, mid = max(good)
    c = b + 2
    uv, xy = match(c, i)
    log.append(dict(b=b, a=i, c=c, ab_inliers=matches, ac_inliers=len(uv)))
    if len(uv) < 10:
        continue
    last = b
    roles = [i, i + 1, mid, b, b + 1, c, c + 1]
    name = f"event_{b:03d}_{i:03d}"
    folder = root / "events" / name
    folder.mkdir(exist_ok=True)
    obs = {}
    for role in (0, 1, 3, 4):
        j = roles[role]
        k = prev[j]
        points = np.fromfile(deskew[k], dtype="<f4").reshape(-1, 4)[:, :3]
        rng = np.linalg.norm(points, axis=1)
        obs["scan_" + str(role)] = world(
            points[(rng > 0.7) & (rng < 45)], np.linalg.inv(wc[j]) @ wl[ids[k]]
        ).astype("f4")
    np.savez_compressed(
        folder / "observations.npz",
        poses=wc[roles],
        rgb=np.stack([rgb(j) for j in roles]),
        K=K,
        **obs,
    )
    np.savez(folder / "loop.npz", uv=uv, xy=xy)
    meta = dict(
        a=i,
        b=b,
        c=c,
        role_ids=roles,
        times=t[roles].tolist(),
        ab_inliers=matches,
        ac_inliers=len(uv),
        nodes=prev[roles].tolist(),
        scan_age_s=(t[roles] - fast[ids[prev[roles]], 0]).tolist(),
    )
    (folder / "event.json").write_text(json.dumps(meta))
(root / "retrieval.json").write_text(json.dumps(log, indent=2))
print(len(paths), "images;", len(list((root / "events").iterdir())), "events")
