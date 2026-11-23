"""Open-set loop diagnostic using independent-image LingBot patch descriptors, PnP and GICP."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from estimate_poses import refine
from prepare import front_samples, keypoints_for_pose, unproject


class Event:
    def __init__(self, root, directory):
        self.name = directory.name
        meta = json.loads((directory / "event.json").read_text())
        self.scene = meta["scene"]
        self.split = meta["split"]
        with np.load(directory / "observations.npz") as o:
            self.rgb, self.K, self.poses = o["rgb"], o["K"], o["poses"]
            self.beams = {i: o["scan_" + str(i)] for i in (0, 2, 4)}
            self.beams[4] = self.beams[4][np.arange(len(self.beams[4])) % 5 != 0]
        with np.load(root / "features" / (self.name + ".npz")) as d:
            x = d["image_descriptor"].astype(float)
            self.desc = x / np.linalg.norm(x, axis=1, keepdims=True)


def verify(old, query, i):
    src, dst = keypoints_for_pose(old.rgb[0], query.rgb[i])
    if len(src) < 12:
        return None
    pixels, z = front_samples(old.beams[0], old.K, old.rgb.shape[1:3])
    distance, neighbor = cKDTree(pixels).query(src)
    keep = distance <= 4
    if keep.sum() < 12:
        return None
    point = unproject(src[keep], z[neighbor[keep]], old.K)
    cv2.setRNGSeed(1473)
    ok, r, t, inliers = cv2.solvePnPRansac(
        point,
        dst[keep],
        query.K,
        None,
        iterationsCount=180,
        reprojectionError=2.5,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if (
        not ok
        or inliers is None
        or len(inliers) < 10
        or len(inliers) < 0.35 * len(point)
    ):
        return None
    camera = np.eye(4)
    camera[:3, :3], camera[:3, 3] = cv2.Rodrigues(r)[0], t[:, 0]
    pose, quality = refine(query.beams[i], old.beams[0], np.linalg.inv(camera))
    if not quality["accepted"] or quality["fitness"] < 0.45:
        return None
    return dict(inliers=len(inliers), fitness=quality["fitness"], pose=pose.tolist())


def related(old, query, i):
    if old.scene != query.scene:
        return False
    t = np.linalg.inv(old.poses[0]) @ query.poses[i]
    degrees = np.rad2deg(np.arccos(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1, 1)))
    return bool(np.linalg.norm(t[:3, 3]) < 2.2 and degrees < 65)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    events = [
        Event(args.root, e)
        for e in sorted((args.root / "events").iterdir())
        if e.name.startswith(("dev_", "test_", "hmtest_"))
    ]
    trials = []
    for event in events:
        gallery = [g for g in events if g.split == event.split]
        for i in (2, 4):
            ranked = sorted(
                gallery, key=lambda g: float(g.desc[0] @ event.desc[i]), reverse=True
            )
            selected = None
            for old in ranked[:3]:
                diagnostics = verify(old, event, i)
                if diagnostics is not None:
                    selected = old
                    break
            possible = any(related(g, event, i) for g in gallery)
            trials.append(
                dict(
                    event=event.name,
                    split=event.split,
                    index=i,
                    gallery_size=len(gallery),
                    positive_exists=possible,
                    raw_top1_correct=related(ranked[0], event, i),
                    selected=selected.name if selected else None,
                    correct=related(selected, event, i) if selected else False,
                    diagnostics=diagnostics if selected else None,
                )
            )
    summary = {}
    for split in ("dev", "test", "hmtest"):
        group = [v for v in trials if v["split"] == split]
        positives = [v for v in group if v["positive_exists"]]
        negatives = [v for v in group if not v["positive_exists"]]
        summary[split] = dict(
            positives=len(positives),
            raw_top1=sum(v["raw_top1_correct"] for v in positives),
            correct_verified=sum(v["correct"] for v in positives),
            no_loop=len(negatives),
            false_loop=sum(
                v["selected"] is not None and not v["correct"] for v in group
            ),
        )
    args.output.write_text(
        json.dumps(dict(summary=summary, trials=trials), indent=2, allow_nan=False)
    )
    print(summary)
