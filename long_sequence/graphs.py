"""Replay PIN odometry and accepted PIN loops, then insert paired visual constraints at arrival."""

import argparse
import json
from pathlib import Path
import numpy as np
import gtsam

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--variant", default="full")
p.add_argument("--sigma-mult", type=float, default=1.0)
args = p.parse_args()
root = args.root
src = root if args.variant == "full" else root / args.variant
data = np.load(root / "pin-fast/trajectory.npz")
events = json.loads((src / "visual.json").read_text())
odom = data["odom"]
fast = data["lio"]
sig = gtsam.noiseModel.Diagonal.Sigmas(data["sigmas"])
prior = gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-6))
vis_noise = gtsam.noiseModel.Robust.Create(
    gtsam.noiseModel.mEstimator.Huber.Create(1.345),
    gtsam.noiseModel.Diagonal.Sigmas(
        args.sigma_mult * np.r_[np.full(3, np.deg2rad(3.0)), np.full(3, 0.30)]
    ),
)


def trajectories(method):
    by_end = {}
    for (i, j), T in zip(data["loops"], data["loop_trans"]):
        by_end.setdefault(j, []).append((i, T, sig))
    if method != "pin_graph":
        for e in events:
            if not e["accepted"]:
                continue
            i, j = e["nodes"][0], e["nodes"][5]
            wc = np.load(src / "events" / e["name"] / "observations.npz")["poses"]
            arm = (
                ("token" if e["select_token"] else "shared")
                if method == "selective"
                else method
            )
            z = (
                np.linalg.inv(fast[i])
                @ wc[0]
                @ np.asarray(e["factors"][arm])
                @ np.linalg.inv(wc[5])
                @ fast[j]
            )
            # Measurements at image time arrive at the first graph node at/after the image.
            arrival = int(np.searchsorted(data["time"], e["times"][5]))
            if arrival < len(odom):
                by_end.setdefault(arrival, []).append((i, j, z, vis_noise))
    isam = gtsam.ISAM2()
    graph = gtsam.NonlinearFactorGraph()
    latest = []
    for j in range(len(odom)):
        new = gtsam.NonlinearFactorGraph()
        vals = gtsam.Values()
        if j:
            motion = np.linalg.inv(odom[j - 1]) @ odom[j]
            init = latest[-1] @ motion
            new.add(gtsam.BetweenFactorPose3(j - 1, j, gtsam.Pose3(motion), sig))
        else:
            init = odom[0]
            new.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(init), prior))
        vals.insert(j, gtsam.Pose3(init))
        for edge in by_end.get(j, []):
            if len(edge) == 3:
                i, z, noise = edge
                k = j
            else:
                i, k, z, noise = edge
            new.add(gtsam.BetweenFactorPose3(int(i), int(k), gtsam.Pose3(z), noise))
        for k in range(new.size()):
            graph.add(new.at(k))
        isam.update(new, vals)
        if j in by_end:
            isam.update()
        latest.append(isam.calculateEstimatePose3(j).matrix())
    lm = gtsam.LevenbergMarquardtOptimizer(graph, isam.calculateEstimate()).optimize()
    return np.stack(latest), np.stack(
        [lm.atPose3(j).matrix() for j in range(len(odom))]
    )


arrays = {}
for arm in ["pin_graph", "explicit", "shared", "cell8", "token", "selective"]:
    arrays[arm + "_online"], arrays[arm] = trajectories(arm)
file = "graphs.npz" if args.sigma_mult == 1 else f"graphs_sigma{args.sigma_mult:g}.npz"
np.savez_compressed(src / file, **arrays)
