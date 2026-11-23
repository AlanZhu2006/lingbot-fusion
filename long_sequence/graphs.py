"""Replay PIN odometry and accepted PIN loops, then insert paired visual constraints at arrival."""

import argparse
import json
from pathlib import Path
import numpy as np
import gtsam
from poses import matrices

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--variant", default="full")
p.add_argument("--sigma-mult", type=float, default=1.0)
p.add_argument("--single-event-switch", action="store_true")
p.add_argument("--backbone", choices=["pin", "lio"], default="pin")
p.add_argument("--no-pin-loops", action="store_true")
p.add_argument("--dense-pin", action="store_true")
p.add_argument("--laser-check", action="store_true")
p.add_argument(
    "--visual-root", type=Path, help="Timestamped external factors and camera frames"
)
p.add_argument(
    "--arms",
    nargs="+",
    help="Named paired arms in visual.json; pin_graph adds no external factors",
)
p.add_argument("--output", type=Path)
args = p.parse_args()
root = args.root
src = args.visual_root or (root if args.variant == "full" else root / args.variant)
data = np.load(
    root
    / (
        "rate10/pin-fast/trajectory.npz"
        if args.dense_pin
        else "pin-fast/trajectory.npz"
    )
)
events = json.loads((src / "visual.json").read_text())
laser = (
    {e["name"]: e for e in json.loads((root / "lidar_check.json").read_text())}
    if args.laser_check
    else {}
)
odom = data["odom" if args.backbone == "pin" else "lio"]
fast = data["lio"]
if args.dense_pin:
    original = np.loadtxt(root / "fast/poses.txt")
    assert np.allclose(original[:, 0], data["time"], rtol=0, atol=1e-4)
    fast = matrices(original)
sig = gtsam.noiseModel.Diagonal.Sigmas(data["sigmas"])
prior = gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-6))
vis_noise = gtsam.noiseModel.Robust.Create(
    gtsam.noiseModel.mEstimator.Huber.Create(1.345),
    gtsam.noiseModel.Diagonal.Sigmas(
        args.sigma_mult * np.r_[np.full(3, np.deg2rad(3.0)), np.full(3, 0.30)]
    ),
)


def trajectories(method, switch=None):
    by_end = {}
    for (i, j), T in zip(data["loops"], data["loop_trans"]):
        if not args.no_pin_loops:
            by_end.setdefault(j, []).append((i, T, sig))
    if method != "pin_graph":
        for e in events:
            if not e["accepted"]:
                continue
            i, j = e["nodes"][0], e["nodes"][5]
            if args.dense_pin:
                i, j = (
                    np.searchsorted(
                        data["time"], np.asarray(e["times"])[[0, 5]], side="right"
                    )
                    - 1
                )
            wc = np.load(src / "events" / e["name"] / "observations.npz")["poses"]
            arm = (
                ("token" if e["select_token"] else "shared")
                if method == "selective"
                else method
            )
            if switch is not None:
                arm = "token" if e["name"] == switch else "shared"
            observed = e["times"][5]
            if method in ("gicp", "laser_gate"):
                check = laser[e["name"]]
                observed += check["delay_s"][1]
                if method == "laser_gate":
                    arm = "token" if check[args.variant]["select"] else "shared"
                    measurement = e["factors"][arm]
                else:
                    measurement = check["GICP"]
            else:
                measurement = e["factors"][arm]
            z = (
                np.linalg.inv(fast[i])
                @ wc[0]
                @ np.asarray(measurement)
                @ np.linalg.inv(wc[5])
                @ fast[j]
            )
            # Measurements at image time arrive at the first graph node at/after the image.
            arrival = int(np.searchsorted(data["time"], observed))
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


if args.single_event_switch:
    results = {
        e["name"]: trajectories("shared", switch=e["name"])[1]
        for e in events
        if e["accepted"]
    }
    np.savez_compressed(src / "single_switch.npz", **results)
    raise SystemExit(0)

arrays = {}
arms = (
    ["laser_gate", "gicp"]
    if args.laser_check
    else ["pin_graph", "explicit", "shared", "cell8", "token", "selective"]
)
for arm in args.arms or arms:
    arrays[arm + "_online"], arrays[arm] = trajectories(arm)
file = "graphs.npz" if args.sigma_mult == 1 else f"graphs_sigma{args.sigma_mult:g}.npz"
if args.backbone == "lio":
    file = "lio_visual_only.npz" if args.no_pin_loops else "lio_pin_loops.npz"
if args.dense_pin:
    file = "dense_pin_graphs.npz"
if args.laser_check:
    file = (
        f"laser_{args.backbone}_only.npz"
        if args.no_pin_loops
        else f"laser_{args.backbone}.npz"
    )
np.savez_compressed(args.output or (src / file), **arrays)
