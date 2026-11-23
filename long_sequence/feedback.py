"""Deliver timestamped visual constraints to the running, unmodified PIN tracking/mapping algorithms."""

import json
import numpy as np
import torch
import gtsam


class Feedback:
    def __init__(self, root, arm, variant, times, lidar):
        self.deliveries = {}
        self.log = []
        if arm == "repeat":
            return
        source = root if variant == "full" else root / variant
        for event in json.loads((source / "visual.json").read_text()):
            if not event["accepted"]:
                continue
            i, j = event["nodes"][0], event["nodes"][5]
            arrival = int(np.searchsorted(times, event["times"][5]))
            if arrival >= len(times):
                continue
            method = (
                ("token" if event["select_token"] else "shared")
                if arm == "selective"
                else arm
            )
            c = np.load(source / "events" / event["name"] / "observations.npz")["poses"]
            factor = (
                np.linalg.inv(lidar[i])
                @ c[0]
                @ np.array(event["factors"][method])
                @ np.linalg.inv(c[5])
                @ lidar[j]
            )
            self.deliveries.setdefault(arrival, []).append(
                (i, j, factor, event["name"])
            )
        self.noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(1.345),
            gtsam.noiseModel.Diagonal.Sigmas(
                np.r_[np.full(3, np.deg2rad(3.0)), np.full(3, 0.3)]
            ),
        )

    def apply(self, frame, graph, dataset, neural_points, mapper, config):
        if frame not in self.deliveries:
            return
        for i, j, factor, name in self.deliveries[frame]:
            graph.graph_factors.add(
                gtsam.BetweenFactorPose3(
                    gtsam.symbol("x", i),
                    gtsam.symbol("x", j),
                    gtsam.Pose3(factor),
                    self.noise,
                )
            )
            self.log.append(dict(event=name, arrival=frame, start=i, end=j))
        graph.init_poses = dataset.pgo_poses[: frame + 1]
        graph.optimize_pose_graph()
        delta = torch.as_tensor(
            graph.get_pose_diff(), dtype=config.dtype, device=config.device
        )
        dataset.cur_pose_torch = torch.as_tensor(
            graph.cur_pose, dtype=config.dtype, device=config.device
        )
        neural_points.adjust_map(delta)
        neural_points.recreate_hash(
            dataset.cur_pose_torch[:3, 3],
            None,
            not config.pgo_merge_map,
            config.rehash_with_time,
            frame,
        )
        mapper.transform_data_pool(delta)
        dataset.update_poses_after_pgo(graph.pgo_poses)
