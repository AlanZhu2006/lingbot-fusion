"""Scoring-only comparison with the specified Track B 1/count whitening control."""

from unittest.mock import patch

import numpy as np
from . import event_graph_map
from .assets import CFG, OUT
from .event_graph_map import LaserFactor, blocks
from .field import firing_geometry, firing_rows
from .replay import replay
from .run_stage1 import truth, write


class TrackBWhitening(LaserFactor):
    """Track B assigns each firing its own Student-t cost scaled by 1/count."""

    def rows(self, a, b):
        points, self.association = firing_rows(
            self.prior, a, b, self.u, self.q, self.lever
        )
        group = self.association[1]
        self.occupancy = np.bincount(group)[group]
        residual = points[:, -1] / CFG.range_sd_m
        multiplier = np.sqrt((CFG.nu + 1) / ((CFG.nu + residual**2) * self.occupancy))
        weight = multiplier[:, None] / CFG.range_sd_m
        return (
            multiplier * residual,
            [weight * blocks(a, points[:, :6]), weight * blocks(b, points[:, 6:12])],
            self.cost(residual),
        )

    def cost(self, residual):
        return float(
            (CFG.nu + 1) * np.sum(np.log1p(residual**2 / CFG.nu) / self.occupancy)
        )

    def cost_at(self, X):
        a, b = (X[k] for k in self.keys)
        ix, group, centers, normals, _ = self.association
        y, _ = firing_geometry(a, b, self.u[ix], self.q[ix], self.lever)
        residual = (
            np.sum(normals[group] * (y - centers[group]), axis=1) / CFG.range_sd_m
        )
        return self.cost(residual)


def compare():
    ground, _ = truth("oq01")
    ground = np.linalg.inv(ground[0]) @ ground
    indices = [10, 25, 30, 35, 40, 45, 50, 53]
    result = {}
    for rings in (64, 8):
        with patch.object(event_graph_map, "LaserFactor", TrackBWhitening):
            legacy, _ = replay("oq01", 1, rings, limit=54)
        with np.load(OUT / f"oq01_A1_{rings}r.npz") as actual:
            result[str(rings)] = {
                name: np.linalg.norm(
                    (z["live"][indices] - ground[indices])[:, :3, 3], axis=1
                ).tolist()
                for name, z in [("cell_mean", actual), ("track_b_weighting", legacy)]
            }
    result = dict(
        camera_indices=indices,
        first_camera_chart_position_error_m=result,
        comparison="Only the LiDAR row statistic varies. Same geometry, initialization and calibrated IMU. Production uses the cell mean in every replay.",
    )
    write(OUT / "cell_weighting_diagnostic.json", result)
    return result


def compare_prefix():
    """Relinearize the whole active lag at every spin on the first turn."""
    from .event_graph_map import EventGraphMAP

    with patch.object(EventGraphMAP, "cache_camera_prefix", lambda graph, spins: None):
        full, _ = replay("oq01", 1, 64, limit=54)
    ground, _ = truth("oq01")
    ground = np.linalg.inv(ground[0]) @ ground
    with np.load(OUT / "oq01_A1_64r.npz") as cached:
        result = {
            str(i): {
                label: float(np.linalg.norm((z["live"][i] - ground[i])[:3, 3]))
                for label, z in [("full_window", full), ("cached", cached)]
            }
            for i in (10, 25, 30, 35, 40, 45, 50, 53)
        }
    write(OUT / "prefix_solver_diagnostic.json", result)
    return result


if __name__ == "__main__":
    print(compare())
    print(compare_prefix())
