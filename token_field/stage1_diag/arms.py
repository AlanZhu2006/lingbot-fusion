"""One intervention per process. Only D1-b loads ground truth before scoring."""
import argparse
import numpy as np
from . import event_graph_map as eg
from . import replay
from .assets import OUT, CFG
from .field import firing_rows, firing_geometry
from .run_stage1 import cases, label, run


def gravity_force_at_start():
    from token_field.stage0_implicit.oq01_io import (
        OQ01SpinReader, interp_se3, load_oq01_gt_lidar, load_oq01_calib,
    )
    reader = OQ01SpinReader()
    start = reader.index[0, 0]
    reader.close()
    rig = load_oq01_calib()
    t, poses = load_oq01_gt_lidar(T_bl=rig["T_bl"])
    assert t[0] <= start <= t[-1]
    world_lidar = interp_se3(t, poses, [start])[0]
    world_imu = world_lidar @ rig["T_li"]
    return world_imu[:3, :3].T @ np.array([0., 0., CFG.gravity])


class GroundTruthGravity(eg.EventGraphMAP):
    def __init__(self, T_ci, field, force_prior):
        super().__init__(T_ci, field, gravity_force_at_start())


class BugCCells(eg.LaserFactor):
    """v1 within-cell inverse square root, on v2 nonlinear world-map matches."""
    def transform(self, rows):
        if len(rows) == 0:
            return rows
        means = np.column_stack([
            np.bincount(self.group, weights=col) / self.count for col in rows.T
        ])[self.group]
        return (rows - means) / CFG.range_sd_m + means / self.mean_sd[:, None]

    def rows(self, a, b):
        rows, self.association = firing_rows(self.prior, a, b, self.u, self.q, self.lever)
        _, g, centers, _, _ = self.association
        from token_field.stage0_implicit.scalar_field import _pack
        _, self.group, self.count = np.unique(
            _pack(np.floor(centers[g] / self.prior.h).astype(np.int64)),
            return_inverse=True, return_counts=True)
        precision = self.prior.eval_value_and_grad(centers)[3]
        self.mean_sd = np.sqrt(CFG.range_sd_m**2 + self.count[self.group] *
                               (self.prior.h**2 / 12 + 1 / precision[g]))
        rows = self.transform(rows)
        return eg.student(rows[:, -1], [eg.blocks(a, rows[:, :6]),
                                        eg.blocks(b, rows[:, 6:12])], False)

    def cost_at(self, X):
        a, b = (X[k] for k in self.keys)
        ix, g, centers, normals, _ = self.association
        y, _ = firing_geometry(a, b, self.u[ix], self.q[ix], self.lever)
        r = self.transform(np.sum(normals[g] * (y - centers[g]), axis=1)[:, None])
        return float((CFG.nu + 1) * np.log1p(r*r / CFG.nu).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["D1-a", "D1-b", "D1-c", "D1-d", "D2"])
    parser.add_argument("case", choices=[label(c) for c in cases()])
    args = parser.parse_args()
    case = next(c for c in cases() if label(c) == args.case)
    if args.arm.startswith("D1"):
        assert case in [("oq01", 1, r, False) for r in (64, 8)]
    if args.arm == "D1-b":
        replay.EventGraphMAP = GroundTruthGravity
    elif args.arm == "D1-c":
        eg.LaserFactor = BugCCells
    elif args.arm == "D1-d":
        replay.noise = lambda name: np.array([0.005, 0.05, 0.0001, 0.001])
    elif args.arm == "D2":
        from .vce_graph import install
        install(args.case)
    run(case, OUT / args.arm)


if __name__ == "__main__":
    main()
