"""Synthetic numerical checks of the per-spin common-mode factor."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round2
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from token_field.stage1_diag import event_graph_map as graph
from token_field.stage1_diag.assets import CFG
from token_field.stage1_diag.preintegration import Node
import spin_common_mode as spin
from spin_common_mode import SpinLaser, SpinTwist


class SyntheticField:
    """Each occupied cell has a measured centroid, normal and precision."""
    h = 0.2

    def snapshot(self):
        return self

    def centers(self, queries):
        return queries + [0.017, -0.012, 0.022], np.ones(len(queries), dtype=bool)

    def eval_value_and_grad(self, centers):
        x, y, z = centers.T
        gradients = np.column_stack([np.sin(2*x-y), np.cos(3*y+z), np.sin(x+4*z)])
        return (np.zeros(len(x)), gradients, np.ones(len(x), dtype=bool),
                3 + 0.5*np.cos(x-y+z))


def transform(x, q):
    """Generic matrix exponential, independent of the production SE(3) code."""
    a, b, c = x[:3]
    generator = np.zeros((4, 4))
    generator[:3, :3] = [[0, -c, b], [c, 0, -a], [-b, a, 0]]
    generator[:3, 3] = x[3:]
    T = expm(generator)
    return q @ T[:3, :3].T + T[:3, 3]


def poses_at(a, b, u):
    rotvec = Rotation.from_matrix(a.R.T @ b.R).as_rotvec()
    R = a.R @ Rotation.from_rotvec(u[:, None]*rotvec).as_matrix()
    p = (1-u[:, None])*a.p + u[:, None]*b.p
    return R, p


def fixture(a, b, cm, seed):
    rng = np.random.default_rng(seed)
    cells = rng.choice(25**3, size=13, replace=False)
    cells = np.stack(np.unravel_index(cells, (25, 25, 25)), axis=1) - [7, 12, 12]
    counts = 2 + np.arange(len(cells)) % 3
    world = 0.2*(np.repeat(cells, counts, axis=0) + 0.5)
    world += rng.uniform(-0.060, 0.060, size=world.shape)
    u = rng.uniform(0.01, 0.99, size=len(world))
    R, p = poses_at(a, b, u)
    nominal = transform(-cm.x, np.einsum("ni,nij->nj", world-p, R))
    first = np.cumsum(counts) - counts
    return u, nominal, first


def residual(f, X):
    a, b, cm = (X[k] for k in f.keys)
    ix, groups, centers, normals, scale = f.association
    R, p = poses_at(a, b, f.u[ix])
    q = transform(cm.x, f.q[ix])
    world = (R @ q[:, :, None])[:, :, 0] + p
    distances = np.sum(normals[groups]*(world - centers[groups]), axis=1)
    aggregate = np.zeros(len(scale))
    np.add.at(aggregate, groups, distances)
    return aggregate * scale / f.sd


def maxabs(values):
    return float(np.max(np.abs(values)))


def check_linearization(f, X, expected_cells):
    r, jac, cost = f.evaluate(X)
    assert len(r) == expected_cells and len(f.association[0]) == len(f.q)
    base = residual(f, X)
    weights = np.sqrt((CFG.nu + 1) / (CFG.nu + base**2))
    errors = dict(residual=maxabs(r - weights*base),
                  cost=abs(cost - float((CFG.nu+1)*np.log1p(base**2 / CFG.nu).sum())),
                  trial_cost=abs(cost - f.cost_at(X)))
    fd_step = 1e-6
    by_block = {}
    for key, analytic in zip(f.keys, jac):
        columns, cost_columns = [], []
        for d in fd_step*np.eye(X[key].dim):
            plus = {**X, key: X[key].plus(d)}
            minus = {**X, key: X[key].plus(-d)}
            columns.append(weights*(residual(f, plus)-residual(f, minus))/(2*fd_step))
            cost_columns.append((f.cost_at(plus)-f.cost_at(minus))/(2*fd_step))
        by_block[key] = dict(columns=X[key].dim,
                             max_abs_jacobian=maxabs(np.array(columns).T-analytic),
                             max_abs_cost_gradient=maxabs(cost_columns-2*analytic.T@r))
    assert max(errors.values()) < 2e-10, errors
    assert all(m["max_abs_jacobian"] < 2e-7 and m["max_abs_cost_gradient"] < 2e-6
               for m in by_block.values()), by_block
    return dict(points=len(f.q), cells=len(r), fd_step=fd_step, **errors, blocks=by_block)


def check_zero(f, X, field):
    a, b, _ = f.keys
    X = {**X, "cm": SpinTwist(np.zeros(6))}
    d2 = graph.LaserFactor((a, b), field, f.u, f.q, f.lever)
    d2.sd = f.sd
    r, J, cost = d2.evaluate(X)
    rs, Js, cs = f.evaluate(X)
    matches = all(np.array_equal(x, y) for x, y in zip(f.association, d2.association))
    errors = dict(residual=maxabs(rs-r), endpoint_a=maxabs(Js[0]-J[0]),
                  endpoint_b=maxabs(Js[1]-J[1]), cost=abs(cs-cost),
                  cost_at=abs(f.cost_at(X)-d2.cost_at(X)))
    assert matches and max(errors.values()) < 2e-12, (matches, errors)
    return dict(cells=len(r), identical_associations=matches, max_abs_difference=errors)


def check_schur(factors, X):
    keys = ["a", "b", "c", "cm"]
    prior = spin.SpinPrior("cm")
    nominal = np.repeat([np.deg2rad(0.1), 0.01], 3)
    assert np.array_equal(spin.NOMINAL_SD, nominal)
    assert prior.sd == 1.0
    prior.sd = 1.52
    sd = nominal * prior.sd
    r, jac, cost = prior.evaluate(X)
    prior_error = max(maxabs(r-X["cm"].x/sd), maxabs(jac[0]-np.diag(1/sd)))
    assert prior_error < 1e-12 and abs(cost - r@r) < 1e-12
    M, tags = spin.tagged_design([*factors, prior], keys, X)
    assert np.all(tags[:-6] == 2) and np.array_equal(tags[-6:], [4]*6)
    n = sum(X[k].dim for k in keys[:-1])
    pose_and_rhs = [*range(n), M.shape[1]-1]
    A = M[:, pose_and_rhs]
    B = M[:, n:n+6]
    cross = A.T @ B
    reduced = A.T@A - cross@np.linalg.solve(B.T@B, cross.T)

    sensor_B = B[:-6]
    sensor_A = A[:-6].copy()
    # For a zero-mean absolute twist, the nominal linearization offset is -x.
    sensor_A[:, -1] -= sensor_B @ X["cm"].x
    C = np.eye(len(sensor_B)) + (sensor_B * sd**2) @ sensor_B.T
    dense = sensor_A.T @ np.linalg.solve(C, sensor_A)
    n1 = len(factors[0].association[2])
    coupling = maxabs(C[:n1, n1:])
    relative = np.linalg.norm(reduced-dense) / np.linalg.norm(dense)
    assert np.linalg.matrix_rank(sensor_B) == 6 and coupling > 1e-6 and relative < 1e-11
    return dict(sensor_rows=[n1, len(sensor_B)-n1], shared_prior_rows=6,
                prior_sd_multiplier=prior.sd, nominal_prior_sd=nominal.tolist(),
                max_abs_prior_row_error=prior_error, shared_jacobian_rank=6,
                lidar_vce_rows=int(sum(tags == 2)), spin_vce_rows=int(sum(tags == 4)),
                max_abs_between_interval_covariance=coupling,
                max_abs_augmented_normal_difference=maxabs(reduced-dense),
                relative_frobenius_error=float(relative))


def check_map_geometry(factor, X):
    # Exercise the installed insertion hook using only the state it reads.
    fake = SimpleNamespace(current=("lidar_cm", 2), count={"lidar_cm_fusion_pieces": 0})
    fake.X = {fake.current: X["cm"]}
    a, b = (X[k] for k in factor.keys[:2])
    R, p = poses_at(a, b, factor.u)
    expected_y = (R @ transform(X["cm"].x, factor.q)[:, :, None])[:, :, 0] + p
    expected_o = R @ transform(X["cm"].x, factor.lever) + p
    with patch.object(spin.replay, "SpinSource", spin.replay.SpinSource), \
            patch.object(spin.replay, "firing_geometry", spin.replay.firing_geometry), \
            patch.object(spin, "SpinGraph", return_value=fake):
        spin.install()()
        y, origin = spin.replay.firing_geometry(a, b, factor.u, factor.q, factor.lever)
    errors = dict(world_return=maxabs(expected_y-y), world_origin=maxabs(expected_o-origin))
    assert max(errors.values()) < 1e-12 and fake.count["lidar_cm_fusion_pieces"] == 1
    return errors


def main():
    cm = SpinTwist(np.array([0.19, -0.13, 0.07, 0.24, 0.11, -0.18]))
    X = {}
    for key, angle, position in (
        ("a", [0.12, -0.24, 0.05], [0.35, -0.16, 0.21]),
        ("b", [-0.04, 0.28, 0.16], [0.91, 0.14, -0.19]),
        ("c", [0.32, -0.07, 0.19], [0.58, 0.53, 0.14]),
    ):
        X[key] = Node(Rotation.from_rotvec(angle).as_matrix(), np.r_[position, np.zeros(9)])
    X["cm"] = cm
    field = SyntheticField()
    lever = np.array([0.12, -0.04, 0.21])
    factors = []
    for a, b, seed in (("a", "b", 8301), ("b", "c", 6423)):
        u, q, first = fixture(X[a], X[b], cm, seed)
        f = SpinLaser((a, b, "cm"), field, u, q, lever)
        f.sd = 1.37
        factors.append(f)
        if a == "a":
            single = SpinLaser(f.keys, field, u[first], q[first], lever)
            single.sd = f.sd

    result = dict(synthetic_only=True, executable=sys.executable, numpy=np.__version__)
    result["independent_exponential"] = maxabs(cm.transform(single.q) - transform(cm.x, single.q))
    assert result["independent_exponential"] < 1e-12
    result["singleton_cells"] = check_linearization(single, X, 13)
    result["multi_return_cells"] = check_linearization(factors[0], X, 13)
    result["zero_twist_d2"] = check_zero(factors[0], X, field)
    result["schur_vs_dense"] = check_schur(factors, X)
    result["fusion_geometry"] = check_map_geometry(factors[0], X)
    result["passed"] = True
    report = round2.OUT / "round3/cm_verification.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report.read_text(), end="")


if __name__ == "__main__":
    main()
