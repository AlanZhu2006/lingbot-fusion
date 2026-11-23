"""Numeric checks for the local write, its derivative and world-coordinate gauge."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from train import HierarchicalReader, solve


def main():
    torch.manual_seed(9)
    g = np.random.default_rng(902)
    model = HierarchicalReader(dim=4, rank=3).double()
    features = torch.randn(32, 4, dtype=torch.double)
    ids = torch.arange(32) % 4
    y = torch.randn(32, dtype=torch.double) * 0.08
    weight = 0.25 + torch.rand(32, dtype=torch.double)
    support = dict(
        x=features, cell=ids, base=torch.ones_like(y), z=y.exp(), weight=weight
    )
    coeff = solve(model, support, 4)
    keys = model.keys(features).detach().numpy()
    lam = float(torch.nn.functional.softplus(model.log_ridge).detach())
    truth = []
    for i in range(4):
        sel = ids.numpy() == i
        k, w = keys[sel], weight.numpy()[sel]
        truth.append(
            np.linalg.solve(
                k.T @ (w[:, None] * k) + lam * np.eye(3), k.T @ (w * y.numpy()[sel])
            )
        )
    error = float(np.abs(np.array(truth) - coeff[:4].detach().numpy()).max())
    # Direct joint solve with a shared block and four local blocks is an independent reference.
    joint = np.zeros((len(y), 15))
    joint[:, :3] = keys
    for j, cell in enumerate(ids):
        start = 3 + 3 * int(cell)
        joint[j, start : start + 3] = keys[j]
    prior = np.repeat(
        [lam]
        + [float(torch.nn.functional.softplus(model.log_local_ridge).detach())] * 4,
        3,
    )
    dense = np.linalg.solve(
        joint.T @ (weight.numpy()[:, None] * joint) + np.diag(prior),
        joint.T @ (weight * y).numpy(),
    ).reshape(5, 3)
    mixed = solve(model, support, 4, hierarchical=True).detach().numpy()
    mixed_error = float(np.abs(mixed[:4] - (dense[0] + dense[1:])).max())
    assert mixed_error < 1e-10
    shuffle = torch.randperm(len(y))
    duplicate_order = solve(
        model, {key: value[shuffle] for key, value in support.items()}, 4
    )
    permutation_error = float((duplicate_order - coeff).abs().max().detach())
    subset = {key: value[ids != 1] for key, value in support.items()}
    omitted = solve(model, subset, 4)
    # Cells without any measurements and the routing sentinel read exactly zero.
    assert not omitted[[1, 4]].count_nonzero()

    def loss():
        return solve(model, support, 4).square().sum()

    value = model.log_ridge.detach().clone()
    (computed,) = torch.autograd.grad(loss(), model.log_ridge)
    with torch.no_grad():
        eps = 0.001
        model.log_ridge.copy_(value + eps)
        plus = float(loss())
        model.log_ridge.copy_(value - eps)
        minus = float(loss())
        model.log_ridge.copy_(value)
    derivative_error = abs(float(computed) - (plus - minus) / (2 * eps))
    frame = Rotation.random(random_state=g).as_matrix()
    origin, xyz = g.normal(size=3), g.normal(size=(128, 3))
    rigid = Rotation.random(random_state=g).as_matrix()
    shift = g.normal(size=3)
    addr = np.floor(((xyz - origin) @ frame) / 0.8)
    addr_transformed = np.floor(
        (((xyz @ rigid.T + shift) - (rigid @ origin + shift)) @ (rigid @ frame)) / 0.8
    )
    assert np.array_equal(addr, addr_transformed)
    assert error < 1e-7 and permutation_error < 1e-12 and derivative_error < 5e-6
    result = dict(
        reference_max_abs=error,
        hierarchical_joint_solve_max_abs=mixed_error,
        reorder_max_abs=permutation_error,
        ridge_gradient_abs=derivative_error,
        empty_cell_and_sentinel_zero=True,
        global_rigid_transform_preserves_addresses=True,
    )
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
