"""Gaussian odometry and Student-t loop costs for the archived SE(3) solvers."""
from functools import partial
from types import FunctionType
import numpy as np
from token_field.oq02 import multigraph
from token_field.stage3_loop import s32_pgo


def mixed_cost(error, covariance, *, odometry_count):
    """Twice the state-dependent NLL, and its IRLS weight on each squared norm."""
    if not 0 <= odometry_count <= len(error):
        raise ValueError("Invalid odometry edge count")
    residual = np.linalg.solve(np.linalg.cholesky(covariance), error[..., None])[..., 0]
    squared = np.sum(residual * residual, axis=1)
    loops = squared[odometry_count:]
    nu = s32_pgo.NU
    objective = squared[:odometry_count].sum() + (nu + 6) * np.log1p(loops / nu).sum()
    weights = np.ones(len(error))
    weights[odometry_count:] = (nu + 6) / (nu + loops)
    return float(objective), weights


def with_cost(solver, odometry_count, *, chain=False):
    """Bind the cost in a private namespace, keeping the exact frozen solver bytecode.

    Both archived optimizers resolve the cost at module scope. A private binding
    applies it in the normal equations, line search and final readout without
    mutating the archived module or another concurrent solve.
    """
    namespace = dict(solver.__globals__, cost=partial(mixed_cost, odometry_count=odometry_count))
    if chain:
        namespace["step"] = FunctionType(s32_pgo.step.__code__, namespace)
    return FunctionType(solver.__code__, namespace, solver.__name__)


def multi(initial, source, target, offsets, measurement, covariance, odometry_count, gaussian):
    solver = with_cost(multigraph.solve, odometry_count) if gaussian else multigraph.solve
    return solver(initial, source, target, offsets, measurement, covariance)


def single(initial, measurement, covariance, old, gaussian):
    solver = with_cost(s32_pgo.solve, len(measurement)-1, chain=True) if gaussian else s32_pgo.solve
    return solver(initial, measurement, covariance, old)
