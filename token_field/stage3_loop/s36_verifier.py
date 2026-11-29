"""Operator 3 v1-candidate verifier. The S3-5 radial point-pose control."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar_corr"))
import numpy as np
from scipy.special import ndtri
from dev_common import guard
from s35_kernel import Grid, terms


def radial_sigma(prior_first_return_innovations):
    """Apply the S3-5 zero-centered scale to eligible prior first crossings."""
    residuals = np.asarray(prior_first_return_innovations, dtype=float)
    if residuals.size == 0 or not np.isfinite(residuals).all():
        raise ValueError("The prior first-crossing pool must contain finite measurements")
    return float(np.median(np.abs(residuals)) / ndtri(.75))


def accepted(log_bf):
    """A missing score is undefined. Only strictly positive log odds insert a loop."""
    if log_bf is None:
        return False
    if not np.isfinite(log_bf):
        raise ValueError("The point-pose log BF must be finite")
    return bool(log_bf > 0.)


def verify(field, old_from_query, rays, sigma_rho):
    """Original fixed PnP pose in the field chart and all archived query rays."""
    guard()
    if not np.isfinite(sigma_rho) or sigma_rho <= 0:
        raise ValueError("The causal radial scale must be positive and finite")
    origins, directions, ranges, _ = rays
    grid = Grid(field, old_from_query, origins)
    try:
        rotation = old_from_query[:3, :3]
        o = origins @ rotation.T + old_from_query[:3, 3]
        d = directions @ rotation.T
        pred, free = grid.cast(o, d, ranges)
        log_bf = float(terms(pred, free, ranges, sigma_rho).sum())
        return log_bf, accepted(log_bf)
    finally:
        grid.close()
