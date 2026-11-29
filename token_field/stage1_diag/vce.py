"""Cumulative absolute variance ratios in nominal covariance units."""
import numpy as np
from scipy.linalg import qr
from scipy.optimize import linear_sum_assignment

GROUPS = ("imu_kin", "imu_bias", "lidar", "vis")


def structural_rank_at_most(matrix, bound):
    # Exact bipartite matching on the nonzero pattern. Dense assignment avoids
    # a stall in the installed scipy.sparse.csgraph matcher on OQ01's 0r lag.
    present = matrix != 0
    present = present[np.any(present, axis=1)][:, np.any(present, axis=0)]
    if min(present.shape) <= bound:
        return True
    i, j = linear_sum_assignment(present, maximize=True)
    return np.count_nonzero(present[i, j]) <= bound


def redundancy(A, groups, count):
    """Group traces of the orthogonal residual projector.

    Within-group orthogonal compression preserves each trace. Each discarded
    zero design row contributes one whole residual degree of freedom. Taking
    squared norms in the orthogonal complement avoids subtracting two nearly
    equal numbers for nearly interpolated IMU observations.
    """
    n = A.shape[1]
    result = np.zeros(count)
    compressed, tags = [], []
    for g in np.unique(groups):
        sub = A[groups == g]
        cols = np.flatnonzero(np.any(sub != 0, axis=0))
        block = sub[:, cols]
        if len(sub) > len(cols):
            block = np.linalg.qr(block, mode="r")
        if g >= 0:
            result[g] = len(sub) - len(block)
        m = np.zeros((len(block), n))
        m[:, cols] = block
        compressed.append(m)
        tags.extend([g] * len(m))
    M = np.vstack(compressed)
    tags = np.asarray(tags)
    # The anchored v2 solve has full column rank. A square design interpolates.
    if len(M) == n:
        return result
    if len(M) < n:
        raise ArithmeticError("unanchored design")
    norm = np.linalg.norm(M, axis=0)
    Q, _, _ = qr(M / norm, mode="full", pivoting=True, check_finite=False)
    perp = Q[:, n:]
    for g in np.unique(tags[tags >= 0]):
        mask = tags == g
        # For full column rank, rank(other) <= n - #group proves that the
        # compressed group lies exactly in the fit space (e.g. terminal bias).
        # Structural rank is an upper bound, computed without an epsilon.
        if mask.sum() <= n and structural_rank_at_most(M[~mask], n - mask.sum()):
            continue
        result[g] += np.sum(perp[mask] ** 2)
    return result


class OnlineVariance:
    def __init__(self, count=len(GROUPS)):
        self.scale = np.ones(count)
        self.energy = np.zeros(count)
        self.dof = np.zeros(count)

    def observe(self, A, r, groups, used):
        red = redundancy(A, groups, len(used))
        energy = np.array([r[groups == i] @ r[groups == i] for i in range(len(used))])
        # r and A are whitened under current s, including the current IRLS
        # weight. Multiplying energy by s restores the absolute nominal units.
        self.energy += used * energy
        self.dof += red
        self.scale = np.divide(self.energy, self.dof, out=np.ones_like(used),
                               where=self.dof != 0)
        return self.scale
