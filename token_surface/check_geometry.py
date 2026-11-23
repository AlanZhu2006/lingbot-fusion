"""Check transform direction and 6-DoF observability independently of Oxford data."""

from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import world  # noqa: E402
from registration import move, Pairs  # noqa: E402


def run():
    rng = np.random.default_rng(2401)
    x = np.array([0.02, -0.03, 0.015, 0.10, -0.04, 0.05])
    T = move(x)
    cur = rng.normal(size=(120, 3))
    cur[:, 2] = rng.uniform(2, 8, len(cur))
    old = world(cur, T)
    K = np.array([[168, 0, 167.5], [0, 168, 125.5], [0, 0, 1.0]])
    pp = cur @ K.T
    uv = pp[:, :2] / pp[:, 2:]
    n = rng.normal(size=cur.shape)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    both = Pairs([(old, uv)], [(cur, old, n)])

    def r(p):
        return np.concatenate(both.residuals(p, K))

    assert np.max(abs(r(x))) < 1e-9
    estimate = least_squares(r, np.zeros(6))
    assert np.max(abs(estimate.x - x)) < 1e-8
    assert np.linalg.matrix_rank(estimate.jac) == 6
    flat = Pairs([], [(cur, old, np.tile([0, 0, 1.0], (len(cur), 1)))])
    laser = least_squares(lambda p: flat.residuals(p, K)[1], np.zeros(6), max_nfev=1)
    assert np.linalg.matrix_rank(laser.jac, tol=1e-5) <= 3
    print("Known SE(3) recovered; single-plane LiDAR system is rank deficient.")


if __name__ == "__main__":
    run()
