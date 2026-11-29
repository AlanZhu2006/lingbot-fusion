import json
import unittest
import numpy as np
from .vce import OnlineVariance, redundancy
from .assets import OUT


class TestVCE(unittest.TestCase):
    def test_planted(self):
        rng = np.random.default_rng(20261128)
        truth = np.array([1., 25., 0.25])
        groups = np.repeat(np.arange(3), 10)
        v = OnlineVariance(3)
        for _ in range(3000):
            X = rng.normal(size=(30, 4))
            y = X @ rng.normal(size=4) + np.sqrt(truth[groups]) * rng.normal(size=30)
            used = v.scale.copy()
            W = 1 / np.sqrt(used[groups])
            A, b = W[:, None] * X, W*y
            r = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
            v.observe(A, r, groups, used)
        np.testing.assert_allclose(v.scale, truth, rtol=0.1, atol=0)
        (OUT / "vce_unit_test.json").write_text(json.dumps(dict(
            seed=20261128, windows=3000, rows_per_window=30, planted=truth.tolist(),
            recovered=v.scale.tolist(), relative_error=(v.scale / truth - 1).tolist(),
        ), indent=2)+"\n")

    def test_hat(self):
        rng = np.random.default_rng(443)
        A = rng.normal(size=(50, 12))
        groups = np.tile([-1, 0, 1, 2, 3], 10)
        H = A @ np.linalg.pinv(A)
        expect = np.array([np.diag(np.eye(50)-H)[groups == i].sum() for i in range(4)])
        np.testing.assert_allclose(redundancy(A, groups, 4), expect)
        np.testing.assert_array_equal(redundancy(np.eye(5), groups[:5], 4), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
