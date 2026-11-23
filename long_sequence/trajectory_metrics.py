"""Metric SE(3) trajectory evaluation used by both Oxford protocols."""

import numpy as np
from scipy.spatial.transform import Rotation


def trajectory_metrics(all_poses, mask, truth, dist):
    est = all_poses[mask]
    x = est[:, :3, 3]
    y = truth[:, :3, 3]
    u, _, v = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    d = np.eye(3)
    d[-1, -1] = np.linalg.det(v.T @ u.T)
    rot = v.T @ d @ u.T
    aligned = (x - x.mean(0)) @ rot.T + y.mean(0)
    first = truth[0] @ np.linalg.inv(est[0]) @ est
    errors = np.linalg.norm(first[:, :3, 3] - y, axis=1)

    def rms(a):
        return float(np.mean(np.square(a)) ** 0.5)

    result = dict(
        ate_m=rms(np.linalg.norm(aligned - y, axis=1)),
        first_ate_m=rms(errors),
        end_m=float(errors[-1]),
        end_pct=float(100 * errors[-1] / dist[-1]),
    )
    for lag in (10, 50):
        j = np.searchsorted(dist, dist + lag)
        i = np.flatnonzero(j < len(dist))
        j = j[i]
        if not len(i):
            continue
        rel = np.linalg.inv(np.linalg.inv(truth[i]) @ truth[j]) @ (
            np.linalg.inv(est[i]) @ est[j]
        )
        result[f"rpe{lag}_m"] = rms(np.linalg.norm(rel[:, :3, 3], axis=1))
        result[f"rpe{lag}_deg"] = rms(
            np.rad2deg(Rotation.from_matrix(rel[:, :3, :3]).magnitude())
        )
    return result
