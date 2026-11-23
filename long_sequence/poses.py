import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def matrices(tum):
    out = np.tile(np.eye(4), (len(tum), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(tum[:, 4:8]).as_matrix()
    out[:, :3, 3] = tum[:, 1:4]
    return out


def interpolate(times, poses, query):
    q = np.asarray(query)
    if np.any(q < times[0]) or np.any(q > times[-1]):
        raise ValueError("Pose query outside sensor timestamps")
    out = np.tile(np.eye(4), (len(q), 1, 1))
    out[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(q).as_matrix()
    out[:, :3, 3] = np.stack(
        [np.interp(q, times, poses[:, i, 3]) for i in range(3)], axis=1
    )
    return out
