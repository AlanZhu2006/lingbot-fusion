"""Optical-center relative pose, local first-return tangent and centered LiDAR rows."""

import numpy as np
from scipy.linalg import solve_triangular
from .preintegration import log, jlog, skew


def camera(i, T_ic):
    T = np.eye(4)
    T[:3, :3] = i.R @ T_ic[:3, :3]
    T[:3, 3] = i.p + i.R @ T_ic[:3, 3]
    return T


def relative_pose(i, j, eta, T_ic, measurement):
    C, l = T_ic[:3, :3], T_ic[:3, 3]
    U = i.R.T @ j.R
    a = i.R.T @ (j.p - i.p) + U @ l
    d = C.T @ (a - l)
    V = C.T @ U @ C
    w = log(measurement[:3, :3].T @ V)
    s = np.exp(-eta)
    A, B = np.zeros((6, 6)), np.zeros((6, 6))
    A[:3, :3], B[:3, :3] = -jlog(w) @ C.T @ U.T, jlog(w) @ C.T
    A[3:, :3], B[3:, :3] = s * C.T @ skew(a), -s * C.T @ U @ skew(l)
    A[3:, 3:], B[3:, 3:] = -s * C.T @ i.R.T, s * C.T @ i.R.T
    return np.r_[w, s * d - measurement[:3, 3]], A, B, np.r_[np.zeros(3), -s * d]


def robust(r, nu=4, dimension=1):
    return np.sqrt((nu + dimension) / (nu + np.square(r)))


def pixels(depth, K, nx, ny):
    h, w = depth.shape
    x, y = np.meshgrid(
        ((np.arange(nx) + 0.5) * w / nx).astype(int),
        ((np.arange(ny) + 0.5) * h / ny).astype(int),
    )
    x, y = x.ravel(), y.ravel()
    b = np.linalg.solve(K, np.stack([x, y, np.ones(len(x))])).T
    norm = np.linalg.norm(b, axis=1)
    return b / norm[:, None], norm, x, y


def depth_tangent(i, T_ic, ray, rho, normal, axial, bnorm, eta):
    """Implicit derivative on the visible front-facing branch at the true root.
    Singular multiple roots have no differentiable inverse. Only simple entry
    roots carry a range observation. Projected field variance grows at grazing.
    """
    C, l = T_ic[:3, :3], T_ic[:3, 3]
    direction = ray @ C.T
    local = l + rho[:, None] * direction
    normal_i = normal @ i.R
    slope = np.sum(normal_i * direction, axis=1)
    nr = normal / (rho * slope)[:, None]
    J = np.column_stack([-np.cross(local, nr @ i.R), -nr])
    r = np.log(rho) - np.log(bnorm) - np.log(axial) - eta
    return r, J, -np.ones(len(rho)), slope


def surface(i, local, center, normal):
    y = local @ i.R.T + i.p
    return np.sum(normal * (y - center), axis=1), np.column_stack(
        [np.cross(local, normal @ i.R), normal]
    )


def whiten(L, r, *blocks):
    W = solve_triangular(L, np.eye(len(L)), lower=True)
    r = W @ r
    weight = robust(np.linalg.norm(r), dimension=len(r))
    return (weight * r, *(weight * W @ b for b in blocks))
