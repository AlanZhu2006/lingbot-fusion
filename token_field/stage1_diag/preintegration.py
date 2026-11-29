"""Right-perturbed body-frame Forster measurements. Navigation order R,p,v,bg,ba."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.spatial.transform import Rotation
from token_field.stage0_implicit.forster_tracker import (
    _skew as skew,
    _right_log_jacobian as jlog,
)

I = np.eye(3)


def exp(w):
    return Rotation.from_rotvec(w).as_matrix()


def log(R):
    if R.ndim != 2:
        return Rotation.from_matrix(R).as_rotvec()
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    c = R.trace() - 1.0
    if c < 0 and n < 1e-5:
        return Rotation.from_matrix(R).as_rotvec()
    return (0.5 if n == 0 else np.arctan2(n, c) / n) * v


def right(w):
    a = np.linalg.norm(w)
    W = skew(w)
    # Analytic continuations of (1-cos a)/a² and (a-sin a)/a³.
    b = 0.5 * np.sinc(a / (2 * np.pi)) ** 2
    c = 1 / 6 - a * a / 120 if a < 1e-3 else (a - np.sin(a)) / a**3
    return I - b * W + c * (W @ W)


@dataclass
class Node:
    R: np.ndarray
    x: np.ndarray  # p[,v,bg,ba][,eta, shared visual frame error]
    fixed_pose: bool = False

    @property
    def p(self):
        return self.x[:3]

    @property
    def v(self):
        return self.x[3:6]

    @property
    def bg(self):
        return self.x[6:9]

    @property
    def ba(self):
        return self.x[9:12]

    @property
    def dim(self):
        return 3 + len(self.x) - 6 * self.fixed_pose

    def plus(self, d):
        if self.fixed_pose:
            d = np.r_[np.zeros(6), d]
        return Node(self.R @ exp(d[:3]), self.x + d[3:], self.fixed_pose)

    def local(self, other):
        return np.r_[log(self.R.T @ other.R), other.x - self.x][6 * self.fixed_pose :]

    def local_jac(self, other):
        J = np.eye(self.dim)
        if not self.fixed_pose:
            J[:3, :3] = jlog(log(self.R.T @ other.R))
        return J


@dataclass
class Preintegration:
    h: float
    R: np.ndarray
    v: np.ndarray
    p: np.ndarray
    bias: np.ndarray
    J: np.ndarray  # rows R,v,p; columns bg,ba
    cov: np.ndarray
    bias_cov: np.ndarray

    def __post_init__(self):
        L = np.linalg.cholesky(block_diag(self.cov, self.bias_cov))
        self.W = solve_triangular(L, np.eye(15), lower=True)

    def corrected(self, i):
        delta = self.J @ (np.r_[i.bg, i.ba] - self.bias)
        return (
            self.R @ exp(delta[:3]),
            self.v + delta[3:6],
            self.p + delta[6:],
            delta[:3],
        )

    def predict(self, i, gravity):
        R, v, p, _ = self.corrected(i)
        h = self.h
        return Node(
            i.R @ R,
            np.r_[
                i.p + i.v * h + 0.5 * gravity * h * h + i.R @ p,
                i.v + gravity * h + i.R @ v,
                i.bg,
                i.ba,
            ],
        )

    def factor(self, i, j, gravity):
        dR, dv, dp, phi = self.corrected(i)
        h, U = self.h, i.R.T @ j.R
        E = dR.T @ U
        w = log(E)
        v = i.R.T @ (j.v - i.v - gravity * h)
        p = i.R.T @ (j.p - i.p - i.v * h - 0.5 * gravity * h * h)
        r = np.r_[w, v - dv, p - dp, j.bg - i.bg, j.ba - i.ba]
        A, B, G = np.zeros((15, 15)), np.zeros((15, 15)), np.zeros((15, 3))
        K = jlog(w)
        A[:3, :3], B[:3, :3] = -K @ U.T, K
        A[:3, 9:12] = -K @ E.T @ right(phi) @ self.J[:3, :3]
        A[3:6, :3], A[6:9, :3] = skew(v), skew(p)
        A[3:6, 6:9], B[3:6, 6:9] = -i.R.T, i.R.T
        A[6:9, 3:6], B[6:9, 3:6] = -i.R.T, i.R.T
        A[6:9, 6:9] = -i.R.T * h
        A[3:9, 9:15] = -self.J[3:9]
        A[9:, 9:], B[9:, 9:] = -np.eye(6), np.eye(6)
        G[3:6], G[6:9] = -i.R.T * h, -i.R.T * (0.5 * h * h)
        return self.W @ r, self.W @ A, self.W @ B, self.W @ G


def integrate(t, acc, gyr, start, end, densities, bias=None):
    """Left-held raw samples: no sample beyond the knot. Splits at every raw tick.
    Discrete Forster acceleration at the start of the slice. Continuous white
    acceleration includes the independent position Brownian bridge h³/12.
    """
    if not t[0] <= start < end <= t[-1]:
        raise ValueError((start, end, t[[0, -1]]))
    bias = np.zeros(6) if bias is None else np.asarray(bias)
    a, b = np.searchsorted(t, [start, end], side="right")
    inner = t[a:b]
    ts = np.r_[start, inner[inner < end], end]
    hs = np.diff(ts)
    ix = np.arange(a - 1, a - 1 + len(hs))
    sg, sa, sbg, sba = densities
    R, v, p = I.copy(), np.zeros(3), np.zeros(3)
    J, P = np.zeros((9, 6)), np.zeros((9, 9))
    ws = (gyr[ix] - bias[:3]) * hs[:, None]
    steps = exp(ws)
    for dt, w, D, f in zip(hs, ws, steps, acc[ix] - bias[3:]):
        H = 0.5 * dt
        A = np.eye(9)
        A[:3, :3] = D.T
        A[3:6, :3] = -R @ skew(f) * dt
        A[6:, :3], A[6:, 3:6] = H * A[3:6, :3], I * dt
        B = np.zeros((9, 6))
        B[:3, :3] = -right(w) * dt
        B[3:6, 3:], B[6:, 3:] = -R * dt, -R * (dt * H)
        J = A @ J + B
        Q = (B * np.repeat([sg * sg, sa * sa], 3)) @ B.T / dt
        Q[6:, 6:] += I * (sa * sa * dt**3 / 12)
        P = A @ P @ A.T + Q
        force = R @ f
        p += dt * (v + H * force)
        v += dt * force
        R = R @ D
    h = end - start
    return Preintegration(
        h,
        R,
        v,
        p,
        bias.copy(),
        J,
        (P + P.T) / 2,
        np.diag(np.repeat([sbg * sbg, sba * sba], 3)) * h,
    )
