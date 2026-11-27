"""SE(3) for local-to-world transforms and left increments [translation, rotation].

Points are stored in rows. exp([v,w]) translates by J_left(w) v. Logarithms
use the principal branch, whose axis has a sign ambiguity at exactly pi.
"""
import torch


def hat(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))


def vee(a):
    return torch.stack((a[..., 2, 1], a[..., 0, 2], a[..., 1, 0]), -1)


def _coefficients(w):
    s = w.square().sum(-1)[..., None, None]
    small = s < 0.01
    t = torch.where(small, 1., s).sqrt()
    a = torch.where(small, 1 - s / 6 + s * s / 120 - s**3 / 5040, t.sin() / t)
    b = torch.where(small, .5 - s / 24 + s * s / 720 - s**3 / 40320, 2 * (t.mul(.5).sin() / t)**2)
    c = torch.where(small, 1 / 6 - s / 120 + s * s / 5040 - s**3 / 362880, (t - t.sin()) / t**3)
    return a, b, c


def _eye(w):
    return torch.eye(3, dtype=w.dtype, device=w.device)


def so3_exp(w):
    a, b, _ = _coefficients(w)
    W = hat(w)
    return _eye(w) + a * W + b * (W @ W)


def so3_log(r):
    # Extract the quaternion from its largest component. Each chosen divisor
    # is bounded away from zero, even at a half turn.
    x, y, z = r.diagonal(dim1=-2, dim2=-1).unbind(-1)
    q4 = torch.stack((1 + x + y + z, 1 + x - y - z, 1 - x + y - z, 1 - x - y + z), -1)
    a, b, c, d = q4.unbind(-1)
    i, j, k = vee(r - r.transpose(-1, -2)).unbind(-1)
    xy = r[..., 0, 1] + r[..., 1, 0]
    xz = r[..., 0, 2] + r[..., 2, 0]
    yz = r[..., 1, 2] + r[..., 2, 1]
    rows = torch.stack((a, i, j, k, i, b, xy, xz, j, xy, c, yz, k, xz, yz, d),
                       -1).unflatten(-1, (4, 4))
    idx = q4.argmax(-1, keepdim=True)
    q = rows.gather(-2, idx[..., None].expand(*idx.shape, 4)).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = v.square().sum(-1, keepdim=True)
    small = s < 1e-6
    n = torch.where(small, 1., s).sqrt()
    return v * torch.where(small, 2 + s / 3 + 3 * s * s / 20, 2 * torch.atan2(n, q[..., :1]) / n)


def _transform(r, t):
    top = torch.cat((r, t[..., None]), -1)
    bottom = top.new_tensor([0, 0, 0, 1]).expand(*top.shape[:-2], 1, 4)
    return torch.cat((top, bottom), -2)


def se3_exp(xi):
    v, w = xi.split(3, dim=-1)
    _, b, c = _coefficients(w)
    W = hat(w)
    J = _eye(w) + b * W + c * (W @ W)
    return _transform(so3_exp(w), (J @ v[..., None]).squeeze(-1))


def se3_log(g):
    w = so3_log(g[..., :3, :3])
    _, b, c = _coefficients(w)
    W = hat(w)
    J = _eye(w) + b * W + c * (W @ W)
    v = torch.linalg.solve(J, g[..., :3, 3:4]).squeeze(-1)
    return torch.cat((v, w), -1)


def se3_inv(g):
    r = g[..., :3, :3].transpose(-1, -2)
    return _transform(r, -(r @ g[..., :3, 3:4]).squeeze(-1))


def se3_compose(g, h):
    return g @ h


def transform_points(g, points):
    """One pose with row points, or batched poses with one point or cloud per pose."""
    if g.ndim > 2 and (points.ndim == 1 or points.ndim == g.ndim - 1):
        return (g[..., :3, :3] @ points[..., None]).squeeze(-1) + g[..., :3, 3]
    rotated = points @ g[..., :3, :3].transpose(-1, -2)
    translation = g[..., :3, 3]
    if g.ndim > 2:
        translation = translation.unsqueeze(-2)
    return rotated + translation


def se3_damped_update(g_prev, g_pred, alpha):
    return se3_exp((1 - alpha) * se3_log(g_prev) + alpha * se3_log(g_pred))


def se3_damped_relative(g_prev, g_pred, alpha):
    return g_prev @ se3_exp(alpha * se3_log(se3_inv(g_prev) @ g_pred))
